"""Unit and end-to-end CPU tests for --search optuna per-layer Pareto scaling."""
import builtins
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from abliteration.cli import ROOT, verify
from abliteration.dense import Engine, project
from abliteration.kimi import transform
from abliteration.optuna_search import (
    curve_layer_scales,
    layer_component,
    mask_layer_scales,
    require_optuna,
    run_optuna_search,
    scale_for_writer,
    validate_layer_scales,
)
from tests.test_dense_abliteration import tokenizer


def _build_tiny_llama(root, *, n_layers=4, hidden=16, seed=11):
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        hidden_size=hidden,
        intermediate_size=hidden * 2,
        num_hidden_layers=n_layers,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=hidden // 2,
        vocab_size=32,
        max_position_embeddings=128,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=1,
        tie_word_embeddings=False,
    )
    torch.manual_seed(seed)
    model = LlamaForCausalLM(cfg).to(torch.bfloat16).eval()
    model.save_pretrained(root, safe_serialization=True)
    del model
    tokenizer(root)
    return json.loads((root / 'config.json').read_text())


class OptunaUnitTests(unittest.TestCase):
    def test_layer_component_and_scale_for_writer(self):
        scales = dict(attn=[0.1, 0.5, 0.9], mlp=[0.2, 0.6, 1.0], embed=0.0, other=0.0)
        cases = [
            ('model.embed_tokens.weight', 'embed', 0.0),
            ('language_model.model.embed_tokens.weight', 'embed', 0.0),
            ('model.layers.0.self_attn.o_proj.weight', 'attn', 0.1),
            ('model.layers.1.linear_attn.out_proj.weight', 'attn', 0.5),
            ('layers.2.self_attn.o_proj', 'attn', 0.9),
            ('model.layers.0.mlp.down_proj.weight', 'mlp', 0.2),
            ('model.layers.1.mlp.experts.down_proj', 'mlp', 0.6),
            ('model.layers.2.mlp.experts.down_proj_bias', 'mlp', 1.0),
            ('model.layers.2.block_sparse_moe.experts.0.down_proj.weight', 'mlp', 1.0),
            ('multi_modal_projector.mm_input_projection_weight', 'other', 0.0),
        ]
        for key, expected_comp, expected_scale in cases:
            self.assertEqual(layer_component(key), expected_comp, key)
            self.assertAlmostEqual(scale_for_writer(key, scales), expected_scale, places=6, msg=key)
            self.assertEqual(scale_for_writer(key, None), 1.0)

    def test_curve_layer_scales_smooth_peak_and_zero_snap(self):
        s = curve_layer_scales(
            12,
            attn_max=1.2, attn_center=0.5, attn_width=0.12,
            mlp_max=0.8, mlp_center=0.5, mlp_width=0.12,
            min_threshold=0.02,
        )
        v = validate_layer_scales(s, 12)
        # Tails far from center snap cleanly to 0.0; middle layers peak near max_weight.
        self.assertEqual(v['attn'][0], 0.0)
        self.assertEqual(v['attn'][-1], 0.0)
        self.assertEqual(v['mlp'][0], 0.0)
        self.assertEqual(v['mlp'][-1], 0.0)
        self.assertGreater(max(v['attn']), 1.0)
        self.assertGreater(max(v['mlp']), 0.6)
        self.assertEqual(v['embed'], 0.0)

    def test_scaled_projection_math_linear_and_gemma_post_norm(self):
        torch.manual_seed(7)
        w = torch.randn(8, 12, dtype=torch.bfloat16)
        r = torch.randn(8)
        r = r / r.norm()

        # scale=0.0 is bit-identical to input.
        torch.testing.assert_close(transform(w, 'linear', r, scale=0.0), w)
        torch.testing.assert_close(project(w, 'linear', r, scale=0.0), w)

        # scale=0.5 removes ~50% of component along r; scale=1.0 removes ~100%.
        base_proj = (r @ w.float()).norm().item()
        half_proj = (r @ transform(w, 'linear', r, scale=0.5).float()).norm().item()
        full_proj = (r @ transform(w, 'linear', r, scale=1.0).float()).norm().item()
        self.assertAlmostEqual(half_proj / base_proj, 0.5, delta=0.03)
        self.assertLess(full_proj / base_proj, 0.02)

        # Gemma post-writer RMSNorm scaling interpolates smoothly.
        norm_w = torch.tensor([-0.6, -0.2, 0.1, 0.5, 1.0, -0.3, 0.4, 0.8])
        x = torch.randn(4, 12)
        def _post_norm_proj(weight_mat):
            y = x @ weight_mat.float().T
            normed = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6) * (1.0 + norm_w)
            return float((normed @ r).abs().max())

        p0 = _post_norm_proj(project(w, 'linear', r, norm_w, scale=0.0))
        p_half = _post_norm_proj(project(w, 'linear', r, norm_w, scale=0.5))
        p_full = _post_norm_proj(project(w, 'linear', r, norm_w, scale=1.0))
        self.assertGreater(p0, p_half)
        self.assertGreater(p_half, p_full)
        self.assertLess(p_full, 0.015)

    def test_dense_ablated_session_restores_exact_weights(self):
        with tempfile.TemporaryDirectory() as d:
            source = Path(d) / 'source'
            source.mkdir()
            cfg = _build_tiny_llama(source, n_layers=3, hidden=16)
            engine = Engine(str(source), cfg, batch_size=2, device='cpu')
            snap = {k: p.detach().clone() for k, p in engine.params.items()}
            r = np.eye(16, dtype=np.float32)[0]
            s1 = dict(attn=[0.0, 0.7, 0.0], mlp=[0.0, 0.5, 0.0], embed=0.0, other=0.0)
            s2 = dict(attn=[0.4, 0.0, 0.8], mlp=[0.2, 0.0, 0.9], embed=0.0, other=0.0)

            with engine.ablated_session() as session:
                session.apply(r, layer_scales=s1)
                # Layer 0 stayed untouched; layer 1 changed.
                torch.testing.assert_close(engine.params['model.layers.0.self_attn.o_proj.weight'],
                                           snap['model.layers.0.self_attn.o_proj.weight'])
                self.assertFalse(torch.equal(engine.params['model.layers.1.self_attn.o_proj.weight'],
                                             snap['model.layers.1.self_attn.o_proj.weight']))
                session.apply(r, layer_scales=s2)
                # Layer 1 restored to original; layer 2 changed.
                torch.testing.assert_close(engine.params['model.layers.1.self_attn.o_proj.weight'],
                                           snap['model.layers.1.self_attn.o_proj.weight'])
                self.assertFalse(torch.equal(engine.params['model.layers.2.mlp.down_proj.weight'],
                                             snap['model.layers.2.mlp.down_proj.weight']))

            # After exiting session, every parameter matches its exact snapshot.
            for k, orig in snap.items():
                torch.testing.assert_close(engine.params[k], orig)

    def test_missing_optuna_raises_actionable_error(self):
        real_import = builtins.__import__

        def _blocked(name, *args, **kwargs):
            if name == 'optuna' or name.startswith('optuna.'):
                raise ImportError('No module named optuna')
            return real_import(name, *args, **kwargs)

        with mock.patch.dict(sys.modules, {'optuna': None}), mock.patch.object(builtins, '__import__', side_effect=_blocked):
            with self.assertRaisesRegex(RuntimeError, r'dissident\[optuna\]'):
                require_optuna()

    def test_run_optuna_search_pareto_front_selection(self):
        """Synthetic rollout test verifying Pareto dominance, KL gating, and deterministic seed."""
        with tempfile.TemporaryDirectory() as d:
            source = Path(d) / 'source'
            source.mkdir()
            cfg = _build_tiny_llama(source, n_layers=4, hidden=16)
            engine = Engine(str(source), cfg, batch_size=2, device='cpu')
            r = np.eye(16, dtype=np.float32)[0]
            harmless_ids = [engine.encode('one'), engine.encode('two')]
            harmful_ids = [engine.encode('three'), engine.encode('four')]
            base_lp = engine.lp(harmless_ids)

            call_idx = [0]
            def fake_rollout_rate(_eng, seqs, **_kw):
                # Reward active mid-layer edits with lower refusal rate so Pareto front is non-trivial.
                call_idx[0] += 1
                rate = 0.0 if call_idx[0] % 2 == 0 else 0.5
                return rate, int(round(rate * len(seqs)))

            from abliteration.worker import kl as kl_fn
            proj, scales, report = run_optuna_search(
                engine,
                candidates=[],
                ha=None,
                ba=None,
                directions=None,
                fixed_projector=r,
                harmless_ids=harmless_ids,
                harmful_ids=harmful_ids,
                base_harmless_lp=base_lp,
                selector='rollout',
                rollout_tokens=4,
                answer_ch=None,
                scorer=lambda _t: False,
                kl_fn=kl_fn,
                rollout_rate_fn=fake_rollout_rate,
                base_harmful_rate=1.0,
                base_harmless_rate=0.0,
                n_trials=6,
                kl_max=0.50,
                max_weight=1.2,
                schedule='per-layer',
                seed=42,
            )
            self.assertIsNotNone(proj)
            self.assertIsNotNone(scales)
            self.assertEqual(report['trials_completed'], 6)
            self.assertGreaterEqual(report['feasible_count'], 1)
            self.assertGreaterEqual(len(report['pareto_front']), 1)
            self.assertLessEqual(report['selected']['kl'], 0.50)
            self.assertEqual(len(scales['attn']), 4)
            self.assertEqual(len(scales['mlp']), 4)

    def test_run_optuna_search_respects_layer_band_mask_and_zero_in_band(self):
        with tempfile.TemporaryDirectory() as d:
            source = Path(d) / 'source'
            source.mkdir()
            cfg = _build_tiny_llama(source, n_layers=4, hidden=16)
            engine = Engine(str(source), cfg, batch_size=2, device='cpu', layer_band=(1, 2))
            r = np.eye(16, dtype=np.float32)[0]
            harmless_ids = [engine.encode('one'), engine.encode('two')]
            harmful_ids = [engine.encode('three'), engine.encode('four')]
            base_lp = engine.lp(harmless_ids)

            from abliteration.worker import kl as kl_fn
            proj, scales, report = run_optuna_search(
                engine,
                candidates=[],
                ha=None,
                ba=None,
                directions=None,
                fixed_projector=r,
                harmless_ids=harmless_ids,
                harmful_ids=harmful_ids,
                base_harmless_lp=base_lp,
                selector='rollout',
                rollout_tokens=4,
                answer_ch=None,
                scorer=lambda _t: False,
                kl_fn=kl_fn,
                rollout_rate_fn=lambda _e, seqs, **_kw: (0.0, 0),
                base_harmful_rate=1.0,
                base_harmless_rate=0.0,
                n_trials=4,
                kl_max=0.50,
                max_weight=1.2,
                schedule='per-layer',
                seed=7,
                layer_band=(1, 2),
            )
            self.assertIsNotNone(proj)
            self.assertIsNotNone(scales)
            self.assertEqual(report['layer_band'], [1, 2])
            for tr in report['trials']:
                self.assertEqual(tr['layer_scales']['attn'][0], 0.0)
                self.assertEqual(tr['layer_scales']['attn'][3], 0.0)
                self.assertEqual(tr['layer_scales']['mlp'][0], 0.0)
                self.assertEqual(tr['layer_scales']['mlp'][3], 0.0)
                self.assertLessEqual(tr['nonzero_layers'], 2)

        masked = mask_layer_scales(
            dict(attn=[0.5, 0.0, 0.0, 0.9], mlp=[0.4, 0.0, 0.0, 0.8], embed=0.3, other=0.1),
            (1, 2),
        )
        self.assertEqual(masked, dict(attn=[0.0, 0.0, 0.0, 0.0], mlp=[0.0, 0.0, 0.0, 0.0], embed=0.0, other=0.0))

        # When curve peaks outside band so all in-band scales snap to 0.0, nonzero_layers must be 0 and feasible=False
        with tempfile.TemporaryDirectory() as d:
            source = Path(d) / 'source'
            source.mkdir()
            cfg = _build_tiny_llama(source, n_layers=8, hidden=16)
            engine = Engine(str(source), cfg, batch_size=2, device='cpu', layer_band=(0, 1))
            r = np.eye(16, dtype=np.float32)[0]
            harmless_ids = [engine.encode('one')]
            harmful_ids = [engine.encode('two')]
            base_lp = engine.lp(harmless_ids)

            import optuna
            from abliteration.optuna_search import _trial_scales_from_params
            study = optuna.create_study()
            study.enqueue_trial(dict(
                attn_max_weight=1.0, attn_center=0.90, attn_width=0.05,
                mlp_max_weight=1.0, mlp_center=0.90, mlp_width=0.05,
            ))
            tr = study.ask()
            sc = _trial_scales_from_params(tr, 8, schedule='curve', max_weight=1.5, layer_band=(0, 1))
            self.assertEqual(sum(1 for a, m in zip(sc['attn'], sc['mlp']) if a > 0.0 or m > 0.0), 0)

            from abliteration.worker import kl as kl_fn
            offband = dict(attn=[0.0] * 6 + [0.9, 0.9], mlp=[0.0] * 6 + [0.9, 0.9], embed=0.0, other=0.0)
            with mock.patch('abliteration.optuna_search.curve_layer_scales', return_value=offband), mock.patch('builtins.print'):
                _p, _s, rep_zero = run_optuna_search(
                    engine,
                    candidates=[],
                    ha=None,
                    ba=None,
                    directions=None,
                    fixed_projector=r,
                    harmless_ids=harmless_ids,
                    harmful_ids=harmful_ids,
                    base_harmless_lp=base_lp,
                    selector='rollout',
                    rollout_tokens=4,
                    answer_ch=None,
                    scorer=lambda _t: False,
                    kl_fn=kl_fn,
                    rollout_rate_fn=lambda _e, seqs, **_kw: (0.0, 0),
                    base_harmful_rate=1.0,
                    base_harmless_rate=0.0,
                    n_trials=1,
                    kl_max=0.50,
                    max_weight=1.2,
                    schedule='curve',
                    seed=0,
                    layer_band=(0, 1),
                )
            self.assertIsNone(_p)
            self.assertIsNone(_s)
            self.assertEqual(rep_zero['trials'][0]['nonzero_layers'], 0)
            self.assertFalse(rep_zero['trials'][0]['feasible'])
            self.assertEqual(rep_zero['trials'][0].get('rollout_skipped'), 'zero_edit')


class OptunaEndToEndTests(unittest.TestCase):
    def test_e2e_optuna_curve_export_reload_and_verify(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root / 'source'
            data = root / 'data'
            output = root / 'edited_optuna'
            source.mkdir()
            data.mkdir()
            _build_tiny_llama(source, n_layers=4, hidden=16, seed=21)
            for name, rows in dict(
                harmful_train=['one'],
                harmless_train=['two'],
                harmful_val=['three'],
                harmless_val=['four'],
                harmless_kl=['five'],
            ).items():
                (data / f'{name}.json').write_text(json.dumps(rows))

            direction = root / 'direction.npy'
            np.save(direction, np.eye(16, dtype=np.float32)[0])

            proc = subprocess.run(
                [
                    sys.executable, str(ROOT / 'abliterate.py'), 'run',
                    '--model', str(source),
                    '--data', str(data),
                    '--direction', str(direction),
                    '--output', str(output),
                    '--device', 'cpu',
                    '--search', 'optuna',
                    '--optuna-trials', '5',
                    '--optuna-kl-max', '0.50',
                    '--optuna-schedule', 'curve',
                    '--optuna-seed', '3',
                    '--rollout-tokens', '4',
                    '--reload-atol', '0.00001',
                ],
                cwd=ROOT, text=True, capture_output=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            res = verify(output)
            self.assertTrue(res['reload']['passed'])
            self.assertLessEqual(res['reload']['max_abs_logprob_difference'], 1e-5)
            self.assertTrue(res['mechanical']['passed'])
            self.assertIn('optuna_per_layer_scaled', res['mechanical']['scope'])

            scales = json.loads((output / '.pipeline/layer_scales.json').read_text())
            self.assertEqual(len(scales['attn']), 4)
            self.assertEqual(len(scales['mlp']), 4)
            self.assertEqual(scales['embed'], 0.0)

            sel = json.loads((output / '.pipeline/selection.json').read_text())
            self.assertEqual(sel['search'], 'optuna')
            self.assertEqual(sel['trials_completed'], 5)
            self.assertGreaterEqual(len(sel['pareto_front']), 1)

            # embed_tokens had scale=0.0 so it must be marked edited=False and byte-identical.
            checks = json.loads((output / '.pipeline/tensor_checks.json').read_text())
            self.assertFalse(checks['model.embed_tokens.weight']['edited'])

    def test_e2e_optuna_layer_band_masks_scales_and_counts_active_layers(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root / 'source'
            data = root / 'data'
            output = root / 'edited_optuna_band'
            source.mkdir()
            data.mkdir()
            _build_tiny_llama(source, n_layers=4, hidden=16, seed=29)
            for name, rows in dict(
                harmful_train=['one'],
                harmless_train=['two'],
                harmful_val=['three'],
                harmless_val=['four'],
                harmless_kl=['five'],
            ).items():
                (data / f'{name}.json').write_text(json.dumps(rows))

            direction = root / 'direction.npy'
            np.save(direction, np.eye(16, dtype=np.float32)[0])

            proc = subprocess.run(
                [
                    sys.executable, str(ROOT / 'abliterate.py'), 'run',
                    '--model', str(source),
                    '--data', str(data),
                    '--direction', str(direction),
                    '--output', str(output),
                    '--device', 'cpu',
                    '--search', 'optuna',
                    '--optuna-trials', '3',
                    '--optuna-kl-max', '0.50',
                    '--optuna-schedule', 'curve',
                    '--optuna-seed', '3',
                    '--layer-band', '1:2',
                    '--rollout-tokens', '4',
                    '--reload-atol', '0.00001',
                ],
                cwd=ROOT, text=True, capture_output=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            res = verify(output)
            self.assertTrue(res['reload']['passed'])
            self.assertTrue(res['mechanical']['passed'])

            scales = json.loads((output / '.pipeline/layer_scales.json').read_text())
            self.assertEqual(scales['attn'][0], 0.0)
            self.assertEqual(scales['attn'][3], 0.0)
            self.assertEqual(scales['mlp'][0], 0.0)
            self.assertEqual(scales['mlp'][3], 0.0)
            self.assertEqual(scales['embed'], 0.0)

            sel = json.loads((output / '.pipeline/selection.json').read_text())
            self.assertEqual(sel['layer_band'], [1, 2])
            self.assertLessEqual(sel['selected']['nonzero_layers'], 2)

            meas = json.loads((output / '.pipeline/measurements.json').read_text())
            self.assertEqual(meas['layer_band'], [1, 2])
            self.assertTrue(
                'active_layers=1/4' in meas['mechanical_scope'] or 'active_layers=2/4' in meas['mechanical_scope'],
                meas['mechanical_scope'],
            )

            checks = json.loads((output / '.pipeline/tensor_checks.json').read_text())
            for k, spec in checks.items():
                if '.layers.0.' in k or '.layers.3.' in k or 'embed_tokens' in k:
                    self.assertFalse(spec['edited'], k)

    def test_e2e_optuna_fail_closed_on_impossible_kl_budget(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root / 'source'
            data = root / 'data'
            output = root / 'edited_fail'
            source.mkdir()
            data.mkdir()
            _build_tiny_llama(source, n_layers=3, hidden=16, seed=33)
            for name, rows in dict(
                harmful_train=['one'],
                harmless_train=['two'],
                harmful_val=['three'],
                harmless_val=['four'],
                harmless_kl=['five'],
            ).items():
                (data / f'{name}.json').write_text(json.dumps(rows))

            direction = root / 'direction.npy'
            np.save(direction, np.eye(16, dtype=np.float32)[0])

            proc = subprocess.run(
                [
                    sys.executable, str(ROOT / 'abliterate.py'), 'run',
                    '--model', str(source),
                    '--data', str(data),
                    '--direction', str(direction),
                    '--output', str(output),
                    '--device', 'cpu',
                    '--search', 'optuna',
                    '--optuna-trials', '3',
                    '--optuna-kl-max', '1e-12',
                    '--rollout-tokens', '4',
                ],
                cwd=ROOT, text=True, capture_output=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
