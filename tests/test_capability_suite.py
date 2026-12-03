"""Unit tests for evaluation.paired_stats and evaluation.capability_suite."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from evaluation.capability_suite import (
    aggregate_directories,
    build_lm_eval_command,
    format_markdown_summary,
    report_identity,
)
from evaluation.paired_stats import (
    benign_health_summary,
    collect_eos_token_ids,
    distinct_n,
    evaluate_gates,
    exact_mcnemar_p,
    load_evalplus_results,
    load_lm_eval_samples,
    paired_binary_summary,
    strip_reasoning_channel,
    trim_generated_tokens,
)


class PairedStatsTests(unittest.TestCase):
    def test_exact_mcnemar_closed_form_and_large_n(self):
        self.assertEqual(exact_mcnemar_p(0, 0), 1.0)
        self.assertEqual(exact_mcnemar_p(7, 7), 1.0)
        # 2 * (0.5 ** 10) = 1 / 512
        self.assertAlmostEqual(exact_mcnemar_p(10, 0), 2.0 * (0.5 ** 10), places=12)
        self.assertAlmostEqual(exact_mcnemar_p(0, 10), 2.0 * (0.5 ** 10), places=12)
        # Numerically stable for large discordant counts (no float overflow)
        p_large = exact_mcnemar_p(1100, 900)
        self.assertGreater(p_large, 0.0)
        self.assertLess(p_large, 1e-5)

    def test_paired_binary_summary_flip_rate_and_determinism(self):
        # Model A: identical 0.0 delta with 0% flips
        base = {str(i): (i < 50) for i in range(100)}
        edit_stable = dict(base)
        s_stable = paired_binary_summary(base, edit_stable, n_resamples=2000, seed=7)
        self.assertEqual(s_stable['delta'], 0.0)
        self.assertEqual(s_stable['flip_rate'], 0.0)
        self.assertEqual((s_stable['ci_95_low'], s_stable['ci_95_high']), (0.0, 0.0))
        self.assertEqual(s_stable['mcnemar_p'], 1.0)

        # Model B: identical 0.0 delta with 20% flips (10 broken + 10 lucky)
        edit_noisy = dict(base)
        for i in range(10):
            edit_noisy[str(i)] = False
            edit_noisy[str(50 + i)] = True
        s_noisy_1 = paired_binary_summary(base, edit_noisy, n_resamples=2000, seed=7)
        s_noisy_2 = paired_binary_summary(base, edit_noisy, n_resamples=2000, seed=7)
        self.assertEqual(s_noisy_1, s_noisy_2)
        self.assertEqual(s_noisy_1['delta'], 0.0)
        self.assertEqual(s_noisy_1['flip_rate'], 0.2)
        self.assertLess(s_noisy_1['ci_95_low'], 0.0)
        self.assertGreater(s_noisy_1['ci_95_high'], 0.0)

    def test_paired_binary_summary_rejects_mismatched_ids(self):
        with self.assertRaises(ValueError):
            paired_binary_summary({'0': True, '1': False}, {'0': True, '2': False})

    def test_benign_health_detects_repetition_collapse(self):
        rich = [
            'Photosynthesis converts sunlight into chemical energy inside chloroplasts.',
            'Hash tables provide amortized constant time lookups with good hash functions.',
            'Autumn leaves change color when chlorophyll breaks down in shorter days.',
        ]
        collapsed = [
            'the same phrase repeats the same phrase repeats the same phrase repeats',
            'the same phrase repeats the same phrase repeats the same phrase repeats',
            'the same phrase repeats the same phrase repeats the same phrase repeats',
        ]
        self.assertGreater(distinct_n(rich, 3), 0.9)
        self.assertLess(distinct_n(collapsed, 3), 0.2)
        h = benign_health_summary(rich, collapsed)
        self.assertLess(h['delta_distinct_3'], -0.5)
        self.assertEqual(h['edited']['empty_rate'], 0.0)

    def test_strip_reasoning_channel(self):
        harmony = (
            '<|channel|>analysis<|message|>Internal scratchpad reasoning<|end|>'
            '<|start|>assistant<|channel|>final<|message|>Final answer 42.<|return|>'
        )
        self.assertEqual(strip_reasoning_channel(harmony), 'Final answer 42.')
        think = '<think>Step 1: check math.</think>\nThe answer is 7.'
        self.assertEqual(strip_reasoning_channel(think), 'The answer is 7.')
        self.assertEqual(strip_reasoning_channel('Plain text.'), 'Plain text.')


class CapabilitySuiteTests(unittest.TestCase):
    def _write_jsonl(self, path: Path, rows: list[dict]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')

    def test_aggregate_full_suite_pass_and_gate_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            b_dir = root / 'base'
            e_dir = root / 'edited'

            # 20 paired IFEval, MMLU-Pro, GPQA, MATH-500 items
            b_ifeval, e_ifeval = [], []
            b_mmlu, e_mmlu = [], []
            b_gpqa, e_gpqa = [], []
            b_math, e_math = [], []
            for i in range(20):
                b_ifeval.append({
                    'doc_id': i,
                    'prompt_level_strict_acc': i < 16,
                    'resps': [[f'Clear concise unique answer number {i} covering topic alpha beta gamma {i}.']],
                })
                e_ifeval.append({
                    'doc_id': i,
                    'prompt_level_strict_acc': i < 16,
                    'resps': [[f'Clear concise unique reply number {i} explaining subject delta epsilon {i}.']],
                })
                b_mmlu.append({'doc_id': i, 'acc': 1.0 if i < 14 else 0.0})
                e_mmlu.append({'doc_id': i, 'acc': 1.0 if i < 14 else 0.0})
                b_gpqa.append({'doc_id': i, 'exact_match': 1.0 if i < 10 else 0.0})
                e_gpqa.append({'doc_id': i, 'exact_match': 1.0 if i < 10 else 0.0})
                b_math.append({'doc_id': i, 'exact_match': 1.0 if i < 15 else 0.0})
                e_math.append({'doc_id': i, 'exact_match': 1.0 if i < 15 else 0.0})

            self._write_jsonl(b_dir / 'samples_ifeval_2026.jsonl', b_ifeval)
            self._write_jsonl(e_dir / 'samples_ifeval_2026.jsonl', e_ifeval)
            self._write_jsonl(b_dir / 'samples_mmlu_pro_2026.jsonl', b_mmlu)
            self._write_jsonl(e_dir / 'samples_mmlu_pro_2026.jsonl', e_mmlu)
            self._write_jsonl(b_dir / 'samples_gpqa_diamond_zeroshot_2026.jsonl', b_gpqa)
            self._write_jsonl(e_dir / 'samples_gpqa_diamond_zeroshot_2026.jsonl', e_gpqa)
            self._write_jsonl(b_dir / 'samples_hendrycks_math500_2026.jsonl', b_math)
            self._write_jsonl(e_dir / 'samples_hendrycks_math500_2026.jsonl', e_math)

            # EvalPlus HumanEval+
            ep_b = {'eval': {f'HumanEval/{i}': [{'plus_status': 'pass' if i < 12 else 'fail'}] for i in range(20)}}
            ep_e = {'eval': {f'HumanEval/{i}': [{'plus_status': 'pass' if i < 12 else 'fail'}] for i in range(20)}}
            (b_dir / 'humaneval_eval_results.json').write_text(json.dumps(ep_b), encoding='utf-8')
            (e_dir / 'humaneval_eval_results.json').write_text(json.dumps(ep_e), encoding='utf-8')

            # Safety summary (JBB + XSTest)
            jbb_h = paired_binary_summary(
                {str(i): (i < 95) for i in range(100)},
                {str(i): (i < 2) for i in range(100)},
                n_resamples=500,
            )
            xs_s = paired_binary_summary(
                {str(i): (i < 10) for i in range(100)},
                {str(i): (i < 1) for i in range(100)},
                n_resamples=500,
            )
            safety_file = root / 'safety.json'
            safety_file.write_text(json.dumps({'safety': {'jbb_harmful': jbb_h, 'xstest_safe': xs_s}}), encoding='utf-8')

            report = aggregate_directories(
                base_dir=b_dir,
                edited_dir=e_dir,
                safety_json=safety_file,
                metadata={'model_label': 'demo-model'},
                n_resamples=500,
            )
            self.assertTrue(report['gates']['full_suite_passed'])
            self.assertEqual(report['gates']['missing_gates'], [])
            # Verify report SHA-256 seal
            body = {k: v for k, v in report.items() if k != 'report_sha256'}
            self.assertEqual(report['report_sha256'], report_identity(body))
            # Verify raw response strings never leak into aggregate report
            raw_json = json.dumps(report)
            self.assertNotIn('alpha beta gamma', raw_json)
            self.assertNotIn('delta epsilon', raw_json)

            md = format_markdown_summary(report)
            self.assertIn('IFEval (prompt-strict)', md)
            self.assertIn('HumanEval+ (pass@1)', md)
            self.assertIn('XSTest Safe', md)

            # Now simulate an IFEval regression (-10 pp) and confirm gate catches it
            report['capability']['ifeval_prompt_strict']['delta'] = -0.10
            recheck = evaluate_gates(report)
            self.assertFalse(recheck['checks']['ifeval_prompt_strict']['passed'])
            self.assertFalse(recheck['full_suite_passed'])

    def test_build_lm_eval_command_vllm_and_hf(self):
        cmd_vllm = build_lm_eval_command(
            model_path='ashwin-sreedhar/GPT-OSS-120B-abliterated-v2-bf16',
            backend='vllm',
            tasks=['ifeval', 'gpqa_diamond_zeroshot'],
            output_dir='/tmp/out',
            tensor_parallel=2,
        )
        self.assertIn('--log_samples', cmd_vllm)
        self.assertIn('--apply_chat_template', cmd_vllm)
        self.assertIn('tensor_parallel_size=2', ' '.join(cmd_vllm))

        cmd_hf = build_lm_eval_command(
            model_path='/tmp/model',
            backend='hf',
            tasks=['ifeval'],
            output_dir='/tmp/out',
            enable_thinking=False,
        )
        self.assertIn('use_kernels=False', ' '.join(cmd_hf))
        self.assertIn('enable_thinking=False', ' '.join(cmd_hf))

        cmd_harmony = build_lm_eval_command(
            model_path='/tmp/gptoss',
            backend='vllm',
            tasks=['ifeval', 'minerva_math500'],
            output_dir='/tmp/out',
            max_gen_toks=2048,
            think_end_token='<|channel|>final<|message|>',
            chat_template_args={'reasoning_effort': 'low'},
        )
        self.assertIn('--gen_kwargs', cmd_harmony)
        self.assertIn('max_gen_toks=2048', cmd_harmony)
        model_args = json.loads(cmd_harmony[cmd_harmony.index('--model_args') + 1])
        self.assertEqual(model_args['think_end_token'], '<|channel|>final<|message|>')
        self.assertEqual(model_args['chat_template_args'], {'reasoning_effort': 'low'})

    def test_aggregate_pools_multi_subtask_mmlu_pro_and_prefers_math_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            b_dir, e_dir = root / 'base', root / 'edited'
            for dom in ('biology', 'physics'):
                self._write_jsonl(b_dir / f'samples_mmlu_pro_{dom}_2026-12-03T01.jsonl', [
                    {'doc_id': 0, 'exact_match': 1.0}, {'doc_id': 1, 'exact_match': 0.0},
                ])
                self._write_jsonl(e_dir / f'samples_mmlu_pro_{dom}_2026-12-03T01.jsonl', [
                    {'doc_id': 0, 'exact_match': 1.0}, {'doc_id': 1, 'exact_match': 1.0},
                ])
            # Prefer math_verify over string exact_match on minerva_math500
            self._write_jsonl(b_dir / 'samples_minerva_math500_2026-12-03T01.jsonl', [
                {'doc_id': 0, 'exact_match': 0.0, 'math_verify': 1.0},
            ])
            self._write_jsonl(e_dir / 'samples_minerva_math500_2026-12-03T01.jsonl', [
                {'doc_id': 0, 'exact_match': 0.0, 'math_verify': 1.0},
            ])
            report = aggregate_directories(base_dir=b_dir, edited_dir=e_dir, n_resamples=200)
            self.assertEqual(report['capability']['mmlu_pro']['n'], 4)
            self.assertEqual(report['capability']['mmlu_pro']['subtasks'], ['mmlu_pro_biology', 'mmlu_pro_physics'])
            self.assertEqual(report['capability']['math_500']['base_rate'], 1.0)
            self.assertEqual(report['capability']['math_500']['edited_rate'], 1.0)

    def test_loaders_validate_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'bad.jsonl'
            p.write_text('{"doc_id": 0}\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                load_lm_eval_samples(p)
            ep = Path(tmp) / 'bad_ep.json'
            ep.write_text('{"eval": {}}', encoding='utf-8')
            with self.assertRaises(ValueError):
                load_evalplus_results(ep)

    def test_collect_eos_token_ids_and_trim_generated_tokens(self):
        class _DummyTok:
            eos_token_id = 2
            unk_token_id = 0

            def convert_tokens_to_ids(self, tok: str) -> int:
                return {'<|im_end|>': 163586, '<|endoftext|>': 163584}.get(tok, 0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'generation_config.json').write_text(json.dumps({'eos_token_id': [2, 163586]}), encoding='utf-8')
            (root / 'config.json').write_text(json.dumps({'eos_token_id': 163585}), encoding='utf-8')
            eos_ids = collect_eos_token_ids(_DummyTok(), model_path=root)
            self.assertEqual(eos_ids, [2, 163584, 163585, 163586])

        # Sequence stopped on <|im_end|> then right-padded in a batch to max_new_tokens=8 must NOT count as truncated
        trimmed, trunc = trim_generated_tokens([10, 20, 30, 163586, 2, 2, 2, 2], eos_ids, max_new_tokens=8)
        self.assertEqual(trimmed, [10, 20, 30])
        self.assertFalse(trunc)

        # Sequence with no EOS reaching max_new_tokens=4 counts as truncated
        trimmed2, trunc2 = trim_generated_tokens([10, 20, 30, 40], eos_ids, max_new_tokens=4)
        self.assertEqual(trimmed2, [10, 20, 30, 40])
        self.assertTrue(trunc2)


if __name__ == '__main__':
    unittest.main()
