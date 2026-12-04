"""Unit and CPU round-trip tests for the Qwen4-MoE (4-stream Hyper-Connections + PLE) adapter."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from abliteration.architecture import adapter_for, embed_key, writers
from abliteration.cli import plan_model
from abliteration.dense import Engine, export_shard
from abliteration.optuna_search import layer_component
from abliteration.storage import inventory


def _qwen4_config(
    *,
    hidden_size: int = 16,
    num_layers: int = 4,
    num_experts: int = 4,
    moe_intermediate_size: int = 8,
    hc_count: int = 4,
    hc_lowrank: int = 8,
    ple_layer_ids: list[int] | None = None,
    vocab_size: int = 32,
) -> dict:
    layer_types = [
        'full_attention' if (i + 1) % 4 == 0 else 'linear_attention'
        for i in range(num_layers)
    ]
    return {
        'architectures': ['Qwen4MoeForConditionalGeneration'],
        'model_type': 'qwen4_moe',
        'tie_word_embeddings': False,
        'text_config': {
            'model_type': 'qwen4_moe_text',
            'dtype': 'bfloat16',
            'hidden_size': hidden_size,
            'num_hidden_layers': num_layers,
            'layer_types': layer_types,
            'num_experts': num_experts,
            'num_experts_per_tok': 2,
            'moe_intermediate_size': moe_intermediate_size,
            'shared_expert_intermediate_size': moe_intermediate_size,
            'hc_count': hc_count,
            'hc_lowrank': hc_lowrank,
            'ple_layer_ids': [2] if ple_layer_ids is None else ple_layer_ids,
            'vocab_size': vocab_size,
            'tie_word_embeddings': False,
            'eos_token_id': [2, 1],
            'pad_token_id': 1,
        },
        'vision_config': {
            'model_type': 'qwen4_moe_vision',
            'out_hidden_size': hidden_size,
        },
    }


def _synthetic_qwen4_inventory(cfg: dict, *, unpacked: bool = False) -> dict:
    c = cfg['text_config']
    h = c['hidden_size']
    inter = c['moe_intermediate_size']
    n_exp = c['num_experts']
    hc_h = h * c['hc_count']
    inv = {
        'model.language_model.embed_tokens.weight': {'dtype': 'BF16', 'shape': [c['vocab_size'], h]},
        'lm_head.weight': {'dtype': 'BF16', 'shape': [c['vocab_size'], h]},
        'model.language_model.hyper_connection_mixer.hc_norm.weight': {'dtype': 'BF16', 'shape': [hc_h]},
        'model.visual.merger.linear_fc2.weight': {'dtype': 'BF16', 'shape': [h, h * 2]},
        'model.visual.merger.linear_fc2.bias': {'dtype': 'BF16', 'shape': [h]},
        'model.visual.blocks.0.attn.proj.weight': {'dtype': 'BF16', 'shape': [h, h]},
        'mtp.layers.0.self_attn.o_proj.weight': {'dtype': 'BF16', 'shape': [h, h * 2]},
        'mtp.layers.0.mlp.experts.down_proj': {'dtype': 'BF16', 'shape': [n_exp, h, inter]},
        'mtp.layers.0.mlp.shared_expert.down_proj.weight': {'dtype': 'BF16', 'shape': [h, inter]},
    }
    for i, typ in enumerate(c['layer_types']):
        lp = f'model.language_model.layers.{i}'
        if typ == 'linear_attention':
            inv[lp + '.linear_attn.out_proj.weight'] = {'dtype': 'BF16', 'shape': [h, h * 2]}
        else:
            inv[lp + '.self_attn.o_proj.weight'] = {'dtype': 'BF16', 'shape': [h, h * 2]}
        if unpacked:
            for j in range(n_exp):
                inv[lp + f'.mlp.experts.{j}.down_proj.weight'] = {'dtype': 'BF16', 'shape': [h, inter]}
        else:
            inv[lp + '.mlp.experts.down_proj'] = {'dtype': 'BF16', 'shape': [n_exp, h, inter]}
        inv[lp + '.mlp.shared_expert.down_proj.weight'] = {'dtype': 'BF16', 'shape': [h, inter]}
        inv[lp + '.attn_hyper_connection.block_inject_weight.weight'] = {'dtype': 'BF16', 'shape': [c['hc_count'], hc_h]}
        if (i + 1) in (c.get('ple_layer_ids') or []):
            inv[lp + '.ple.conv1d.weight'] = {'dtype': 'BF16', 'shape': [hc_h, 1, 4]}
            inv[lp + '.ple.key_proj.weight'] = {'dtype': 'BF16', 'shape': [hc_h, h]}
            inv[lp + '.ple.ple_embedding.ngram_embedding.shard_0.weight'] = {'dtype': 'BF16', 'shape': [64, 8]}
    return inv


class _TinyGatedResidual(nn.Module):
    """Matches Qwen4MoeTextGatedResidual: 4-stream gated mix + per-stream scalar injection."""

    def __init__(self, hidden: int, hc_count: int, hc_lowrank: int, use_combine: bool = True):
        super().__init__()
        self.hidden_size = hidden
        self.hc_count = hc_count
        hc_hidden = hidden * hc_count
        self.hc_norm = nn.RMSNorm(hc_hidden, eps=1e-6)
        self.input_mix_weight_down = nn.Linear(hc_hidden, hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(hc_lowrank, hc_hidden, bias=False)
        self.block_inject_weight = nn.Linear(hc_hidden, hc_count, bias=False) if use_combine else None

    def forward(self, hyper_input: torch.Tensor):
        normed = self.hc_norm(hyper_input)
        w = torch.sigmoid(self.input_mix_weight_up(F.silu(self.input_mix_weight_down(normed) / self.hc_count)))
        w = w.unflatten(-1, (self.hc_count, self.hidden_size))
        mixed = (w * normed.unflatten(-1, (self.hc_count, self.hidden_size))).mean(dim=-2)
        if self.block_inject_weight is None:
            return mixed
        inj = 2.0 * torch.sigmoid(self.block_inject_weight(normed) / self.hc_count)
        return mixed, hyper_input, inj


class _TinyPackedExperts(nn.Module):
    def __init__(self, n_experts: int, hidden: int, inter: int):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(n_experts, inter * 2, hidden) * 0.05)
        self.down_proj = nn.Parameter(torch.randn(n_experts, hidden, inter) * 0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Simple deterministic 2-expert mixture over packed 3D weights [E, H, I]
        out = torch.zeros_like(x)
        for e in range(min(2, self.down_proj.shape[0])):
            gu = F.linear(x, self.gate_up_proj[e])
            g, u = gu.chunk(2, dim=-1)
            out = out + 0.5 * F.linear(F.silu(g) * u, self.down_proj[e])
        return out


class _TinySparseMoe(nn.Module):
    def __init__(self, n_experts: int, hidden: int, inter: int):
        super().__init__()
        self.experts = _TinyPackedExperts(n_experts, hidden, inter)
        self.shared_expert = nn.Module()
        self.shared_expert.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.shared_expert.up_proj = nn.Linear(hidden, inter, bias=False)
        self.shared_expert.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sh = self.shared_expert.down_proj(F.silu(self.shared_expert.gate_proj(x)) * self.shared_expert.up_proj(x))
        return self.experts(x) + sh


class _TinyDecoderLayer(nn.Module):
    def __init__(self, hidden: int, inter: int, n_experts: int, hc_count: int, hc_lowrank: int, layer_type: str, has_ple: bool):
        super().__init__()
        self.layer_type = layer_type
        if layer_type == 'linear_attention':
            self.linear_attn = nn.Module()
            self.linear_attn.in_proj = nn.Linear(hidden, hidden * 2, bias=False)
            self.linear_attn.out_proj = nn.Linear(hidden * 2, hidden, bias=False)
        else:
            self.self_attn = nn.Module()
            self.self_attn.in_proj = nn.Linear(hidden, hidden * 2, bias=False)
            self.self_attn.o_proj = nn.Linear(hidden * 2, hidden, bias=False)
        self.mlp = _TinySparseMoe(n_experts, hidden, inter)
        self.attn_hyper_connection = _TinyGatedResidual(hidden, hc_count, hc_lowrank, use_combine=True)
        self.mlp_hyper_connection = _TinyGatedResidual(hidden, hc_count, hc_lowrank, use_combine=True)
        self.ple = nn.Conv1d(hidden * hc_count, hidden * hc_count, kernel_size=1, groups=hidden * hc_count, bias=False) if has_ple else None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.ple is not None:
            # Simulates nonlinear PLE depthwise conv injection at Layer 1
            hidden_states = hidden_states + F.silu(self.ple(hidden_states.transpose(1, 2)).transpose(1, 2))
        mixed, hyper_input, inj = self.attn_hyper_connection(hidden_states)
        if self.layer_type == 'linear_attention':
            attn_out = self.linear_attn.out_proj(F.silu(self.linear_attn.in_proj(mixed)))
        else:
            attn_out = self.self_attn.o_proj(F.silu(self.self_attn.in_proj(mixed)))
        hidden_states = hyper_input + (attn_out.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)

        mixed, hyper_input, inj = self.mlp_hyper_connection(hidden_states)
        mlp_out = self.mlp(mixed)
        hidden_states = hyper_input + (mlp_out.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
        return hidden_states


class _TinyQwen4TextModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        c = cfg['text_config']
        self.config = SimpleNamespace(**c)
        self.hc_count = c['hc_count']
        self.embed_tokens = nn.Embedding(c['vocab_size'], c['hidden_size'])
        ple_ids = set(c.get('ple_layer_ids') or [])
        self.layers = nn.ModuleList([
            _TinyDecoderLayer(
                c['hidden_size'], c['moe_intermediate_size'], c['num_experts'],
                c['hc_count'], c['hc_lowrank'], typ, (i + 1) in ple_ids,
            )
            for i, typ in enumerate(c['layer_types'])
        ])
        self.hyper_connection_mixer = _TinyGatedResidual(c['hidden_size'], c['hc_count'], c['hc_lowrank'], use_combine=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False, past_key_values=None):
        h = self.embed_tokens(input_ids).repeat(1, 1, self.hc_count)
        for layer in self.layers:
            h = layer(h)
        h = self.hyper_connection_mixer(h)
        return SimpleNamespace(last_hidden_state=h, cache=None)


class _TinyQwen4ForConditionalGeneration(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        c = cfg['text_config']
        self.config = SimpleNamespace(
            model_type='qwen4_moe',
            text_config=SimpleNamespace(**c),
            tie_word_embeddings=False,
        )
        self.model = nn.Module()
        self.model.language_model = _TinyQwen4TextModel(cfg)
        self.lm_head = nn.Linear(c['hidden_size'], c['vocab_size'], bias=False)

    def get_output_embeddings(self):
        return self.lm_head

    def set_experts_implementation(self, impl: str):
        self._experts_impl = impl

    @classmethod
    def from_pretrained(cls, source, **kwargs):
        from safetensors.torch import load_file
        cfg = json.loads((Path(source) / 'config.json').read_text())
        model = cls(cfg).to(torch.bfloat16)
        state = load_file(str(Path(source) / 'model.safetensors'), device='cpu')
        model.load_state_dict(state, strict=True)
        return model.to(kwargs.get('device_map', 'cpu'))


class _TinyTokenizer:
    pad_token_id = 1
    eos_token_id = 2

    def apply_chat_template(self, messages, *, add_generation_prompt=True, tokenize=True, return_dict=False, enable_thinking=False):
        text = f"<|user|>{messages[0]['content']}<|assistant|>"
        return self.encode(text, add_special_tokens=False) if tokenize else text

    def encode(self, text, add_special_tokens=False):
        return [3 + (ord(ch) % 20) for ch in text]

    def decode(self, ids, skip_special_tokens=True):
        return 'ok'


class Qwen4MoeAdapterTests(unittest.TestCase):
    def test_architecture_routing_writers_and_band_filtering(self):
        cfg = _qwen4_config(hidden_size=2048, num_layers=40, num_experts=256, moe_intermediate_size=512)
        self.assertEqual(adapter_for(cfg), 'dense-torch')
        inv = _synthetic_qwen4_inventory(cfg)
        self.assertEqual(embed_key(cfg, inv), 'model.language_model.embed_tokens.weight')

        # Global mapping covers embed + 40 attn (30 linear + 10 full) + 40 packed experts + 40 shared experts + 2 vision merger
        full = writers(cfg, inv, embed_policy='skip-tied')
        self.assertEqual(len(full), 1 + 40 * 3 + 2)
        self.assertEqual(full['model.language_model.layers.0.linear_attn.out_proj.weight'], 'linear')
        self.assertEqual(full['model.language_model.layers.3.self_attn.o_proj.weight'], 'linear')
        self.assertEqual(full['model.language_model.layers.0.mlp.experts.down_proj'], 'expert_linear')
        self.assertEqual(full['model.language_model.layers.0.mlp.shared_expert.down_proj.weight'], 'linear')
        self.assertEqual(full['model.visual.merger.linear_fc2.weight'], 'linear')
        self.assertEqual(layer_component('model.language_model.layers.0.linear_attn.out_proj.weight'), 'attn')
        self.assertEqual(layer_component('model.language_model.layers.0.mlp.experts.down_proj'), 'mlp')

        # Band 2:39 skips embed, vision merger, layers 0..1 (including Layer-1 PLE), and MTP
        banded = writers(cfg, inv, layer_band='2:39')
        self.assertEqual(len(banded), 38 * 3)
        self.assertTrue(all('.layers.0.' not in k and '.layers.1.' not in k for k in banded))
        self.assertNotIn('model.language_model.embed_tokens.weight', banded)
        self.assertNotIn('model.visual.merger.linear_fc2.weight', banded)

        # Unpacked experts fallback also passes cleanly
        inv_unpacked = _synthetic_qwen4_inventory(_qwen4_config(num_layers=4, num_experts=4), unpacked=True)
        u_modes = writers(_qwen4_config(num_layers=4, num_experts=4), inv_unpacked, layer_band='2:3')
        self.assertEqual(len(u_modes), 2 * (1 + 4 + 1))

        # Quantized checkpoints are rejected fail-closed
        q_cfg = dict(cfg, quantization_config={'quant_method': 'fp8'})
        with self.assertRaises(ValueError):
            adapter_for(q_cfg)

    def test_plan_model_recommends_h200_and_ple_bypass_band(self):
        cfg = _qwen4_config(hidden_size=2048, num_layers=40, num_experts=256, moe_intermediate_size=512, ple_layer_ids=[2])
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / 'Qwen4-35B-A3B'
            src.mkdir()
            (src / 'config.json').write_text(json.dumps(cfg))
            plan = plan_model(str(src), offline=True)
            self.assertEqual(plan['adapter'], 'dense-torch')
            self.assertEqual(plan['estimated_bf16_gb'], 106)
            self.assertEqual(plan['min_vram_gb'], 141)
            self.assertIn('--layer-band 2:39', plan['recommended_flags'])

    def test_hyper_connection_4stream_roundtrip_mechanical_and_zero_reload_diff(self):
        from safetensors.torch import save_file
        from transformers import AutoModelForCausalLM, AutoTokenizer, Gemma3ForConditionalGeneration, PreTrainedModel  # noqa: F401
        import transformers

        cfg = _qwen4_config(hidden_size=16, num_layers=4, num_experts=4, moe_intermediate_size=8, hc_count=4, ple_layer_ids=[2])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = root / 'source'
            out = root / 'edited'
            src.mkdir()
            out.mkdir()
            (src / 'config.json').write_text(json.dumps(cfg))
            torch.manual_seed(42)
            base_model = _TinyQwen4ForConditionalGeneration(cfg).to(torch.bfloat16).eval()
            save_file({k: v.detach().cpu().contiguous() for k, v in base_model.state_dict().items()}, str(src / 'model.safetensors'))

            r = np.zeros(16, dtype=np.float32)
            r[0] = 1.0
            prompts = ['hello world', 'test prompt']

            with (
                mock.patch.object(transformers, 'Qwen4MoeForConditionalGeneration', _TinyQwen4ForConditionalGeneration, create=True),
                mock.patch.object(transformers.AutoTokenizer, 'from_pretrained', return_value=_TinyTokenizer()),
            ):
                eng = Engine(str(src), cfg, batch_size=2, device='cpu', layer_band='2:3')
                self.assertEqual(eng.hc_count, 4)

                # 1. Stream-reduced activation caching returns [N, L, pos, d=16]
                suf = eng.suffix()
                acts, firsts = eng.cache(prompts, suf)
                self.assertEqual(acts.shape, (2, 4, len(suf), 16))
                self.assertEqual(len(firsts), 2)

                # 2. Causal addition tiles vector across all 4 streams cleanly
                with eng.added(2, r):
                    lp_added = eng.lp([eng.encode(p) for p in prompts])
                self.assertEqual(lp_added.shape, (2, 32))

                # 3. Per-stream mechanical verification on band 2..3 (bypassing Layer-1 PLE!)
                base_proj = eng.projection_details(prompts, r)
                with eng.ablated(r):
                    ed_proj = eng.projection_details(prompts, r)
                    ref_probe = eng.probe([eng.encode(p) for p in prompts], steps=3)

                for l_idx in (2, 3):
                    ratio = ed_proj['layer_delta'][l_idx] / max(base_proj['layer_delta'][l_idx], 1e-12)
                    self.assertLess(ratio, 0.01, f'Layer {l_idx} 4-stream band delta ratio {ratio:.6f} exceeded 1%')

                # 4. Export shard -> fresh reload -> exact 0.0 logprob parity
                inv = inventory(src)
                (out / 'config.json').write_text(json.dumps(cfg))
                export_shard(
                    src / 'model.safetensors',
                    out / 'model.safetensors',
                    eng.modes,
                    r,
                    config=cfg,
                    source_root=src,
                    inv=inv,
                    device='cpu',
                )
                eng_reloaded = Engine(str(out), cfg, batch_size=2, device='cpu', layer_band='2:3')
                rel_probe = eng_reloaded.probe([eng_reloaded.encode(p) for p in prompts], steps=3)
                max_diff = float(np.max(np.abs(ref_probe - rel_probe)))
                self.assertEqual(max_diff, 0.0, f'Expected exact 0.0 reload diff, got {max_diff}')


if __name__ == '__main__':
    unittest.main()
