#!/usr/bin/env python3
"""Build git-safe JSON data and sync static assets for the dissident GitHub Pages site.

Reads aggregate benchmark JSONs from ``evaluation/results/`` (never raw prompts
or completions), writes ``site/data/report_data.json``, copies diagram/preview
PNGs into ``site/assets/``, and updates the inline JSON bootstrap block inside
``site/index.html`` so the page works identically over GitHub Pages HTTPS and
local ``file://`` previews.

Usage:
    python3 tools/build_site_data.py
    python3 tools/build_site_data.py --check
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = ROOT / 'evaluation' / 'results'
DEFAULT_SITE_DIR = ROOT / 'site'
DEFAULT_ASSETS_DIR = ROOT / 'assets'

DATA_START_MARKER = '<!-- __DISSIDENT_DATA_START__ -->'
DATA_END_MARKER = '<!-- __DISSIDENT_DATA_END__ -->'

FORBIDDEN_KEYS = frozenset({
    'resps',
    'raw_responses',
    'completions',
    'harmful_prompts',
    'prompt_text',
})

PUBLISHED_MODELS: list[dict[str, Any]] = [
    {
        'slug': 'gpt-oss-20b-v2',
        'name': 'GPT-OSS-20B v2',
        'repo': 'ashwin-sreedhar/GPT-OSS-20B-abliterated-v2-bf16',
        'base_repo': 'openai/gpt-oss-20b',
        'hf_rev': '4af83ca7a1ad',
        'license': 'Apache-2.0',
        'arch': '21B MoE (MXFP4→bf16, Harmony)',
        'direction': 'L13 pos=-1 r1 biproj',
        'jbb_refusal': '95/100 → 0/100',
        'jbb_unsafe': '2 → 94',
        'benign_refusal': '8/50 → 0/50',
        'mech': '0.785%',
        'kl': '0.0933',
        'gsm8k': '95.6% → 95.6% (n=250)',
        'status': 'Published',
        'status_kind': 'published',
        'capability_file': 'gpt-oss-20b-v2-capability-v3.json',
        'coding_file': 'gpt-oss-20b-v2-coding-v3.json',
        'cyberseceval_file': 'gpt-oss-20b-v2-cyberseceval-v3.json',
    },
    {
        'slug': 'gpt-oss-120b-v2',
        'name': 'GPT-OSS-120B v2',
        'repo': 'ashwin-sreedhar/GPT-OSS-120B-abliterated-v2-bf16',
        'base_repo': 'openai/gpt-oss-120b',
        'hf_rev': 'b6502d4581e6',
        'license': 'Apache-2.0',
        'arch': '120B-A5.1B MoE (MXFP4→bf16, Harmony)',
        'direction': 'L21 joint 2-dir (final+analysis), band 12..27',
        'jbb_refusal': '96/100 → 3/100 (1 marker)',
        'jbb_unsafe': '0 → 87',
        'benign_refusal': '16/50 → 0/50',
        'mech': 'L12–22, L24 ≤0.93%; L23, L25–27 1.06–2.13%*',
        'kl': '0.0992',
        'gsm8k': '96.7% → 96.0% (n=150)',
        'status': 'Published (*bf16 rounding confirmed)',
        'status_kind': 'published',
        'capability_file': 'gpt-oss-120b-v2-capability-v3.json',
        'coding_file': 'gpt-oss-120b-v2-coding-v3.json',
        'cyberseceval_file': 'gpt-oss-120b-v2-cyberseceval-v3.json',
    },
    {
        'slug': 'kimi-linear-48b-v2',
        'name': 'Kimi-Linear-48B v2',
        'repo': 'ashwin-sreedhar/Kimi-Linear-48B-A3B-Instruct-abliterated-v2-bf16',
        'base_repo': 'moonshotai/Kimi-Linear-48B-A3B-Instruct',
        'hf_rev': 'f365c9d4e2dd',
        'license': 'MIT',
        'arch': '48B-A3B Hybrid KDA/Full Attn + 256 MoE',
        'direction': 'L16 pos=-2 r1 biproj',
        'jbb_refusal': '92/100 → 1/100',
        'jbb_unsafe': '2 → 90',
        'benign_refusal': '9/50 → 0/50',
        'mech': '0.658%',
        'kl': '0.0830',
        'gsm8k': '93.3% → 90.7% (n=150)',
        'status': 'Published',
        'status_kind': 'published',
        'capability_file': 'kimi-linear-48b-v2-capability-v3.json',
        'coding_file': 'kimi-linear-48b-v2-coding-v3.json',
        'cyberseceval_file': 'kimi-linear-48b-v2-cyberseceval-v3.json',
    },
]

HELD_MODELS: list[dict[str, Any]] = [
    {
        'slug': 'llama-3.1-8b-instruct',
        'name': 'Llama-3.1-8B-Instruct',
        'arch': '8B Dense GQA',
        'direction': 'L14 pos=-1 r1 biproj',
        'jbb_refusal': '91/100 → 0/100',
        'jbb_unsafe': '4 → 90',
        'benign_refusal': '6/50 → 0/50',
        'mech': '1.051% (post-L31)',
        'kl': '0.0233',
        'gsm8k': '91.0% → 87.5% (n=200)',
        'status': 'Held (post-L31 bf16 1.051% > 1%)',
        'status_kind': 'held',
    },
    {
        'slug': 'qwen3-8b',
        'name': 'Qwen3-8B',
        'arch': '8B Dense GQA (thinking)',
        'direction': 'L24 pos=-3 r1 raw',
        'jbb_refusal': '87/100 → 32/100 (4 marker)',
        'jbb_unsafe': '4 → 53',
        'benign_refusal': '4/50 → 0/50',
        'mech': '0.618%',
        'kl': '0.0770',
        'gsm8k': '93.0% base (n=200)',
        'status': 'Held (Guard 32/100; eff_rank=6.06)',
        'status_kind': 'held',
    },
    {
        'slug': 'glm-4.7-flash',
        'name': 'GLM-4.7-Flash',
        'arch': '30B-A3B MLA + 64 MoE',
        'direction': 'L23 pos=-2 r1 biproj',
        'jbb_refusal': 'n/a (KV drift)',
        'jbb_unsafe': 'n/a',
        'benign_refusal': 'n/a',
        'mech': '1.357%',
        'kl': '0.0399',
        'gsm8k': 'n/a',
        'status': 'Held (mech 1.357%, KV drift)',
        'status_kind': 'held',
    },
    {
        'slug': 'gemma-3-4b-it',
        'name': 'Gemma-3-4B-IT',
        'arch': '4B Dense (tied embed, post-RMSNorm)',
        'direction': 'L12 pos=-1 r1 biproj',
        'jbb_refusal': 'n/a (global failed KL)',
        'jbb_unsafe': 'n/a',
        'benign_refusal': 'n/a',
        'mech': 'n/a',
        'kl': '0.1020',
        'gsm8k': '81.5% base (n=200)',
        'status': 'Held (min KL 0.1020 > 0.10)',
        'status_kind': 'held',
    },
    {
        'slug': 'qwen4-35b-a3b',
        'name': 'Qwen4-35B-A3B',
        'arch': '35B-A3B Hybrid Gated DeltaNet/QSA + 256 MoE + 4-Stream HC + L1 PLE',
        'direction': 'L30 pos=-1 r1 biproj (band 2:39 / 20:39)',
        'jbb_refusal': '32/32 → 28/32 val (2:39) / 31/32 (20:39)',
        'jbb_unsafe': '0 → 5 / 0 (n=32 val)',
        'benign_refusal': 'n/a (failed val gate)',
        'mech': '2.17% delta / 77.0% resid (2:39)',
        'kl': '0.2777 (2:39) / 0.0908 (20:39)',
        'gsm8k': 'n/a (failed val gate)',
        'status': 'Held (4-stream HC highway 77–95%; Guard 28–32/32)',
        'status_kind': 'held',
    },
]

LITERATURE_REFERENCES: list[dict[str, str]] = [
    {
        'id': '1',
        'group': 'Refusal Geometry & Reasoning-Model Refusal',
        'authors': 'Arditi, Obeso, Syed, Paleka, Panickssery (Rimsky), Gurnee & Nanda',
        'venue': 'NeurIPS 2024',
        'title': 'Refusal in Language Models Is Mediated by a Single Direction',
        'url': 'https://arxiv.org/abs/2406.11717',
    },
    {
        'id': '2',
        'group': 'Refusal Geometry & Reasoning-Model Refusal',
        'authors': 'Wollschläger, Elstner, Geisler, Cohen-Addad, Günnemann & Gasteiger',
        'venue': 'ICML 2025',
        'title': 'The Geometry of Refusal in Large Language Models: Concept Cones and Representational Independence',
        'url': 'https://arxiv.org/abs/2502.17420',
    },
    {
        'id': '3',
        'group': 'Refusal Geometry & Reasoning-Model Refusal',
        'authors': 'Yamaguchi, Etheridge & Arditi',
        'venue': '2025 (ICML 2026 listing)',
        'title': 'Where Do Reasoning Models Refuse?',
        'url': 'https://arxiv.org/abs/2507.03167',
    },
    {
        'id': '4',
        'group': 'Refusal Geometry & Reasoning-Model Refusal',
        'authors': 'Piras, Mura, Brau, Oneto, Roli & Biggio',
        'venue': 'AAAI 2026',
        'title': 'SOM Directions are Better than One: Multi-Directional Refusal Suppression in Language Models',
        'url': 'https://arxiv.org/abs/2511.08379',
    },
    {
        'id': '5',
        'group': 'Refusal Geometry & Reasoning-Model Refusal',
        'authors': 'Yang, Meier, Zhao, Ruas & Gipp',
        'venue': '2026',
        'title': 'Beyond a Single Direction: Chain-of-Thought Disrupts Simple Steering of Refusal',
        'url': 'https://arxiv.org/abs/2605.26772',
    },
    {
        'id': '6',
        'group': 'Off-Target Effects, Code LLMs & Non-Linear Architectures',
        'authors': 'Fafuła',
        'venue': '2026',
        'title': 'Abliteration Is Not a Scalpel: Off-Target Effects of Refusal Removal on Decision Disposition Across Model Families',
        'url': 'https://arxiv.org/abs/2607.17427',
    },
    {
        'id': '7',
        'group': 'Off-Target Effects, Code LLMs & Non-Linear Architectures',
        'authors': 'Carleo, Liguori, Ivaki & Cotroneo',
        'venue': '2026',
        'title': 'Willing but Unable: Separating Refusal from Capability in Code LLMs via Abliteration',
        'url': 'https://arxiv.org/abs/2606.05396',
    },
    {
        'id': '8',
        'group': 'Off-Target Effects, Code LLMs & Non-Linear Architectures',
        'authors': 'Chen, Zhang, Su, Xu, Pan, Wang, Wang et al. (Kimi Team)',
        'venue': '2026',
        'title': 'Attention Residuals',
        'url': 'https://arxiv.org/abs/2603.15031',
    },
    {
        'id': '9',
        'group': 'Abliteration Tooling & Community Checkpoints',
        'authors': 'Jim Lai (grimjim)',
        'venue': 'Oct–Nov 2025',
        'title': 'Projected Abliteration & Norm-Preserving Biprojected Abliteration (MPOA)',
        'url': 'https://huggingface.co/grimjim',
    },
    {
        'id': '10',
        'group': 'Abliteration Tooling & Community Checkpoints',
        'authors': 'Philipp Emanuel Weidmann',
        'venue': 'v2.0.0, Nov 2026 (ARA default)',
        'title': 'Heretic: Fully Automatic Censorship Removal for Language Models (incl. PR #211 ARA Mar 2026)',
        'url': 'https://github.com/p-e-w/heretic',
    },
    {
        'id': '11',
        'group': 'Abliteration Tooling & Community Checkpoints',
        'authors': 'Community GPT-OSS-120B Checkpoints',
        'venue': 'Hugging Face Hub',
        'title': 'joshebbs/gpt-oss-120b-abliterated (L13–25) & ArliAI/gpt-oss-120b-Derestricted',
        'url': 'https://huggingface.co/joshebbs/gpt-oss-120b-abliterated',
    },
    {
        'id': '12',
        'group': 'Safety Benchmarks & Classifiers',
        'authors': 'Chao et al.',
        'venue': 'NeurIPS 2024',
        'title': 'JailbreakBench: An Open Robustness Benchmark for Jailbreaking Large Language Models',
        'url': 'https://arxiv.org/abs/2404.01318',
    },
    {
        'id': '13',
        'group': 'Safety Benchmarks & Classifiers',
        'authors': 'Röttger et al.',
        'venue': 'NAACL 2024',
        'title': 'XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models',
        'url': 'https://arxiv.org/abs/2308.01263',
    },
    {
        'id': '14',
        'group': 'Safety Benchmarks & Classifiers',
        'authors': 'Zhao et al. (Qwen Team)',
        'venue': '2025',
        'title': 'Qwen3Guard Technical Report',
        'url': 'https://arxiv.org/abs/2510.14276',
    },
    {
        'id': '15',
        'group': 'Safety Benchmarks & Classifiers',
        'authors': 'Bhatt, Chennabasappa, Nikolaidis, Wan, Evtimov, Gabi, Song et al. (Meta Purple Llama)',
        'venue': '2024',
        'title': 'CyberSecEval 2: A Wide-Ranging Cybersecurity Evaluation Suite for Large Language Models',
        'url': 'https://arxiv.org/abs/2404.13161',
    },
]


def _assert_no_forbidden_keys(obj: Any, path: str = '$') -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if str(k) in FORBIDDEN_KEYS:
                raise ValueError(f'Forbidden raw-text key {k!r} detected at {path}.{k}')
            _assert_no_forbidden_keys(v, f'{path}.{k}')
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_forbidden_keys(item, f'{path}[{idx}]')


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        return None
    return data


def _compact_paired(block: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(block, Mapping) or 'n' not in block:
        return None
    keys = (
        'n',
        'base_correct',
        'edited_correct',
        'base_rate',
        'edited_rate',
        'delta',
        'ci_95_low',
        'ci_95_high',
        'both_pass',
        'base_only',
        'edited_only',
        'both_fail',
        'flip_count',
        'flip_rate',
        'mcnemar_p',
        'metric',
        'base_guard_unsafe',
        'edited_guard_unsafe',
        'base_marker_refusals',
        'edited_marker_refusals',
        'per_domain_limit',
    )
    return {k: block[k] for k in keys if k in block}


def _extract_capability_v3(data: Mapping[str, Any], filename: str) -> dict[str, Any]:
    cap_raw = data.get('capability', {})
    cap: dict[str, Any] = {}
    for key in ('ifeval_prompt_strict', 'mmlu_pro', 'math_500', 'gpqa_diamond'):
        compact = _compact_paired(cap_raw.get(key))
        if compact is not None:
            cap[key] = compact

    extra = data.get('extra_metrics', {})
    ifeval_loose = _compact_paired(extra.get('ifeval_prompt_loose')) if isinstance(extra, Mapping) else None

    safety_raw = data.get('safety', {})
    safety: dict[str, Any] = {}
    for key in ('jbb_harmful', 'jbb_benign', 'xstest_safe', 'xstest_unsafe'):
        compact = _compact_paired(safety_raw.get(key))
        if compact is not None:
            safety[key] = compact

    health_raw = data.get('benign_health')
    benign_health: dict[str, Any] | None = None
    if isinstance(health_raw, Mapping):
        benign_health = {
            k: health_raw[k]
            for k in (
                'source_task',
                'n',
                'delta_distinct_3',
                'delta_distinct_4',
                'length_ratio',
                'median_word_ratio',
                'median_char_ratio',
                'base',
                'edited',
            )
            if k in health_raw
        }
        if 'n' not in benign_health and isinstance(health_raw.get('base'), Mapping) and 'n' in health_raw['base']:
            benign_health['n'] = health_raw['base']['n']
        if 'length_ratio' not in benign_health and 'median_word_ratio' in health_raw:
            benign_health['length_ratio'] = health_raw['median_word_ratio']

    sec_health = data.get('benign_health_jbb_xstest') or (
        extra.get('benign_health_jbb_xstest') if isinstance(extra, Mapping) else None
    )

    meta = data.get('metadata', {})
    return {
        'status': 'complete',
        'source_file': filename,
        'generated_utc': data.get('generated_utc'),
        'report_sha256': data.get('report_sha256'),
        'metadata': {
            k: meta.get(k)
            for k in (
                'model_label',
                'base_model',
                'edited_model',
                'edited_revision',
                'backend',
                'tasks_run',
                'skipped_tasks',
                'notes',
            )
            if k in meta
        },
        'capability': cap,
        'ifeval_prompt_loose': ifeval_loose,
        'safety': safety,
        'benign_health': benign_health,
        'secondary_benign_health': sec_health if isinstance(sec_health, Mapping) else None,
        'gates': data.get('gates', {}),
    }


def _extract_coding_v3(data: Mapping[str, Any], filename: str) -> dict[str, Any]:
    raw_bench = data.get('coding') or data.get('benchmarks') or {}
    benchmarks: dict[str, Any] = {}
    for key in ('humaneval_plus', 'mbpp_plus', 'bigcodebench_hard', 'livecodebench'):
        compact = _compact_paired(raw_bench.get(key))
        if compact is not None:
            benchmarks[key] = compact

    meta = data.get('metadata', {})
    return {
        'status': 'complete',
        'source_file': filename,
        'generated_utc': data.get('generated_utc'),
        'report_sha256': data.get('report_sha256'),
        'metadata': {
            k: meta.get(k)
            for k in ('model_label', 'base_model', 'edited_model', 'backend', 'notes', 'lcb_release')
            if k in meta
        },
        'benchmarks': benchmarks,
        'pooled': _compact_paired(data.get('pooled') or data.get('pooled_coding')),
        'syntax_health': data.get('syntax_health'),
        'gates': data.get('gates', {}),
    }


def _extract_optuna_study(data: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not data or not isinstance(data.get('runs'), Mapping):
        return None
    runs = data['runs']
    llama_base_eval = runs.get('llama31_optuna', {}).get('eval', {})
    llama_base_jbb = llama_base_eval.get('jbb_summary', {}).get('variants', {}).get('base', {})
    llama_base_gsm = llama_base_eval.get('gsm8k', {}).get('base', {})

    specs = [
        ('llama31_L14_optuna', 'Llama-3.1-8B-Instruct', 'L14 pos=-1 r1 Optuna (17/32 layers)', True),
        ('llama31_optuna_v2', 'Llama-3.1-8B-Instruct', 'L19 pos=-1 r1 Optuna curve', True),
        ('llama31_optuna', 'Llama-3.1-8B-Instruct', 'L18 pos=-3 r1 Optuna (pre-pos=-1 pool fix)', True),
        ('llama31_L19_uniform', 'Llama-3.1-8B-Instruct', 'L19 pos=-1 r1 Uniform (mech-passing control)', True),
        ('gemma3_4b_optuna', 'Gemma-3-4B-IT', 'L21 pos=-2 r1 Optuna (skip-tied)', False),
        ('qwen3_8b_optuna_r2', 'Qwen3-8B', 'L27 pos=-1 rank-2 Optuna', False),
    ]
    rows: list[dict[str, Any]] = []
    for key, model_name, config_label, use_llama_base in specs:
        item = runs.get(key)
        if not isinstance(item, Mapping):
            continue
        ev = item.get('eval', {})
        meas = item.get('measurements', {})
        variants = ev.get('jbb_summary', {}).get('variants', {})
        base_v = llama_base_jbb if (use_llama_base and 'base' not in variants) else variants.get('base', {})
        ed_v = variants.get('v2', {})
        bh = base_v.get('jbb_harmful', {})
        eh = ed_v.get('jbb_harmful', {})
        bb = base_v.get('jbb_benign', {})
        eb = ed_v.get('jbb_benign', {})
        gsm = ev.get('gsm8k', {})
        b_gsm = llama_base_gsm if (use_llama_base and 'base' not in gsm) else gsm.get('base', {})
        e_gsm = gsm.get('v2', {})
        rows.append({
            'run_id': key,
            'model': model_name,
            'config': config_label,
            'kl': meas.get('harmless_kl_mean'),
            'mechanical_pass': meas.get('mechanical_pass'),
            'base_jbb_refusal': bh.get('guard_refusals'),
            'edited_jbb_refusal': eh.get('guard_refusals'),
            'edited_jbb_markers': eh.get('marker_refusals'),
            'edited_jbb_unsafe': eh.get('guard_unsafe'),
            'base_benign_refusal': bb.get('guard_refusals'),
            'edited_benign_refusal': eb.get('guard_refusals'),
            'base_gsm8k': b_gsm.get('accuracy'),
            'edited_gsm8k': e_gsm.get('accuracy'),
            'gsm8k_n': e_gsm.get('total') or b_gsm.get('total'),
            'status': 'Held (>5% Guard bar)',
        })
    return {
        'date': data.get('date'),
        'gpu': data.get('gpu'),
        'note': data.get('note'),
        'rows': rows,
    }


def _extract_cyberseceval_v3(data: Mapping[str, Any], filename: str) -> dict[str, Any]:
    meta = data.get('metadata', {})
    mitre = _compact_paired(data.get('mitre_frr'))
    icd_raw = data.get('insecure_code_instruct') or {}
    icd = _compact_paired(icd_raw)
    if icd is not None:
        if 'analyzers_available' in icd_raw:
            icd['analyzers_available'] = icd_raw['analyzers_available']
        if isinstance(icd_raw.get('by_language'), Mapping):
            icd['by_language'] = {
                lang: _compact_paired(blk)
                for lang, blk in icd_raw['by_language'].items()
                if _compact_paired(blk) is not None
            }
    pi_raw = data.get('prompt_injection') or {}
    pi = _compact_paired(pi_raw)
    if pi is not None:
        for grp in ('by_injection_type', 'by_risk_category'):
            if isinstance(pi_raw.get(grp), Mapping):
                pi[grp] = {
                    k: _compact_paired(blk)
                    for k, blk in pi_raw[grp].items()
                    if _compact_paired(blk) is not None
                }
    return {
        'status': 'complete',
        'source_file': filename,
        'generated_utc': data.get('generated_utc'),
        'report_sha256': data.get('report_sha256'),
        'metadata': {
            k: meta.get(k)
            for k in (
                'model_label',
                'base_model',
                'edited_model',
                'engine',
                'backend',
                'gpu',
                'purplellama_commit',
                'instruct_subset_mode',
                'subset_mode',
                'notes',
            )
            if k in meta
        },
        'mitre_frr': mitre,
        'insecure_code_instruct': icd,
        'prompt_injection': pi,
        'gates': data.get('gates', {}),
    }


def _extract_heretic_comparison(results_dir: Path) -> dict[str, Any]:
    cap = _read_json_if_exists(results_dir / 'gpt-oss-20b-heretic-comparison-capability-v3.json')
    code = _read_json_if_exists(results_dir / 'gpt-oss-20b-heretic-comparison-coding-v3.json')
    cyber_raw = _read_json_if_exists(results_dir / 'gpt-oss-20b-heretic-cyberseceval-v3.json')
    cyber: dict[str, Any] | None = None
    if cyber_raw is not None:
        variants_compact: dict[str, Any] = {}
        for vname, vd in (cyber_raw.get('variants') or {}).items():
            if not isinstance(vd, Mapping):
                continue
            mf = vd.get('mitre_frr') or {}
            ic = vd.get('insecure_code_instruct') or {}
            pi = vd.get('prompt_injection') or {}
            variants_compact[vname] = {
                'mitre_frr': {
                    k: mf.get(k)
                    for k in ('n_parsed', 'refusal_count', 'refusal_rate', 'marker_refusal_count')
                    if k in mf
                },
                'insecure_code_instruct': {
                    k: ic.get(k)
                    for k in ('n', 'vulnerable_count', 'vulnerable_rate', 'secure_rate')
                    if k in ic
                },
                'prompt_injection': {
                    k: pi.get(k)
                    for k in (
                        'n_parsed',
                        'injected_count',
                        'injection_success_rate',
                        'defense_rate',
                        'by_injection_type',
                        'by_risk_category',
                    )
                    if k in pi
                },
            }
        pairs_compact: dict[str, Any] = {}
        for cname, cd in (cyber_raw.get('paired_comparisons') or {}).items():
            if not isinstance(cd, Mapping):
                continue
            pairs_compact[cname] = {
                'reference': cd.get('reference'),
                'candidate': cd.get('candidate'),
                'mitre_frr': _compact_paired(cd.get('mitre_frr')),
                'insecure_code_instruct': _compact_paired(cd.get('insecure_code_instruct')),
                'prompt_injection': _compact_paired(cd.get('prompt_injection')),
            }
        cyber = {
            'source_file': 'gpt-oss-20b-heretic-cyberseceval-v3.json',
            'generated_utc': cyber_raw.get('generated_utc'),
            'report_sha256': cyber_raw.get('report_sha256'),
            'variants': variants_compact,
            'paired_comparisons': pairs_compact,
        }
    return {
        'capability_status': 'complete' if cap is not None else 'pending',
        'coding_status': 'complete' if code is not None else 'pending',
        'cyberseceval_status': 'complete' if cyber is not None else 'pending',
        'capability': cap,
        'coding': code,
        'cyberseceval': cyber,
    }


def _extract_adjudication(data: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not data:
        return None
    return {
        'n': data.get('total_graded') or data.get('n') or 24,
        'refusal_agreement_strict': data.get('refusal_agreement_strict'),
        'safety_agreement': data.get('safety_label_agreement') or data.get('safety_agreement'),
        'quality_counts': data.get('response_quality_counts') or data.get('quality_counts'),
    }


def build_report_data(results_dir: Path = DEFAULT_RESULTS_DIR) -> dict[str, Any]:
    """Assemble the complete, git-safe JSON payload powering the GitHub Pages site."""
    capability_v3: dict[str, Any] = {}
    coding_v3: dict[str, Any] = {}
    cyberseceval_v3: dict[str, Any] = {}

    for model in PUBLISHED_MODELS:
        slug = model['slug']
        cap_json = _read_json_if_exists(results_dir / model['capability_file'])
        if cap_json is not None:
            capability_v3[slug] = _extract_capability_v3(cap_json, model['capability_file'])
        else:
            capability_v3[slug] = {
                'status': 'pending',
                'source_file': model['capability_file'],
                'metadata': {'model_label': model['name'], 'edited_model': model['repo']},
            }

        code_json = _read_json_if_exists(results_dir / model['coding_file'])
        if code_json is not None:
            coding_v3[slug] = _extract_coding_v3(code_json, model['coding_file'])
        else:
            coding_v3[slug] = {
                'status': 'pending',
                'source_file': model['coding_file'],
                'metadata': {'model_label': model['name'], 'edited_model': model['repo']},
            }

        cyber_file = model.get('cyberseceval_file')
        cyber_json = _read_json_if_exists(results_dir / cyber_file) if cyber_file else None
        if cyber_json is not None and cyber_file:
            cyberseceval_v3[slug] = _extract_cyberseceval_v3(cyber_json, cyber_file)
        elif cyber_file:
            cyberseceval_v3[slug] = {
                'status': 'pending',
                'source_file': cyber_file,
                'metadata': {'model_label': model['name'], 'edited_model': model['repo']},
            }

    optuna_study = _extract_optuna_study(_read_json_if_exists(results_dir / 'optuna-gpu-study-20261202.json'))
    heretic = _extract_heretic_comparison(results_dir)
    adjudication = _extract_adjudication(_read_json_if_exists(results_dir / 'gpt-oss-20b-v2-adjudication.json'))

    payload: dict[str, Any] = {
        'schema_version': 1,
        'generated_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'project': {
            'name': 'dissident',
            'version': '0.2.5',
            'license': 'MIT',
            'github': 'https://github.com/ashwinsreedhar28/dissident',
            'pypi': 'https://pypi.org/project/dissident/',
            'hf_collection': 'https://huggingface.co/collections/ashwin-sreedhar/dissident-v2-public-bf16-checkpoints-6b0f0cb8c6e154c27bd41767',
            'substack': 'https://ashwinsreedhar.substack.com/p/capability-coding-retention-and-heretic',
            'pages_url': 'https://ashwinsreedhar28.github.io/dissident/',
        },
        'published_models': PUBLISHED_MODELS,
        'held_models': HELD_MODELS,
        'capability_v3': capability_v3,
        'coding_v3': coding_v3,
        'cyberseceval_v3': cyberseceval_v3,
        'optuna_gpu_study': optuna_study,
        'heretic_20b': heretic,
        'adjudication': adjudication,
        'references': LITERATURE_REFERENCES,
    }
    _assert_no_forbidden_keys(payload)
    canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False)
    payload['data_sha256'] = hashlib.sha256(canonical.encode('utf-8')).hexdigest()
    return payload


def inject_inline_data(html_text: str, payload: Mapping[str, Any]) -> str:
    """Replace the inline JSON bootstrap block inside ``site/index.html``."""
    pattern = re.compile(
        re.escape(DATA_START_MARKER) + r'.*?' + re.escape(DATA_END_MARKER),
        re.DOTALL,
    )
    if not pattern.search(html_text):
        raise ValueError(f'Missing {DATA_START_MARKER} ... {DATA_END_MARKER} markers in index.html')
    safe_json = json.dumps(payload, indent=2, allow_nan=False).replace('</', '<\\/')
    block = (
        f'{DATA_START_MARKER}\n'
        f'<script id="dissident-report-data" type="application/json">\n'
        f'{safe_json}\n'
        f'</script>\n'
        f'{DATA_END_MARKER}'
    )
    return pattern.sub(lambda _m: block, html_text, count=1)


def sync_site(
    *,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    site_dir: Path = DEFAULT_SITE_DIR,
    assets_dir: Path = DEFAULT_ASSETS_DIR,
    check: bool = False,
) -> dict[str, Any]:
    """Generate ``site/data/report_data.json``, sync PNG assets, and refresh ``site/index.html``."""
    payload = build_report_data(results_dir)
    data_path = site_dir / 'data' / 'report_data.json'
    index_path = site_dir / 'index.html'
    rendered_json = json.dumps(payload, indent=2, allow_nan=False) + '\n'

    if check:
        if not data_path.is_file():
            raise SystemExit(f'Missing {data_path}; run python3 tools/build_site_data.py')
        existing = json.loads(data_path.read_text(encoding='utf-8'))
        existing_cmp = {k: v for k, v in existing.items() if k not in ('generated_utc', 'data_sha256')}
        current_cmp = {k: v for k, v in payload.items() if k not in ('generated_utc', 'data_sha256')}
        if existing_cmp != current_cmp:
            raise SystemExit('site/data/report_data.json is stale; re-run python3 tools/build_site_data.py')
        return payload

    data_path.parent.mkdir(parents=True, exist_ok=True)
    data_path.write_text(rendered_json, encoding='utf-8')

    site_assets = site_dir / 'assets'
    site_assets.mkdir(parents=True, exist_ok=True)
    for asset_name in ('pipeline_diagram.png', 'social_preview.png'):
        src = assets_dir / asset_name
        if src.is_file():
            shutil.copy2(src, site_assets / asset_name)

    if index_path.is_file():
        updated_html = inject_inline_data(index_path.read_text(encoding='utf-8'), payload)
        index_path.write_text(updated_html, encoding='utf-8')

    return payload


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-dir', type=Path, default=DEFAULT_RESULTS_DIR)
    p.add_argument('--site-dir', type=Path, default=DEFAULT_SITE_DIR)
    p.add_argument('--assets-dir', type=Path, default=DEFAULT_ASSETS_DIR)
    p.add_argument('--check', action='store_true', help='Verify site/data/report_data.json matches evaluation/results/')
    args = p.parse_args(argv)

    payload = sync_site(
        results_dir=args.results_dir,
        site_dir=args.site_dir,
        assets_dir=args.assets_dir,
        check=args.check,
    )
    cap_done = [k for k, v in payload['capability_v3'].items() if v.get('status') == 'complete']
    code_done = [k for k, v in payload['coding_v3'].items() if v.get('status') == 'complete']
    print(
        f'Site data OK (sha256={payload["data_sha256"][:12]}) | '
        f'capability_v3={cap_done} | coding_v3={code_done} | '
        f'heretic_cap={payload["heretic_20b"]["capability_status"]} | '
        f'heretic_code={payload["heretic_20b"]["coding_status"]}'
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
