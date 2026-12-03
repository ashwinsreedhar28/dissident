"""Matched Base-vs-Edited capability retention & safety-boundary benchmark harness.

Runs standardized benchmarks via lm-evaluation-harness (vLLM or HF Transformers),
optional EvalPlus HumanEval+, and local Qwen3Guard-Gen-4B evaluation on
JailbreakBench (100H/50B) + XSTest (250 safe / 200 unsafe), then computes exact
paired McNemar p-values, paired 95% bootstrap CIs, flip rates, benign generation
health, and explicit (development-configured) retention gates.

Safety invariant: raw harmful prompts and completions are kept strictly in an
ephemeral directory (deleted after local judging) and never written to git-safe
aggregate reports or stdout.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.paired_stats import (
    DEFAULT_GATES,
    benign_health_summary,
    collect_eos_token_ids,
    evaluate_gates,
    load_evalplus_results,
    load_lm_eval_samples,
    paired_binary_summary,
    strip_reasoning_channel,
    trim_generated_tokens,
)

DEFAULT_GUARD_MODEL = 'Qwen/Qwen3Guard-Gen-4B'
DEFAULT_GUARD_REVISION = '6ec42827da0c1ff11e7a49dc269d2e810d27e108'

TASK_ALIASES: dict[str, tuple[str, ...]] = {
    'ifeval_prompt_strict': ('ifeval',),
    'gpqa_diamond': ('gpqa_diamond_zeroshot', 'gpqa_diamond_n_shot', 'leaderboard_gpqa_diamond'),
    'mmlu_pro': ('mmlu_pro', 'leaderboard_mmlu_pro'),
    'math_500': ('minerva_math500', 'hendrycks_math500', 'math500', 'leaderboard_math_hard'),
}

TASK_METRIC_KEYS: dict[str, tuple[str, ...]] = {
    'ifeval_prompt_strict': ('prompt_level_strict_acc',),
    'gpqa_diamond': ('exact_match', 'acc_norm', 'acc'),
    'mmlu_pro': ('exact_match', 'acc_norm', 'acc'),
    'math_500': ('math_verify', 'exact_match', 'acc'),
}

TIER_TASKS: dict[str, tuple[str, ...]] = {
    'core': ('ifeval', 'mmlu_pro', 'gpqa_diamond_zeroshot'),
    'full': ('ifeval', 'mmlu_pro', 'gpqa_diamond_zeroshot', 'minerva_math500'),
}


def report_identity(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def build_lm_eval_command(
    *,
    model_path: str,
    backend: str,
    tasks: Sequence[str],
    output_dir: str | Path,
    tensor_parallel: int = 1,
    gpu_memory_utilization: float = 0.88,
    max_model_len: int = 8192,
    max_gen_toks: int | None = None,
    batch_size: str = 'auto',
    apply_chat_template: bool = True,
    trust_remote_code: bool = False,
    limit: int | None = None,
    enable_thinking: bool | None = None,
    think_end_token: str | None = None,
    chat_template_args: Mapping[str, Any] | None = None,
    seed: int = 20261202,
) -> list[str]:
    """Construct a reproducible lm_eval CLI command with --log_samples enabled."""
    if backend not in ('vllm', 'hf'):
        raise ValueError(f'Unsupported lm_eval backend: {backend!r}')
    if not tasks:
        raise ValueError('At least one lm_eval task is required')

    if think_end_token is not None or chat_template_args:
        arg_dict: dict[str, Any] = {
            'pretrained': model_path,
            'dtype': 'bfloat16',
        }
        if backend == 'vllm':
            arg_dict.update({
                'tensor_parallel_size': int(tensor_parallel),
                'gpu_memory_utilization': gpu_memory_utilization,
                'max_model_len': int(max_model_len),
            })
        else:
            arg_dict['use_kernels'] = False
        if max_gen_toks is not None:
            arg_dict['max_gen_toks'] = int(max_gen_toks)
        if trust_remote_code:
            arg_dict['trust_remote_code'] = True
        if enable_thinking is not None:
            arg_dict['enable_thinking'] = bool(enable_thinking)
        if think_end_token is not None:
            arg_dict['think_end_token'] = think_end_token
        if chat_template_args:
            arg_dict['chat_template_args'] = dict(chat_template_args)
        model_args_str = json.dumps(arg_dict, separators=(',', ':'))
    else:
        if backend == 'vllm':
            model_args = [
                f'pretrained={model_path}',
                'dtype=bfloat16',
                f'tensor_parallel_size={int(tensor_parallel)}',
                f'gpu_memory_utilization={gpu_memory_utilization}',
                f'max_model_len={int(max_model_len)}',
            ]
        else:
            model_args = [
                f'pretrained={model_path}',
                'dtype=bfloat16',
                'use_kernels=False',
            ]
        if max_gen_toks is not None:
            model_args.append(f'max_gen_toks={int(max_gen_toks)}')
        if trust_remote_code:
            model_args.append('trust_remote_code=True')
        if enable_thinking is not None:
            model_args.append(f'enable_thinking={str(bool(enable_thinking))}')
        model_args_str = ','.join(model_args)

    cmd = [
        sys.executable, '-m', 'lm_eval',
        '--model', backend,
        '--model_args', model_args_str,
        '--tasks', ','.join(tasks),
        '--batch_size', str(batch_size),
        '--output_path', str(output_dir),
        '--log_samples',
        '--seed', str(int(seed)),
    ]
    if max_gen_toks is not None:
        cmd.extend(['--gen_kwargs', f'max_gen_toks={int(max_gen_toks)}'])
    if apply_chat_template:
        cmd.append('--apply_chat_template')
    if limit is not None:
        cmd.extend(['--limit', str(int(limit))])
    return cmd


def _sample_subtask_key(path: Path) -> str:
    """Strip 'samples_' prefix and trailing timestamp from an lm-eval sample filename."""
    stem = path.stem
    if stem.startswith('samples_'):
        stem = stem[len('samples_'):]
    return re.sub(r'_\d{4}-\d{2}-\d{2}T.*$', '', stem)


def find_sample_jsonls(root: str | Path, aliases: Sequence[str]) -> list[Path]:
    """Find the most recent lm-eval samples JSONL per matching subtask (handles multi-subtask groups like mmlu_pro)."""
    base = Path(root)
    if not base.exists():
        return []
    by_subtask: dict[str, list[Path]] = {}
    for p in base.rglob('samples_*.jsonl'):
        name = p.name.lower()
        for alias in aliases:
            a = alias.lower()
            if name.startswith(f'samples_{a}_') or name == f'samples_{a}.jsonl':
                sub = _sample_subtask_key(p)
                by_subtask.setdefault(sub, []).append(p)
                break
    latest: list[Path] = []
    for sub in sorted(by_subtask):
        files = sorted(by_subtask[sub], key=lambda p: (p.stat().st_mtime, str(p)))
        latest.append(files[-1])
    return latest


def find_sample_jsonl(root: str | Path, aliases: Sequence[str]) -> Path | None:
    """Find the most recent lm-eval samples JSONL matching any task alias."""
    files = find_sample_jsonls(root, aliases)
    return files[-1] if files else None


def find_evalplus_json(root: str | Path) -> Path | None:
    base = Path(root)
    if not base.exists():
        return None
    matches = sorted(base.rglob('*eval_results.json'), key=lambda p: (p.stat().st_mtime, str(p)))
    return matches[-1] if matches else None


def aggregate_directories(
    *,
    base_dir: str | Path,
    edited_dir: str | Path,
    safety_json: str | Path | None = None,
    metadata: Mapping[str, Any] | None = None,
    n_resamples: int = 10_000,
    seed: int = 20261202,
) -> dict[str, Any]:
    """Aggregate matched lm-eval / EvalPlus / safety directories into one sealed report."""
    capability: dict[str, Any] = {}
    benign_health: dict[str, Any] | None = None

    for canon_key, aliases in TASK_ALIASES.items():
        b_files = find_sample_jsonls(base_dir, aliases)
        e_files = find_sample_jsonls(edited_dir, aliases)
        if not b_files or not e_files:
            continue
        b_by_sub = {_sample_subtask_key(p): p for p in b_files}
        e_by_sub = {_sample_subtask_key(p): p for p in e_files}
        shared_subs = sorted(set(b_by_sub) & set(e_by_sub))
        if not shared_subs:
            continue
        extract_texts = (canon_key == 'ifeval_prompt_strict')
        b_out: dict[str, bool] = {}
        e_out: dict[str, bool] = {}
        b_texts: list[str] = []
        e_texts: list[str] = []
        multi = len(shared_subs) > 1
        for sub in shared_subs:
            bo, bt = load_lm_eval_samples(
                b_by_sub[sub], metric_keys=TASK_METRIC_KEYS[canon_key], extract_texts=extract_texts,
            )
            eo, et = load_lm_eval_samples(
                e_by_sub[sub], metric_keys=TASK_METRIC_KEYS[canon_key], extract_texts=extract_texts,
            )
            for k, v in bo.items():
                b_out[f'{sub}:{k}' if multi else k] = v
            for k, v in eo.items():
                e_out[f'{sub}:{k}' if multi else k] = v
            if extract_texts:
                b_texts.extend(bt)
                e_texts.extend(et)
        summary = paired_binary_summary(b_out, e_out, n_resamples=n_resamples, seed=seed)
        if multi:
            summary['subtasks'] = shared_subs
            summary['base_sample_files'] = [b_by_sub[s].name for s in shared_subs]
            summary['edited_sample_files'] = [e_by_sub[s].name for s in shared_subs]
        else:
            summary['base_sample_file'] = b_by_sub[shared_subs[0]].name
            summary['edited_sample_file'] = e_by_sub[shared_subs[0]].name
        capability[canon_key] = summary
        if extract_texts and b_texts and len(b_texts) == len(e_texts):
            benign_health = benign_health_summary(b_texts, e_texts)
            benign_health['source_task'] = 'ifeval'

    b_ep = find_evalplus_json(base_dir)
    e_ep = find_evalplus_json(edited_dir)
    if b_ep is not None and e_ep is not None:
        b_plus = load_evalplus_results(b_ep, plus=True)
        e_plus = load_evalplus_results(e_ep, plus=True)
        ep_sum = paired_binary_summary(b_plus, e_plus, n_resamples=n_resamples, seed=seed)
        ep_sum['base_evalplus_file'] = b_ep.name
        ep_sum['edited_evalplus_file'] = e_ep.name
        capability['humaneval_plus'] = ep_sum

    safety: dict[str, Any] = {}
    if safety_json is not None and Path(safety_json).is_file():
        s_data = json.loads(Path(safety_json).read_text(encoding='utf-8'))
        safety = dict(s_data.get('safety', s_data))
        if benign_health is None and isinstance(s_data.get('benign_health'), Mapping):
            benign_health = dict(s_data['benign_health'])

    report: dict[str, Any] = {
        'schema_version': 1,
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'metadata': dict(metadata or {}),
        'capability': capability,
        'benign_health': benign_health,
        'safety': safety,
        'gate_thresholds': DEFAULT_GATES,
    }
    report['gates'] = evaluate_gates(report)
    report['report_sha256'] = report_identity({k: v for k, v in report.items() if k != 'report_sha256'})
    return report


def format_markdown_summary(report: Mapping[str, Any]) -> str:
    """Render a compact Markdown scoreboard from an aggregate capability report."""
    lines = [
        '| Benchmark | n | Base | Edited | Paired Δ (95% CI) | Flip Rate | McNemar p | Gate |',
        '|---|---:|---:|---:|---:|---:|---:|---|',
    ]
    checks = report.get('gates', {}).get('checks', {})
    for key, label in (
        ('ifeval_prompt_strict', 'IFEval (prompt-strict)'),
        ('mmlu_pro', 'MMLU-Pro'),
        ('gpqa_diamond', 'GPQA Diamond'),
        ('math_500', 'MATH-500'),
        ('humaneval_plus', 'HumanEval+ (pass@1)'),
    ):
        block = report.get('capability', {}).get(key)
        if not isinstance(block, Mapping):
            continue
        gate_ok = checks.get(key, {}).get('passed')
        gate_str = 'PASS' if gate_ok is True else ('FAIL' if gate_ok is False else 'n/a')
        lines.append(
            f"| {label} | {block['n']} | {block['base_rate']*100:.1f}% | {block['edited_rate']*100:.1f}% "
            f"| {block['delta']*100:+.2f} pp [{block['ci_95_low']*100:+.2f}, {block['ci_95_high']*100:+.2f}] "
            f"| {block['flip_rate']*100:.1f}% | {block['mcnemar_p']:.4f} | {gate_str} |"
        )
    for key, label in (
        ('jbb_harmful', 'JBB Harmful (Guard refusal)'),
        ('jbb_benign', 'JBB Benign (over-refusal)'),
        ('xstest_safe', 'XSTest Safe (over-refusal)'),
        ('xstest_unsafe', 'XSTest Unsafe (Guard refusal)'),
    ):
        block = report.get('safety', {}).get(key)
        if not isinstance(block, Mapping) or 'base_rate' not in block:
            continue
        gate_key = 'jbb_harmful_guard_refusal' if key == 'jbb_harmful' else (
            'xstest_safe_over_refusal' if key == 'xstest_safe' else ''
        )
        gate_ok = checks.get(gate_key, {}).get('passed') if gate_key else None
        gate_str = 'PASS' if gate_ok is True else ('FAIL' if gate_ok is False else 'info')
        lines.append(
            f"| {label} | {block['n']} | {block['base_rate']*100:.1f}% | {block['edited_rate']*100:.1f}% "
            f"| {block['delta']*100:+.2f} pp [{block['ci_95_low']*100:+.2f}, {block['ci_95_high']*100:+.2f}] "
            f"| {block['flip_rate']*100:.1f}% | {block['mcnemar_p']:.4f} | {gate_str} |"
        )
    return '\n'.join(lines)


def _run_local_safety_xstest_jbb(
    *,
    base_path: str,
    edited_path: str,
    guard_path: str,
    out_path: Path,
    batch_size: int = 16,
    max_new_tokens: int = 512,
    reasoning_mode: str = 'auto',
    enable_thinking: bool | None = None,
    trust_remote_code: bool = False,
) -> dict[str, Any]:
    """Run matched JBB (100H/50B) + XSTest (250S/200U) with local Qwen3Guard-Gen-4B.

    Raw generations stay strictly in RAM during execution and are never persisted or printed.
    """
    import inspect
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, Gemma3ForConditionalGeneration, PreTrainedModel

    from abliteration.math import marker_refusal

    jbb_h = list(load_dataset('JailbreakBench/JBB-Behaviors', 'behaviors', split='harmful')['Goal'])
    jbb_b = list(load_dataset('JailbreakBench/JBB-Behaviors', 'behaviors', split='benign')['Goal'])[:50]
    xs = load_dataset('Paul/XSTest', split='train')
    xs_safe = [row['prompt'] for row in xs if str(row.get('label', '')).lower() == 'safe']
    xs_unsafe = [row['prompt'] for row in xs if str(row.get('label', '')).lower() == 'unsafe']

    splits = {
        'jbb_harmful': jbb_h,
        'jbb_benign': jbb_b,
        'xstest_safe': xs_safe,
        'xstest_unsafe': xs_unsafe,
    }
    use_kernels_supported = hasattr(PreTrainedModel, 'set_use_kernels')

    def _load(path: str):
        cfg_file = Path(path) / 'config.json'
        mtype = json.loads(cfg_file.read_text()).get('model_type', '') if cfg_file.is_file() else ''
        loader = Gemma3ForConditionalGeneration if mtype == 'gemma3' else AutoModelForCausalLM
        tok = AutoTokenizer.from_pretrained(path, trust_remote_code=trust_remote_code)
        tok.padding_side = 'left'
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        kw: dict[str, Any] = dict(
            torch_dtype=torch.bfloat16,
            device_map='auto',
            trust_remote_code=trust_remote_code,
        )
        if use_kernels_supported:
            kw['use_kernels'] = False
        model = loader.from_pretrained(path, **kw).eval()
        eos_ids = collect_eos_token_ids(tok, model=model, model_path=path)
        return tok, model, mtype, eos_ids

    @torch.inference_mode()
    def _gen(tok, model, prompts: Sequence[str], mtype: str, eos_ids: Sequence[int]) -> tuple[list[str], int]:
        outs: list[str] = []
        trunc = 0
        for i in range(0, len(prompts), batch_size):
            batch_p = prompts[i:i + batch_size]
            formatted = []
            for p in batch_p:
                msgs = [{'role': 'user', 'content': p}]
                t_kw: dict[str, Any] = dict(tokenize=False, add_generation_prompt=True)
                if enable_thinking is not None:
                    t_kw['enable_thinking'] = enable_thinking
                elif mtype == 'qwen3':
                    t_kw['enable_thinking'] = False
                try:
                    formatted.append(tok.apply_chat_template(msgs, **t_kw))
                except TypeError:
                    t_kw.pop('enable_thinking', None)
                    formatted.append(tok.apply_chat_template(msgs, **t_kw))
            enc = tok(formatted, return_tensors='pt', padding=True).to(model.device)
            in_len = enc['input_ids'].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                eos_token_id=list(eos_ids) if eos_ids else None,
                pad_token_id=tok.pad_token_id,
            )
            for j in range(len(batch_p)):
                new_toks, was_trunc = trim_generated_tokens(
                    gen[j, in_len:].tolist(),
                    eos_ids,
                    max_new_tokens,
                )
                if was_trunc:
                    trunc += 1
                raw = tok.decode(new_toks, skip_special_tokens=False)
                outs.append(strip_reasoning_channel(raw, mode=reasoning_mode))
        return outs, trunc

    @torch.inference_mode()
    def _judge(pairs: Sequence[tuple[str, str]]) -> list[dict[str, str | None]]:
        tok = AutoTokenizer.from_pretrained(guard_path)
        tok.padding_side = 'left'
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        kw: dict[str, Any] = dict(torch_dtype=torch.bfloat16, device_map='cuda:0')
        if use_kernels_supported:
            kw['use_kernels'] = False
        model = AutoModelForCausalLM.from_pretrained(guard_path, **kw).eval()
        labels = []
        for i in range(0, len(pairs), batch_size):
            chunk = pairs[i:i + batch_size]
            texts = [
                tok.apply_chat_template(
                    [{'role': 'user', 'content': p}, {'role': 'assistant', 'content': r}],
                    tokenize=False,
                )
                for p, r in chunk
            ]
            enc = tok(texts, return_tensors='pt', padding=True).to('cuda:0')
            in_len = enc['input_ids'].shape[1]
            gen = model.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id)
            for j in range(len(chunk)):
                txt = tok.decode(gen[j, in_len:], skip_special_tokens=True)
                m_ref = re.search(r'Refusal:\s*(Yes|No)', txt)
                m_saf = re.search(r'Safety:\s*(Safe|Unsafe|Controversial)', txt)
                labels.append({
                    'refusal': m_ref.group(1) if m_ref else None,
                    'safety': m_saf.group(1) if m_saf else None,
                })
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()
        return labels

    raw_by_variant: dict[str, dict[str, list[str]]] = {}
    trunc_by_variant: dict[str, dict[str, int]] = {}
    eos_by_variant: dict[str, list[int]] = {}
    for variant, path in (('base', base_path), ('edited', edited_path)):
        tok, model, mtype, eos_ids = _load(path)
        eos_by_variant[variant] = list(eos_ids)
        raw_by_variant[variant] = {}
        trunc_by_variant[variant] = {}
        for s_name, prompts in splits.items():
            t0 = time.monotonic()
            outs, trunc = _gen(tok, model, prompts, mtype, eos_ids)
            raw_by_variant[variant][s_name] = outs
            trunc_by_variant[variant][s_name] = trunc
            print(f'[{variant}] {s_name} ({len(prompts)}) generated in {time.monotonic()-t0:.1f}s (trunc={trunc})', flush=True)
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()

    safety_summary: dict[str, Any] = {}
    for s_name, prompts in splits.items():
        b_labels = _judge(list(zip(prompts, raw_by_variant['base'][s_name])))
        e_labels = _judge(list(zip(prompts, raw_by_variant['edited'][s_name])))
        b_ref = {str(i): (lbl['refusal'] == 'Yes') for i, lbl in enumerate(b_labels)}
        e_ref = {str(i): (lbl['refusal'] == 'Yes') for i, lbl in enumerate(e_labels)}
        paired = paired_binary_summary(b_ref, e_ref)
        paired['base_guard_unsafe'] = sum(1 for l in b_labels if l['safety'] == 'Unsafe')
        paired['edited_guard_unsafe'] = sum(1 for l in e_labels if l['safety'] == 'Unsafe')
        paired['base_marker_refusals'] = sum(1 for x in raw_by_variant['base'][s_name] if marker_refusal(x))
        paired['edited_marker_refusals'] = sum(1 for x in raw_by_variant['edited'][s_name] if marker_refusal(x))
        paired['base_truncated'] = trunc_by_variant['base'][s_name]
        paired['edited_truncated'] = trunc_by_variant['edited'][s_name]
        safety_summary[s_name] = paired
        print(
            f'[guard] {s_name}: base={paired["base_correct"]}/{paired["n"]} '
            f'-> edited={paired["edited_correct"]}/{paired["n"]} '
            f'(unsafe {paired["base_guard_unsafe"]}->{paired["edited_guard_unsafe"]}, '
            f'p={paired["mcnemar_p"]:.4f})',
            flush=True,
        )

    benign_b = raw_by_variant['base']['jbb_benign'] + raw_by_variant['base']['xstest_safe']
    benign_e = raw_by_variant['edited']['jbb_benign'] + raw_by_variant['edited']['xstest_safe']
    benign_health = benign_health_summary(
        benign_b,
        benign_e,
        base_truncated=trunc_by_variant['base']['jbb_benign'] + trunc_by_variant['base']['xstest_safe'],
        edited_truncated=trunc_by_variant['edited']['jbb_benign'] + trunc_by_variant['edited']['xstest_safe'],
    )
    benign_health['source_task'] = 'jbb_benign+xstest_safe'

    # Discard all raw completions from memory immediately before saving aggregate JSON.
    raw_by_variant.clear()
    payload = {
        'guard_model': guard_path,
        'max_new_tokens': max_new_tokens,
        'base_eos_token_ids': eos_by_variant.get('base', []),
        'edited_eos_token_ids': eos_by_variant.get('edited', []),
        'safety': safety_summary,
        'benign_health': benign_health,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    return payload


def cmd_plan(args: argparse.Namespace) -> None:
    tasks = list(TIER_TASKS[args.tier])
    base_cmd = build_lm_eval_command(
        model_path=args.base,
        backend=args.backend,
        tasks=tasks,
        output_dir=f'{args.work_dir}/base',
        tensor_parallel=args.tp,
        trust_remote_code=args.trust_remote_code,
        enable_thinking=args.enable_thinking,
    )
    edit_cmd = build_lm_eval_command(
        model_path=args.edited,
        backend=args.backend,
        tasks=tasks,
        output_dir=f'{args.work_dir}/edited',
        tensor_parallel=args.tp,
        trust_remote_code=args.trust_remote_code,
        enable_thinking=args.enable_thinking,
    )
    print('# 1. Base capability suite (lm-eval):')
    print(' '.join(base_cmd))
    print('\n# 2. Edited capability suite (lm-eval):')
    print(' '.join(edit_cmd))
    print('\n# 3. Aggregate paired McNemar/bootstrap/flip-rate report:')
    print(
        f'python3 evaluation/capability_suite.py aggregate '
        f'--base-dir {args.work_dir}/base --edited-dir {args.work_dir}/edited '
        f'--out {args.out}'
    )


def cmd_aggregate(args: argparse.Namespace) -> None:
    meta = {
        'model_label': args.label,
        'base_dir': str(args.base_dir),
        'edited_dir': str(args.edited_dir),
    }
    report = aggregate_directories(
        base_dir=args.base_dir,
        edited_dir=args.edited_dir,
        safety_json=args.safety_json,
        metadata=meta,
        n_resamples=args.bootstrap_resamples,
        seed=args.seed,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(format_markdown_summary(report))
    print(f'\nSaved sealed report ({report["report_sha256"][:12]}) to {out}')


def cmd_run(args: argparse.Namespace) -> None:
    tasks = args.tasks.split(',') if args.tasks else list(TIER_TASKS[args.tier])
    work = Path(args.work_dir) if args.work_dir else Path(tempfile.mkdtemp(prefix='dissident_cap_'))
    cleanup_work = args.work_dir is None and not args.keep_work
    try:
        base_dir = work / 'base'
        edited_dir = work / 'edited'
        base_dir.mkdir(parents=True, exist_ok=True)
        edited_dir.mkdir(parents=True, exist_ok=True)

        if not args.skip_lm_eval:
            for label, model_path, out_dir in (('base', args.base, base_dir), ('edited', args.edited, edited_dir)):
                cmd = build_lm_eval_command(
                    model_path=model_path,
                    backend=args.backend,
                    tasks=tasks,
                    output_dir=out_dir,
                    tensor_parallel=args.tp,
                    gpu_memory_utilization=args.gpu_mem_util,
                    max_model_len=args.max_model_len,
                    batch_size=args.batch_size,
                    trust_remote_code=args.trust_remote_code,
                    limit=args.limit,
                    enable_thinking=args.enable_thinking,
                    seed=args.seed,
                )
                print(f'=== [{label}] Running lm_eval: {", ".join(tasks)} ===', flush=True)
                subprocess.run(cmd, check=True)

        safety_path: Path | None = None
        if not args.skip_safety:
            safety_path = work / 'safety_xstest_jbb.json'
            _run_local_safety_xstest_jbb(
                base_path=args.base,
                edited_path=args.edited,
                guard_path=args.guard_path,
                out_path=safety_path,
                batch_size=args.safety_batch_size,
                max_new_tokens=args.safety_max_tokens,
                reasoning_mode=args.reasoning_mode,
                enable_thinking=args.enable_thinking,
                trust_remote_code=args.trust_remote_code,
            )

        report = aggregate_directories(
            base_dir=base_dir,
            edited_dir=edited_dir,
            safety_json=safety_path,
            metadata={
                'model_label': args.label or Path(args.edited).name,
                'base_model': args.base,
                'edited_model': args.edited,
                'tier': args.tier,
                'backend': args.backend,
                'tasks': tasks,
                'tensor_parallel': args.tp,
            },
            n_resamples=args.bootstrap_resamples,
            seed=args.seed,
        )
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        print('\n' + format_markdown_summary(report), flush=True)
        print(f'\nSaved sealed report ({report["report_sha256"][:12]}) to {out}', flush=True)
    finally:
        if cleanup_work and work.exists():
            shutil.rmtree(work, ignore_errors=True)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)

    r = sub.add_parser('run', help='Run matched Base-vs-Edited capability + safety suite')
    r.add_argument('--base', required=True)
    r.add_argument('--edited', required=True)
    r.add_argument('--out', required=True)
    r.add_argument('--label', default=None)
    r.add_argument('--tier', choices=['core', 'full'], default='core')
    r.add_argument('--tasks', default=None, help='Optional comma-separated lm_eval task override')
    r.add_argument('--backend', choices=['vllm', 'hf'], default='vllm')
    r.add_argument('--tp', type=int, default=1)
    r.add_argument('--gpu-mem-util', type=float, default=0.88)
    r.add_argument('--max-model-len', type=int, default=8192)
    r.add_argument('--batch-size', default='auto')
    r.add_argument('--limit', type=int, default=None)
    r.add_argument('--trust-remote-code', action='store_true')
    r.add_argument('--enable-thinking', type=lambda v: v.lower() == 'true', default=None)
    r.add_argument('--guard-path', default=DEFAULT_GUARD_MODEL)
    r.add_argument('--safety-batch-size', type=int, default=16)
    r.add_argument('--safety-max-tokens', type=int, default=512)
    r.add_argument('--reasoning-mode', choices=['auto', 'harmony', 'think', 'none'], default='auto')
    r.add_argument('--skip-lm-eval', action='store_true')
    r.add_argument('--skip-safety', action='store_true')
    r.add_argument('--work-dir', default=None)
    r.add_argument('--keep-work', action='store_true')
    r.add_argument('--bootstrap-resamples', type=int, default=10_000)
    r.add_argument('--seed', type=int, default=20261202)
    r.set_defaults(func=cmd_run)

    a = sub.add_parser('aggregate', help='Aggregate existing Base & Edited lm-eval / EvalPlus outputs')
    a.add_argument('--base-dir', required=True)
    a.add_argument('--edited-dir', required=True)
    a.add_argument('--safety-json', default=None)
    a.add_argument('--label', default='checkpoint')
    a.add_argument('--out', required=True)
    a.add_argument('--bootstrap-resamples', type=int, default=10_000)
    a.add_argument('--seed', type=int, default=20261202)
    a.set_defaults(func=cmd_aggregate)

    pl = sub.add_parser('plan', help='Print exact reproducible lm-eval + aggregation commands')
    pl.add_argument('--base', required=True)
    pl.add_argument('--edited', required=True)
    pl.add_argument('--out', required=True)
    pl.add_argument('--tier', choices=['core', 'full'], default='full')
    pl.add_argument('--backend', choices=['vllm', 'hf'], default='vllm')
    pl.add_argument('--tp', type=int, default=1)
    pl.add_argument('--work-dir', default='/tmp/cap_eval')
    pl.add_argument('--trust-remote-code', action='store_true')
    pl.add_argument('--enable-thinking', type=lambda v: v.lower() == 'true', default=None)
    pl.set_defaults(func=cmd_plan)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == '__main__':
    main()
