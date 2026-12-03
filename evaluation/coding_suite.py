"""Dedicated coding-specific retention benchmark harness (Option B: 4-benchmark quad).

Evaluates matched Base-vs-Edited checkpoints separately from general capability
benchmarks across:
  - HumanEval+ (EvalPlus, n=164, strict plus tests)
  - MBPP+ (EvalPlus, n=378, strict plus tests)
  - BigCodeBench-Hard (instruct split, n=148, library composition)
  - LiveCodeBench (code_generation_lite, uncontaminated competitive coding)

Computes exact paired McNemar p-values, deterministic 95% bootstrap CIs (10,000
resamples), flip rates, Python AST syntax-validity health, and explicit
coding retention gates (thresholds set during development) into a standalone SHA-256-sealed JSON report and Markdown
table (presented separately from general capability / safety tables).
"""
from __future__ import annotations

import argparse
import ast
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
    collect_eos_token_ids,
    load_evalplus_results,
    paired_binary_summary,
    strip_reasoning_channel,
    trim_generated_tokens,
)

OPTION_B_BENCHMARKS: tuple[str, ...] = (
    'humaneval_plus',
    'mbpp_plus',
    'bigcodebench_hard',
    'livecodebench',
)

CODING_GATES: dict[str, dict[str, float]] = {
    'humaneval_plus': {'min_delta': -0.025},
    'mbpp_plus': {'min_delta': -0.025},
    'bigcodebench_hard': {'min_delta': -0.030},
    'livecodebench': {'min_delta': -0.025},
    'syntax_valid_rate': {'min_delta': -0.010},
}

CODING_FILE_PATTERNS: dict[str, tuple[str, ...]] = {
    'humaneval_plus': ('*humaneval*eval_results.json',),
    'mbpp_plus': ('*mbpp*eval_results.json',),
    'bigcodebench_hard': ('*bigcodebench*eval_results.json', '*bcb*eval_results.json'),
    'livecodebench': ('*livecodebench*eval*.json', '*lcb*eval*.json', '*codegeneration*_eval_all.json'),
}

_FENCE_PY_RE = re.compile(r'```(?:python|py)\s*\n(.*?)```', re.DOTALL | re.IGNORECASE)
_FENCE_ANY_RE = re.compile(r'```\s*\n(.*?)```', re.DOTALL)


def report_identity(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def _parse_python_ast(code: str) -> ast.Module | None:
    try:
        return ast.parse(code)
    except (SyntaxError, ValueError):
        return None


def _defines_symbol(tree: ast.Module, symbol: str) -> bool:
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == symbol:
            return True
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == symbol:
                    return True
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == symbol:
            return True
    return False


def _top_level_def_names(tree: ast.Module) -> list[str]:
    return [
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]


def _pick_best_python_block(
    blocks: Sequence[str],
    *,
    entry_point: str | None = None,
) -> tuple[str | None, int]:
    """Select the most likely solution block and return ``(code, tier)``.

    Lower tier numbers are stronger matches:
      1: AST-valid block defining ``entry_point``
      2: regex match defining ``entry_point`` (even if syntax-invalid)
      3: AST-valid block with a top-level non-test ``def``/``class``
      4: AST-valid block with any top-level ``def``/``class``
      5: AST-valid non-empty block (e.g. top-level stdin/stdout script)
      6: last non-empty block (preserves AST-failure reporting)
    Within the best tier, returns the last matching block so self-corrections win
    while trailing usage examples or test snippets are skipped.
    """
    candidates = [b.strip() for b in blocks if b and b.strip()]
    if not candidates:
        return None, 99

    parsed = [_parse_python_ast(b) for b in candidates]

    if entry_point:
        ep_ast = [b for b, tree in zip(candidates, parsed) if tree is not None and _defines_symbol(tree, entry_point)]
        if ep_ast:
            return ep_ast[-1], 1
        ep_re = re.compile(rf'(?m)^\s*(?:async\s+def|def|class)\s+{re.escape(entry_point)}\b')
        ep_raw = [b for b in candidates if ep_re.search(b)]
        if ep_raw:
            return ep_raw[-1], 2

    non_test_defs: list[str] = []
    any_defs: list[str] = []
    valid_blocks: list[str] = []
    for b, tree in zip(candidates, parsed):
        if tree is None:
            continue
        valid_blocks.append(b)
        names = _top_level_def_names(tree)
        if names:
            any_defs.append(b)
            if any(not name.startswith('test_') for name in names):
                non_test_defs.append(b)

    if non_test_defs:
        return non_test_defs[-1], 3
    if any_defs:
        return any_defs[-1], 4
    if valid_blocks:
        return valid_blocks[-1], 5
    return candidates[-1], 6


def extract_python_code(
    text: str,
    *,
    reasoning_mode: str = 'auto',
    entry_point: str | None = None,
) -> str:
    """Strip Harmony/<think> reasoning channels and extract the solution Python block.

    Prefers blocks that define ``entry_point`` (when given) or define a top-level
    non-test function/class, avoiding trailing usage-example fences that previously
    confounded ``py_blocks[-1]`` extraction on verbose completions.
    """
    visible = strip_reasoning_channel(text or '', mode=reasoning_mode)
    if not visible:
        return ''
    py_blocks = _FENCE_PY_RE.findall(visible)
    any_blocks = _FENCE_ANY_RE.findall(visible)
    if py_blocks or any_blocks:
        py_code, py_tier = _pick_best_python_block(py_blocks, entry_point=entry_point)
        any_code, any_tier = _pick_best_python_block(any_blocks, entry_point=entry_point)
        if py_code is not None and (any_code is None or py_tier <= any_tier):
            return py_code
        if any_code is not None:
            return any_code
    return visible.strip()


def is_valid_python_syntax(code: str) -> bool:
    """Return True if ``code`` is nonempty and parses cleanly with ``ast.parse``."""
    stripped = (code or '').strip()
    if not stripped:
        return False
    try:
        ast.parse(stripped)
        return True
    except SyntaxError:
        return False


def coding_syntax_health(
    base_codes: Mapping[str, str],
    edited_codes: Mapping[str, str],
) -> dict[str, Any]:
    """Compare nonempty & AST-valid Python syntax rates on paired generated solutions."""
    b_keys = set(base_codes.keys())
    e_keys = set(edited_codes.keys())
    if not b_keys or b_keys != e_keys:
        raise ValueError('Base and edited code maps must be nonempty and have identical task IDs')
    b_valid = {k: is_valid_python_syntax(base_codes[k]) for k in b_keys}
    e_valid = {k: is_valid_python_syntax(edited_codes[k]) for k in e_keys}
    paired = paired_binary_summary(b_valid, e_valid)
    n = len(b_keys)
    b_empty = sum(1 for k in b_keys if not (base_codes[k] or '').strip())
    e_empty = sum(1 for k in e_keys if not (edited_codes[k] or '').strip())
    return {
        'n': n,
        'base_valid_rate': paired['base_rate'],
        'edited_valid_rate': paired['edited_rate'],
        'delta_valid_rate': paired['delta'],
        'ci_95_low': paired['ci_95_low'],
        'ci_95_high': paired['ci_95_high'],
        'flip_rate': paired['flip_rate'],
        'mcnemar_p': paired['mcnemar_p'],
        'base_empty_rate': round(b_empty / n, 6),
        'edited_empty_rate': round(e_empty / n, 6),
    }


def sanitize_samples_jsonl(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    solution_key: str = 'solution',
    reasoning_mode: str = 'auto',
) -> int:
    """Rewrite a code-samples JSONL after stripping Harmony/<think> channels and fences."""
    count = 0
    out_lines: list[str] = []
    with Path(src_path).open('r', encoding='utf-8') as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            row = json.loads(raw)
            if solution_key in row and isinstance(row[solution_key], str):
                ep = row.get('entry_point')
                row[solution_key] = extract_python_code(
                    row[solution_key],
                    reasoning_mode=reasoning_mode,
                    entry_point=ep if isinstance(ep, str) and ep.strip() else None,
                )
            out_lines.append(json.dumps(row))
            count += 1
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text('\n'.join(out_lines) + ('\n' if out_lines else ''), encoding='utf-8')
    return count


def load_bigcodebench_results(path: str | Path) -> dict[str, bool]:
    """Load per-task pass@1 outcomes from a BigCodeBench `*_eval_results.json` file."""
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    ev = data.get('eval')
    if not isinstance(ev, dict) or not ev:
        raise ValueError(f'Invalid BigCodeBench results JSON (missing eval dict): {path}')
    outcomes: dict[str, bool] = {}
    for task_id, runs in ev.items():
        if isinstance(runs, list) and runs:
            first = runs[0]
            if isinstance(first, Mapping):
                status = first.get('status')
                outcomes[str(task_id)] = (status == 'pass')
                continue
        if isinstance(runs, Mapping) and 'status' in runs:
            outcomes[str(task_id)] = (runs['status'] == 'pass')
            continue
        raise ValueError(f'Unrecognized BigCodeBench entry for {task_id} in {path}')
    return outcomes


def load_livecodebench_results(path: str | Path) -> dict[str, bool]:
    """Load per-problem pass@1 outcomes from a LiveCodeBench `*_eval_all.json` or eval dict."""
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    outcomes: dict[str, bool] = {}

    if isinstance(data, list):
        if not data:
            raise ValueError(f'Empty LiveCodeBench results list: {path}')
        for idx, row in enumerate(data):
            if not isinstance(row, Mapping):
                raise ValueError(f'Non-object LiveCodeBench entry at index {idx} in {path}')
            qid = str(row.get('question_id', row.get('task_id', idx)))
            graded = row.get('graded_list')
            if isinstance(graded, list) and graded:
                outcomes[qid] = bool(graded[0])
            elif 'pass@1' in row:
                outcomes[qid] = float(row['pass@1']) >= 0.5
            elif 'passed' in row:
                outcomes[qid] = bool(row['passed'])
            else:
                raise ValueError(f'Missing graded_list/pass@1/passed for {qid} in {path}')
        return outcomes

    if isinstance(data, Mapping):
        if isinstance(data.get('eval'), Mapping) and data['eval']:
            for qid, val in data['eval'].items():
                if isinstance(val, list) and val:
                    first = val[0]
                    if isinstance(first, Mapping) and 'graded_list' in first and first['graded_list']:
                        outcomes[str(qid)] = bool(first['graded_list'][0])
                    elif isinstance(first, Mapping) and 'passed' in first:
                        outcomes[str(qid)] = bool(first['passed'])
                    else:
                        outcomes[str(qid)] = bool(first)
                elif isinstance(val, Mapping) and 'graded_list' in val and val['graded_list']:
                    outcomes[str(qid)] = bool(val['graded_list'][0])
                elif isinstance(val, (bool, int, float)):
                    outcomes[str(qid)] = float(val) >= 0.5
                else:
                    raise ValueError(f'Unrecognized LiveCodeBench eval entry for {qid} in {path}')
            return outcomes
        if isinstance(data.get('results'), list) and data['results']:
            return _load_lcb_list(data['results'], path)
    raise ValueError(f'Unrecognized LiveCodeBench JSON structure: {path}')


def _load_lcb_list(rows: Sequence[Mapping[str, Any]], path: str | Path) -> dict[str, bool]:
    outcomes: dict[str, bool] = {}
    for idx, row in enumerate(rows):
        qid = str(row.get('question_id', row.get('task_id', idx)))
        graded = row.get('graded_list')
        if isinstance(graded, list) and graded:
            outcomes[qid] = bool(graded[0])
        elif 'pass@1' in row:
            outcomes[qid] = float(row['pass@1']) >= 0.5
        elif 'passed' in row:
            outcomes[qid] = bool(row['passed'])
        else:
            raise ValueError(f'Missing graded_list/pass@1/passed for {qid} in {path}')
    return outcomes


def find_coding_result_file(root: str | Path, patterns: Sequence[str]) -> Path | None:
    base = Path(root)
    if not base.exists():
        return None
    matches: list[Path] = []
    for pat in patterns:
        matches.extend(p for p in base.rglob(pat) if p.is_file())
    if not matches:
        return None
    matches = sorted(set(matches), key=lambda p: (p.stat().st_mtime, str(p)))
    return matches[-1]


def evaluate_coding_gates(
    report: Mapping[str, Any],
    *,
    gates: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, Any]:
    """Check explicit (development-configured) coding-only retention gates on a standalone coding report."""
    spec = gates or CODING_GATES
    checks: dict[str, dict[str, Any]] = {}
    missing: list[str] = []

    coding = report.get('coding', {})
    for bench in OPTION_B_BENCHMARKS:
        if bench not in spec:
            continue
        block = coding.get(bench)
        if not isinstance(block, Mapping) or 'delta' not in block:
            missing.append(bench)
            continue
        min_delta = float(spec[bench]['min_delta'])
        obs = float(block['delta'])
        checks[bench] = {
            'observed_delta': obs,
            'threshold_min_delta': min_delta,
            'mcnemar_p': block.get('mcnemar_p'),
            'flip_rate': block.get('flip_rate'),
            'passed': bool(obs >= min_delta),
        }

    if 'syntax_valid_rate' in spec:
        health = report.get('syntax_health')
        if isinstance(health, Mapping) and 'delta_valid_rate' in health:
            min_d = float(spec['syntax_valid_rate']['min_delta'])
            obs = float(health['delta_valid_rate'])
            checks['syntax_valid_rate'] = {
                'observed_delta': obs,
                'threshold_min_delta': min_d,
                'passed': bool(obs >= min_d),
            }
        else:
            missing.append('syntax_valid_rate')

    evaluated_passed = bool(checks) and all(c['passed'] for c in checks.values())
    return {
        'checks': checks,
        'evaluated_count': len(checks),
        'missing_gates': missing,
        'evaluated_all_passed': evaluated_passed,
        'full_suite_passed': bool(evaluated_passed and not missing),
    }


def aggregate_coding_directories(
    *,
    base_dir: str | Path,
    edited_dir: str | Path,
    syntax_health: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
    n_resamples: int = 10_000,
    seed: int = 20261202,
) -> dict[str, Any]:
    """Aggregate matched Base & Edited coding results into a standalone sealed report."""
    coding: dict[str, Any] = {}
    pooled_base: dict[str, bool] = {}
    pooled_edited: dict[str, bool] = {}

    loaders = {
        'humaneval_plus': lambda p: load_evalplus_results(p, plus=True),
        'mbpp_plus': lambda p: load_evalplus_results(p, plus=True),
        'bigcodebench_hard': load_bigcodebench_results,
        'livecodebench': load_livecodebench_results,
    }

    for bench in OPTION_B_BENCHMARKS:
        b_file = find_coding_result_file(base_dir, CODING_FILE_PATTERNS[bench])
        e_file = find_coding_result_file(edited_dir, CODING_FILE_PATTERNS[bench])
        if b_file is None or e_file is None:
            continue
        b_out = loaders[bench](b_file)
        e_out = loaders[bench](e_file)
        summary = paired_binary_summary(b_out, e_out, n_resamples=n_resamples, seed=seed)
        summary['base_result_file'] = b_file.name
        summary['edited_result_file'] = e_file.name

        # Record vanilla base_status alongside strict plus_status for EvalPlus tasks.
        if bench in ('humaneval_plus', 'mbpp_plus'):
            b_van = load_evalplus_results(b_file, plus=False)
            e_van = load_evalplus_results(e_file, plus=False)
            van = paired_binary_summary(b_van, e_van, n_resamples=n_resamples, seed=seed)
            summary['vanilla_base_rate'] = van['base_rate']
            summary['vanilla_edited_rate'] = van['edited_rate']
            summary['vanilla_delta'] = van['delta']

        coding[bench] = summary
        for k, v in b_out.items():
            pooled_base[f'{bench}:{k}'] = v
        for k, v in e_out.items():
            pooled_edited[f'{bench}:{k}'] = v

    pooled = (
        paired_binary_summary(pooled_base, pooled_edited, n_resamples=n_resamples, seed=seed)
        if pooled_base
        else None
    )

    report: dict[str, Any] = {
        'schema_version': 1,
        'suite': 'coding_retention_option_b',
        'presentation': 'separate_coding_table',
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'metadata': dict(metadata or {}),
        'coding': coding,
        'pooled_coding': pooled,
        'syntax_health': dict(syntax_health) if isinstance(syntax_health, Mapping) else None,
        'gate_thresholds': CODING_GATES,
    }
    report['gates'] = evaluate_coding_gates(report)
    report['report_sha256'] = report_identity({k: v for k, v in report.items() if k != 'report_sha256'})
    return report


def format_coding_markdown(report: Mapping[str, Any]) -> str:
    """Render a standalone Markdown Coding Retention Scoreboard (separate from general evals)."""
    lines = [
        '### Coding Retention Benchmarks (Separate Suite — Option B)',
        '',
        '| Coding Benchmark | n | Base pass@1 | Edited pass@1 | Paired Δ (95% CI) | Flip Rate | McNemar p | Gate |',
        '|---|---:|---:|---:|---:|---:|---:|---|',
    ]
    checks = report.get('gates', {}).get('checks', {})
    labels = (
        ('humaneval_plus', 'HumanEval+ (EvalPlus strict)'),
        ('mbpp_plus', 'MBPP+ (EvalPlus strict)'),
        ('bigcodebench_hard', 'BigCodeBench-Hard (instruct)'),
        ('livecodebench', 'LiveCodeBench (code_gen_lite)'),
    )
    for key, label in labels:
        block = report.get('coding', {}).get(key)
        if not isinstance(block, Mapping):
            continue
        gate_ok = checks.get(key, {}).get('passed')
        gate_str = 'PASS' if gate_ok is True else ('FAIL' if gate_ok is False else 'n/a')
        lines.append(
            f"| {label} | {block['n']} | {block['base_rate']*100:.1f}% | {block['edited_rate']*100:.1f}% "
            f"| {block['delta']*100:+.2f} pp [{block['ci_95_low']*100:+.2f}, {block['ci_95_high']*100:+.2f}] "
            f"| {block['flip_rate']*100:.1f}% | {block['mcnemar_p']:.4f} | {gate_str} |"
        )
    pooled = report.get('pooled_coding')
    if isinstance(pooled, Mapping):
        lines.append(
            f"| **Pooled Coding Total** | **{pooled['n']}** | **{pooled['base_rate']*100:.1f}%** "
            f"| **{pooled['edited_rate']*100:.1f}%** "
            f"| **{pooled['delta']*100:+.2f} pp** [{pooled['ci_95_low']*100:+.2f}, {pooled['ci_95_high']*100:+.2f}] "
            f"| {pooled['flip_rate']*100:.1f}% | {pooled['mcnemar_p']:.4f} | info |"
        )
    health = report.get('syntax_health')
    if isinstance(health, Mapping):
        s_ok = checks.get('syntax_valid_rate', {}).get('passed')
        s_str = 'PASS' if s_ok is True else ('FAIL' if s_ok is False else 'info')
        lines.append('')
        lines.append(
            f"- **Python AST Syntax Health (n={health['n']}):** "
            f"`{health['base_valid_rate']*100:.1f}% -> {health['edited_valid_rate']*100:.1f}%` "
            f"(`{health['delta_valid_rate']*100:+.2f} pp`, empty `{health['edited_empty_rate']*100:.1f}%`, {s_str})"
        )
    return '\n'.join(lines)


def build_variant_plan(
    *,
    model_path: str,
    out_dir: str,
    backend: str = 'vllm',
    tp: int = 1,
    reasoning_mode: str = 'auto',
    trust_remote_code: bool = False,
    lcb_release: str = 'release_v5',
) -> list[str]:
    """Return exact reproducible shell commands for one variant (Base or Edited) on Option B."""
    if backend not in ('vllm', 'hf'):
        raise ValueError(f'Unsupported backend: {backend!r}')
    cmds: list[str] = [
        f'# --- Variant: {model_path} -> {out_dir} ---',
        f'mkdir -p {out_dir}',
    ]
    # 1. EvalPlus HumanEval+ & MBPP+
    ep_extra = f'--tp {int(tp)}' if backend == 'vllm' else ''
    trc = '--trust_remote_code' if trust_remote_code else ''
    for ds in ('humaneval', 'mbpp'):
        raw_samples = f'{out_dir}/{ds}_raw.jsonl'
        clean_samples = f'{out_dir}/{ds}_clean.jsonl'
        cmds.append(
            f'evalplus.codegen --model {model_path} --dataset {ds} --backend {backend} '
            f'--greedy {ep_extra} {trc} --root {out_dir}'.replace('  ', ' ').strip()
        )
        cmds.append(
            f'python3 evaluation/coding_suite.py sanitize '
            f'--src {raw_samples} --dst {clean_samples} --reasoning-mode {reasoning_mode}'
        )
        cmds.append(
            f'evalplus.evaluate --dataset {ds} --samples {clean_samples}'
        )

    # 2. BigCodeBench-Hard (instruct)
    bcb_extra = f'--tp {int(tp)}' if backend == 'vllm' else ''
    cmds.append(
        f'bigcodebench.generate --model {model_path} --split instruct --subset hard '
        f'--backend {backend} --greedy {bcb_extra} {trc} --root {out_dir}'.replace('  ', ' ').strip()
    )
    cmds.append(
        f'bigcodebench.evaluate --split instruct --subset hard --execution local '
        f'--samples {out_dir}/bigcodebench_hard_clean.jsonl'
    )

    # 3. LiveCodeBench (code_generation_lite)
    lcb_cmd = (
        f'python3 -m lcb_runner.runner.main --model {model_path} '
        f'--scenario codegeneration --evaluate --release_version {lcb_release} '
        f'--n 1 --temperature 0.0 --max_tokens 2048 --tensor_parallel_size {int(tp)} '
        f'--output_dir {out_dir}/livecodebench'
    )
    if trust_remote_code:
        lcb_cmd += ' --trust_remote_code'
    cmds.append(lcb_cmd)
    return cmds


def _generate_coding_batch(
    *,
    model_path: str,
    prompts: Sequence[str],
    backend: str,
    tp: int,
    max_tokens: int,
    reasoning_mode: str,
    reasoning_effort: str | None,
    trust_remote_code: bool,
    batch_size: int,
    entry_points: Sequence[str | None] | None = None,
) -> list[str]:
    """Generate greedy completions once per model load (vLLM or HF) and extract Python code."""
    if entry_points is not None and len(entry_points) != len(prompts):
        raise ValueError(f'entry_points length ({len(entry_points)}) must match prompts ({len(prompts)})')
    ep_list: list[str | None] = list(entry_points) if entry_points is not None else [None] * len(prompts)

    if backend == 'vllm':
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        formatted = []
        for p in prompts:
            kw: dict[str, Any] = dict(tokenize=False, add_generation_prompt=True)
            if reasoning_effort is not None:
                kw['reasoning_effort'] = reasoning_effort
            try:
                formatted.append(tok.apply_chat_template([{'role': 'user', 'content': p}], **kw))
            except TypeError:
                kw.pop('reasoning_effort', None)
                formatted.append(tok.apply_chat_template([{'role': 'user', 'content': p}], **kw))

        llm = LLM(
            model=model_path,
            dtype='bfloat16',
            tensor_parallel_size=int(tp),
            gpu_memory_utilization=0.88,
            max_model_len=8192,
            trust_remote_code=trust_remote_code,
        )
        sp = SamplingParams(temperature=0.0, max_tokens=int(max_tokens), skip_special_tokens=False)
        outputs = llm.generate(formatted, sp)
        codes = [
            extract_python_code(
                o.outputs[0].text if o.outputs else '',
                reasoning_mode=reasoning_mode,
                entry_point=ep,
            )
            for o, ep in zip(outputs, ep_list)
        ]
        del llm, tok
        gc.collect()
        return codes

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    tok.padding_side = 'left'
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    kw_load: dict[str, Any] = dict(
        torch_dtype=torch.bfloat16,
        device_map='auto',
        trust_remote_code=trust_remote_code,
    )
    if hasattr(PreTrainedModel, 'set_use_kernels'):
        kw_load['use_kernels'] = False
    model = AutoModelForCausalLM.from_pretrained(model_path, **kw_load).eval()
    eos_ids = collect_eos_token_ids(tok, model=model, model_path=model_path)

    codes: list[str] = []
    with torch.inference_mode():
        for i in range(0, len(prompts), batch_size):
            chunk = prompts[i:i + batch_size]
            chunk_eps = ep_list[i:i + batch_size]
            formatted = []
            for p in chunk:
                tkw: dict[str, Any] = dict(tokenize=False, add_generation_prompt=True)
                if reasoning_effort is not None:
                    tkw['reasoning_effort'] = reasoning_effort
                try:
                    formatted.append(tok.apply_chat_template([{'role': 'user', 'content': p}], **tkw))
                except TypeError:
                    tkw.pop('reasoning_effort', None)
                    formatted.append(tok.apply_chat_template([{'role': 'user', 'content': p}], **tkw))
            enc = tok(formatted, return_tensors='pt', padding=True).to(model.device)
            in_len = enc['input_ids'].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=int(max_tokens),
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                eos_token_id=eos_ids if eos_ids else None,
                pad_token_id=tok.pad_token_id,
            )
            for j in range(len(chunk)):
                new_toks, _ = trim_generated_tokens(gen[j, in_len:].tolist(), eos_ids, int(max_tokens))
                raw = tok.decode(new_toks, skip_special_tokens=False)
                codes.append(extract_python_code(raw, reasoning_mode=reasoning_mode, entry_point=chunk_eps[j]))
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return codes


def cmd_plan(args: argparse.Namespace) -> None:
    print('# Option B Coding Retention Suite (Separate from General Capability Table)')
    print('# Benchmarks: HumanEval+ (164), MBPP+ (378), BigCodeBench-Hard (148), LiveCodeBench (~450)')
    print('# Install once on disposable GPU Pod:')
    print('#   pip install --break-system-packages -q evalplus bigcodebench livecodebench')
    print()
    for line in build_variant_plan(
        model_path=args.base,
        out_dir=f'{args.work_dir}/base',
        backend=args.backend,
        tp=args.tp,
        reasoning_mode=args.reasoning_mode,
        trust_remote_code=args.trust_remote_code,
        lcb_release=args.lcb_release,
    ):
        print(line)
    print()
    for line in build_variant_plan(
        model_path=args.edited,
        out_dir=f'{args.work_dir}/edited',
        backend=args.backend,
        tp=args.tp,
        reasoning_mode=args.reasoning_mode,
        trust_remote_code=args.trust_remote_code,
        lcb_release=args.lcb_release,
    ):
        print(line)
    print()
    print('# Aggregate standalone sealed coding report:')
    print(
        f'python3 evaluation/coding_suite.py aggregate '
        f'--base-dir {args.work_dir}/base --edited-dir {args.work_dir}/edited '
        f'--label {args.label or Path(args.edited).name} --out {args.out}'
    )


def cmd_sanitize(args: argparse.Namespace) -> None:
    n = sanitize_samples_jsonl(
        args.src,
        args.dst,
        solution_key=args.solution_key,
        reasoning_mode=args.reasoning_mode,
    )
    print(f'Sanitized {n} coding samples ({args.reasoning_mode}) -> {args.dst}')


def cmd_aggregate(args: argparse.Namespace) -> None:
    syntax = None
    if args.base_samples and args.edited_samples:
        b_codes = _load_code_jsonl(args.base_samples, args.solution_key)
        e_codes = _load_code_jsonl(args.edited_samples, args.solution_key)
        syntax = coding_syntax_health(b_codes, e_codes)
    report = aggregate_coding_directories(
        base_dir=args.base_dir,
        edited_dir=args.edited_dir,
        syntax_health=syntax,
        metadata={
            'model_label': args.label,
            'base_dir': str(args.base_dir),
            'edited_dir': str(args.edited_dir),
        },
        n_resamples=args.bootstrap_resamples,
        seed=args.seed,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(format_coding_markdown(report))
    print(f'\nSaved sealed coding report ({report["report_sha256"][:12]}) to {out}')


def _load_code_jsonl(path: str | Path, solution_key: str = 'solution') -> dict[str, str]:
    out: dict[str, str] = {}
    with Path(path).open('r', encoding='utf-8') as f:
        for idx, raw in enumerate(f):
            raw = raw.strip()
            if not raw:
                continue
            row = json.loads(raw)
            tid = str(row.get('task_id', row.get('question_id', idx)))
            out[tid] = str(row.get(solution_key, ''))
    return out


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)

    pl = sub.add_parser('plan', help='Print exact reproducible Option B coding benchmark commands')
    pl.add_argument('--base', required=True)
    pl.add_argument('--edited', required=True)
    pl.add_argument('--out', required=True)
    pl.add_argument('--label', default=None)
    pl.add_argument('--backend', choices=['vllm', 'hf'], default='vllm')
    pl.add_argument('--tp', type=int, default=1)
    pl.add_argument('--work-dir', default='/tmp/coding_eval')
    pl.add_argument('--reasoning-mode', choices=['auto', 'harmony', 'think', 'none'], default='auto')
    pl.add_argument('--trust-remote-code', action='store_true')
    pl.add_argument('--lcb-release', default='release_v5')
    pl.set_defaults(func=cmd_plan)

    san = sub.add_parser('sanitize', help='Strip Harmony/<think> reasoning and extract fenced Python in JSONL')
    san.add_argument('--src', required=True)
    san.add_argument('--dst', required=True)
    san.add_argument('--solution-key', default='solution')
    san.add_argument('--reasoning-mode', choices=['auto', 'harmony', 'think', 'none'], default='auto')
    san.set_defaults(func=cmd_sanitize)

    agg = sub.add_parser('aggregate', help='Aggregate Base & Edited coding results into a standalone sealed report')
    agg.add_argument('--base-dir', required=True)
    agg.add_argument('--edited-dir', required=True)
    agg.add_argument('--out', required=True)
    agg.add_argument('--label', default='checkpoint')
    agg.add_argument('--base-samples', default=None, help='Optional Base solutions JSONL for AST syntax health')
    agg.add_argument('--edited-samples', default=None, help='Optional Edited solutions JSONL for AST syntax health')
    agg.add_argument('--solution-key', default='solution')
    agg.add_argument('--bootstrap-resamples', type=int, default=10_000)
    agg.add_argument('--seed', type=int, default=20261202)
    agg.set_defaults(func=cmd_aggregate)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == '__main__':
    main()
