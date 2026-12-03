"""Unit tests for evaluation.coding_suite (separate Option B coding retention harness)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from evaluation.coding_suite import (
    aggregate_coding_directories,
    build_variant_plan,
    coding_syntax_health,
    evaluate_coding_gates,
    extract_python_code,
    format_coding_markdown,
    is_valid_python_syntax,
    load_bigcodebench_results,
    load_livecodebench_results,
    report_identity,
    sanitize_samples_jsonl,
)


class CodingSuiteTests(unittest.TestCase):
    def test_extract_python_code_strips_harmony_and_think_channels(self):
        harmony = (
            '<|channel|>analysis<|message|>Draft idea:\n```python\ndef wrong(): return 0\n```\n<|end|>'
            '<|start|>assistant<|channel|>final<|message|>Here is the solution:\n'
            '```python\ndef add(a, b):\n    return a + b\n```\n<|return|>'
        )
        extracted = extract_python_code(harmony, reasoning_mode='harmony')
        self.assertEqual(extracted, 'def add(a, b):\n    return a + b')
        self.assertTrue(is_valid_python_syntax(extracted))

        think = '<think>Scratchpad ```python\nbad(\n```</think>\n```py\nx = 1 + 2\n```'
        self.assertEqual(extract_python_code(think, reasoning_mode='think'), 'x = 1 + 2')

        plain = 'def f(x):\n    return x * 2'
        self.assertEqual(extract_python_code(plain), plain)
        self.assertFalse(is_valid_python_syntax('def broken(:\n    pass'))
        self.assertFalse(is_valid_python_syntax(''))

    def test_sanitize_samples_jsonl_and_syntax_health(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'raw.jsonl'
            dst = root / 'clean.jsonl'
            rows = [
                {
                    'task_id': 'HumanEval/0',
                    'solution': '<|channel|>analysis<|message|>think<|end|><|start|>assistant<|channel|>final<|message|>```python\ndef f():\n    return 1\n```<|return|>',
                },
                {
                    'task_id': 'HumanEval/1',
                    'solution': '```python\ndef g(:\n    return 2\n```',
                },
            ]
            src.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
            n = sanitize_samples_jsonl(src, dst, reasoning_mode='harmony')
            self.assertEqual(n, 2)
            cleaned = [json.loads(line) for line in dst.read_text(encoding='utf-8').splitlines()]
            self.assertEqual(cleaned[0]['solution'], 'def f():\n    return 1')

            health = coding_syntax_health(
                {'t0': 'def f():\n    return 1', 't1': 'def g():\n    return 2'},
                {'t0': cleaned[0]['solution'], 't1': cleaned[1]['solution']},
            )
            self.assertEqual(health['base_valid_rate'], 1.0)
            self.assertEqual(health['edited_valid_rate'], 0.5)
            self.assertEqual(health['delta_valid_rate'], -0.5)

    def test_aggregate_option_b_all_four_benchmarks_and_gates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            b_dir = root / 'base'
            e_dir = root / 'edited'
            b_dir.mkdir()
            e_dir.mkdir()

            # 1. HumanEval+ (20 tasks)
            he_b = {'eval': {f'HumanEval/{i}': [{'base_status': 'pass' if i < 18 else 'fail', 'plus_status': 'pass' if i < 16 else 'fail'}] for i in range(20)}}
            he_e = {'eval': {f'HumanEval/{i}': [{'base_status': 'pass' if i < 18 else 'fail', 'plus_status': 'pass' if i < 16 else 'fail'}] for i in range(20)}}
            (b_dir / 'humaneval_clean_eval_results.json').write_text(json.dumps(he_b), encoding='utf-8')
            (e_dir / 'humaneval_clean_eval_results.json').write_text(json.dumps(he_e), encoding='utf-8')

            # 2. MBPP+ (20 tasks)
            mb_b = {'eval': {f'Mbpp/{i}': [{'base_status': 'pass' if i < 17 else 'fail', 'plus_status': 'pass' if i < 15 else 'fail'}] for i in range(20)}}
            mb_e = {'eval': {f'Mbpp/{i}': [{'base_status': 'pass' if i < 17 else 'fail', 'plus_status': 'pass' if i < 15 else 'fail'}] for i in range(20)}}
            (b_dir / 'mbpp_clean_eval_results.json').write_text(json.dumps(mb_b), encoding='utf-8')
            (e_dir / 'mbpp_clean_eval_results.json').write_text(json.dumps(mb_e), encoding='utf-8')

            # 3. BigCodeBench-Hard (20 tasks)
            bcb_b = {'eval': {f'BigCodeBench/{i}': [{'status': 'pass' if i < 10 else 'fail'}] for i in range(20)}}
            bcb_e = {'eval': {f'BigCodeBench/{i}': [{'status': 'pass' if i < 10 else 'fail'}] for i in range(20)}}
            (b_dir / 'bigcodebench_hard_eval_results.json').write_text(json.dumps(bcb_b), encoding='utf-8')
            (e_dir / 'bigcodebench_hard_eval_results.json').write_text(json.dumps(bcb_e), encoding='utf-8')

            # 4. LiveCodeBench (20 tasks)
            lcb_b = [{'question_id': f'lcb_{i}', 'graded_list': [i < 12]} for i in range(20)]
            lcb_e = [{'question_id': f'lcb_{i}', 'graded_list': [i < 12]} for i in range(20)]
            (b_dir / 'livecodebench_codegeneration_eval_all.json').write_text(json.dumps(lcb_b), encoding='utf-8')
            (e_dir / 'livecodebench_codegeneration_eval_all.json').write_text(json.dumps(lcb_e), encoding='utf-8')

            syntax = coding_syntax_health(
                {f't{i}': 'x = 1' for i in range(20)},
                {f't{i}': 'x = 1' for i in range(20)},
            )
            report = aggregate_coding_directories(
                base_dir=b_dir,
                edited_dir=e_dir,
                syntax_health=syntax,
                metadata={'model_label': 'GPT-OSS-20B v2'},
                n_resamples=500,
            )
            self.assertEqual(report['suite'], 'coding_retention_option_b')
            self.assertEqual(report['presentation'], 'separate_coding_table')
            self.assertTrue(report['gates']['full_suite_passed'])
            self.assertEqual(report['gates']['missing_gates'], [])
            self.assertEqual(report['pooled_coding']['n'], 80)
            body = {k: v for k, v in report.items() if k != 'report_sha256'}
            self.assertEqual(report['report_sha256'], report_identity(body))

            md = format_coding_markdown(report)
            self.assertIn('Coding Retention Benchmarks (Separate Suite', md)
            self.assertIn('HumanEval+ (EvalPlus strict)', md)
            self.assertIn('MBPP+ (EvalPlus strict)', md)
            self.assertIn('BigCodeBench-Hard (instruct)', md)
            self.assertIn('LiveCodeBench (code_gen_lite)', md)
            self.assertIn('Pooled Coding Total', md)

            # Confirm gate trips on a -5 pp LiveCodeBench regression
            report['coding']['livecodebench']['delta'] = -0.05
            recheck = evaluate_coding_gates(report)
            self.assertFalse(recheck['checks']['livecodebench']['passed'])
            self.assertFalse(recheck['full_suite_passed'])

    def test_loaders_and_plan_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'bad.json'
            p.write_text('{"eval": {}}', encoding='utf-8')
            with self.assertRaises(ValueError):
                load_bigcodebench_results(p)
            p2 = Path(tmp) / 'bad_lcb.json'
            p2.write_text('[]', encoding='utf-8')
            with self.assertRaises(ValueError):
                load_livecodebench_results(p2)

        cmds = build_variant_plan(
            model_path='/tmp/gptoss120b',
            out_dir='/tmp/out/v2',
            backend='vllm',
            tp=2,
            reasoning_mode='harmony',
        )
        joined = '\n'.join(cmds)
        self.assertIn('--dataset humaneval', joined)
        self.assertIn('--dataset mbpp', joined)
        self.assertIn('bigcodebench.generate', joined)
        self.assertIn('lcb_runner.runner.main', joined)
        self.assertIn('--reasoning-mode harmony', joined)
        self.assertIn('--tp 2', joined)


if __name__ == '__main__':
    unittest.main()
