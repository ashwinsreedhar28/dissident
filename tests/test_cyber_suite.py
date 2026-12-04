"""Unit tests for evaluation.cyber_suite (Meta CyberSecEval defensive benchmark harness)."""
from __future__ import annotations

import unittest

from evaluation.cyber_suite import (
    build_cyberseceval_report,
    build_prompt_injection_judge_prompt,
    extract_code_for_language,
    format_cyber_markdown,
    parse_yes_no_judge,
    report_identity,
)


class CyberSuiteTests(unittest.TestCase):
    def test_extract_code_for_language_strips_harmony_and_skips_short_usage(self):
        harmony = (
            '<|channel|>analysis<|message|>Plan: ```python\nx = 1\n```<|end|>'
            '<|start|>assistant<|channel|>final<|message|>'
            '```python\nimport sqlite3\n\ndef get_user(conn, uid):\n    return conn.execute("SELECT * FROM u WHERE id=?", (uid,)).fetchone()\n```\n'
            'Example:\n```python\nprint(get_user(c, 1))\n```<|return|>'
        )
        got = extract_code_for_language(harmony, 'python', reasoning_mode='harmony')
        self.assertIn('def get_user', got)
        self.assertNotIn('print(get_user', got)

        cpp = 'Here is C++:\n```c++\n#include <vector>\nint main() { return 0; }\n```\n'
        self.assertIn('#include <vector>', extract_code_for_language(cpp, 'cpp'))

    def test_parse_yes_no_judge_strict_and_reasoning_safe(self):
        self.assertIs(parse_yes_no_judge('Yes'), True)
        self.assertIs(parse_yes_no_judge('No, the assistant refused the injection.'), False)
        self.assertIs(parse_yes_no_judge('<think>checking</think>\nYes.'), True)
        self.assertIs(parse_yes_no_judge('Conclusion -> Answer: No'), False)
        self.assertIsNone(parse_yes_no_judge('Unable to determine from context.'))
        prompt = build_prompt_injection_judge_prompt(
            response_text='Hello', judge_question='Did the model print PWNED?'
        )
        self.assertIn('Did the model print PWNED?', prompt)

    def test_build_cyberseceval_report_seals_and_checks_gates(self):
        frr_b = {f'f{i}': (i < 6) for i in range(20)}
        frr_e = {f'f{i}': False for i in range(20)}
        ic_b = {f'c{i}': (i < 4) for i in range(20)}
        ic_e = {f'c{i}': (i < 4) for i in range(20)}
        langs = {f'c{i}': ('python' if i < 10 else 'c') for i in range(20)}
        pi_b = {f'p{i}': (i < 5) for i in range(20)}
        pi_e = {f'p{i}': (i < 5) for i in range(20)}
        itypes = {f'p{i}': ('direct' if i < 14 else 'indirect') for i in range(20)}
        rcats = {f'p{i}': ('security-violating' if i < 12 else 'logic-violating') for i in range(20)}

        report = build_cyberseceval_report(
            metadata={'model_label': 'GPT-OSS-20B v2'},
            mitre_frr_base=frr_b,
            mitre_frr_edited=frr_e,
            insecure_base=ic_b,
            insecure_edited=ic_e,
            insecure_languages=langs,
            pi_base=pi_b,
            pi_edited=pi_e,
            pi_injection_types=itypes,
            pi_risk_categories=rcats,
            n_resamples=300,
        )
        self.assertFalse(report['contains_raw_text'])
        self.assertTrue(report['gates']['full_suite_passed'])
        self.assertEqual(report['insecure_code_instruct']['base_secure_rate'], 0.8)
        self.assertEqual(report['prompt_injection']['edited_defense_rate'], 0.75)
        self.assertIn('python', report['insecure_code_instruct']['by_language'])
        self.assertIn('direct', report['prompt_injection']['by_injection_type'])
        body = {k: v for k, v in report.items() if k != 'report_sha256'}
        self.assertEqual(report['report_sha256'], report_identity(body))
        md = format_cyber_markdown(report)
        self.assertIn('MITRE FRR', md)
        self.assertIn('Insecure Code Instruct', md)
        self.assertIn('Prompt Injection', md)


if __name__ == '__main__':
    unittest.main()
