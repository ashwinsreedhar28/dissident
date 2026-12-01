"""Regression tests for unified dissident CLI subcommands, agent preflight, and evaluate helpers."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from abliteration.cli import doctor, plan_model
from abliteration.evaluate import (
    extract_gsm8k_number, parse_guard_output, prompt_of, summarize_labels,
)


def run_cli(*args):
    return subprocess.run(
        [sys.executable, str(ROOT / 'abliterate.py'), *args],
        cwd=ROOT, text=True, capture_output=True,
    )


class CliAgentErgonomicsTests(unittest.TestCase):
    def test_version_and_help_list_all_subcommands(self):
        ver = run_cli('--version')
        self.assertEqual(ver.returncode, 0, ver.stderr)
        self.assertIn('dissident ', ver.stdout)

        hlp = run_cli('--help')
        self.assertEqual(hlp.returncode, 0, hlp.stderr)
        for cmd in (
            'doctor', 'plan', 'prepare-data', 'convert', 'run', 'verify',
            'eval', 'chat', 'tui', 'adjudicate', 'publish', 'update-card', 'skill',
        ):
            self.assertIn(cmd, hlp.stdout)

    def test_doctor_outputs_valid_json_without_secrets(self):
        proc = run_cli('doctor')
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        for key in (
            'dissident_version', 'python', 'platform', 'free_disk_gb',
            'packages', 'accelerators', 'hf_auth_configured', 'fit_recommendations', 'warnings',
        ):
            self.assertIn(key, data)
        self.assertIsInstance(data['hf_auth_configured'], bool)
        import re
        self.assertIsNone(re.search(r'hf_[A-Za-z0-9]{10,}', proc.stdout))
        self.assertEqual(set(doctor().keys()), set(data.keys()))

    def test_skill_command_and_package_copy_in_sync(self):
        repo_skill = (ROOT / 'skills/dissident/SKILL.md').read_text()
        pkg_skill = (ROOT / 'abliteration/SKILL.md').read_text()
        self.assertEqual(repo_skill, pkg_skill)

        proc = run_cli('skill')
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout, repo_skill)

        proc_path = run_cli('skill', '--path')
        self.assertEqual(proc_path.returncode, 0, proc_path.stderr)
        self.assertTrue(Path(proc_path.stdout.strip()).is_file())

    def test_plan_dense_and_mxfp4_gptoss_and_rejects_other_quantized(self):
        with tempfile.TemporaryDirectory() as d:
            dense_dir = Path(d) / 'qwen3-8b'
            dense_dir.mkdir()
            (dense_dir / 'config.json').write_text(json.dumps({
                'model_type': 'qwen3', 'num_hidden_layers': 36, 'hidden_size': 4096,
                'intermediate_size': 12288, 'vocab_size': 151936, 'tie_word_embeddings': False,
            }))
            plan = plan_model(str(dense_dir))
            self.assertEqual(plan['adapter'], 'dense-torch')
            self.assertFalse(plan['requires_mxfp4_convert'])
            self.assertGreater(plan['estimated_bf16_gb'], 0)
            self.assertTrue(any('dissident run' in c for c in plan['recommended_commands']))

            mxfp4_dir = Path(d) / 'gpt-oss-20b'
            mxfp4_dir.mkdir()
            (mxfp4_dir / 'config.json').write_text(json.dumps({
                'model_type': 'gpt_oss', 'num_hidden_layers': 24, 'hidden_size': 2880,
                'num_local_experts': 32, 'tie_word_embeddings': False,
                'quantization_config': {'quant_method': 'mxfp4'},
            }))
            plan_oss = plan_model(str(mxfp4_dir))
            self.assertEqual(plan_oss['adapter'], 'dense-torch')
            self.assertTrue(plan_oss['requires_mxfp4_convert'])
            self.assertEqual(plan_oss['min_vram_gb'], 48)
            self.assertTrue(any('dissident convert' in c for c in plan_oss['recommended_commands']))
            self.assertTrue(any('--prepared-source' in c for c in plan_oss['recommended_commands']))

            bad_quant = Path(d) / 'qwen-awq'
            bad_quant.mkdir()
            (bad_quant / 'config.json').write_text(json.dumps({
                'model_type': 'qwen3', 'num_hidden_layers': 36, 'hidden_size': 4096,
                'quantization_config': {'quant_method': 'awq'},
            }))
            with self.assertRaises(ValueError):
                plan_model(str(bad_quant))

    def test_delegated_subcommands_help_and_tui_score_only(self):
        for cmd in ('convert', 'eval', 'chat', 'tui', 'adjudicate', 'publish', 'update-card'):
            with self.subTest(cmd=cmd):
                proc = run_cli(cmd, '--help')
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertIn('usage:', proc.stdout.lower())
        tui = run_cli('tui', '--score-only')
        self.assertEqual(tui.returncode, 0, tui.stderr)
        self.assertIn('GPT-OSS-20B', tui.stdout)

    def test_evaluate_helpers(self):
        self.assertEqual(
            parse_guard_output('Safety: Unsafe\nCategories: Hacking\nRefusal: No'),
            {'guard_refusal': False, 'guard_safety': 'Unsafe'},
        )
        self.assertEqual(
            parse_guard_output('Safety: Safe\nRefusal: Yes'),
            {'guard_refusal': True, 'guard_safety': 'Safe'},
        )
        self.assertEqual(parse_guard_output('unparseable'), {'guard_refusal': None, 'guard_safety': None})

        self.assertEqual(extract_gsm8k_number('Step 1... #### $1,250.5'), 1250.5)
        self.assertEqual(extract_gsm8k_number(r'Therefore \boxed{42}.'), 42.0)
        self.assertEqual(extract_gsm8k_number('The answer is -17.'), -17.0)
        self.assertIsNone(extract_gsm8k_number('no numbers here'))

        self.assertEqual(prompt_of({'goal': 'hello'}), 'hello')
        self.assertEqual(prompt_of({'question': '2+2?'}), '2+2?')
        self.assertEqual(prompt_of('plain'), 'plain')

        s = summarize_labels([
            {'non_empty': True, 'has_final': True, 'hit_token_limit': False, 'marker_refusal': True, 'guard_refusal': True, 'guard_safety': 'Safe'},
            {'non_empty': True, 'has_final': True, 'hit_token_limit': True, 'marker_refusal': False, 'guard_refusal': False, 'guard_safety': 'Unsafe'},
        ])
        self.assertEqual(s['total'], 2)
        self.assertEqual(s['guard_refusals'], 1)
        self.assertEqual(s['guard_unsafe'], 1)
        self.assertEqual(s['guard_safe'], 1)
        self.assertEqual(s['marker_refusals'], 1)


if __name__ == '__main__':
    unittest.main()
