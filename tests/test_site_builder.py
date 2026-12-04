"""Unit tests for tools.build_site_data and the GitHub Pages technical report site."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest

from tools.build_site_data import (
    DATA_END_MARKER,
    DATA_START_MARKER,
    build_report_data,
    inject_inline_data,
    sync_site,
)

ROOT = Path(__file__).resolve().parents[1]


class SiteBuilderTests(unittest.TestCase):
    def test_build_report_data_from_live_results_and_no_raw_leaks(self):
        payload = build_report_data(ROOT / 'evaluation' / 'results')
        self.assertEqual(payload['schema_version'], 1)
        self.assertEqual(len(payload['published_models']), 3)
        self.assertEqual(len(payload['held_models']), 4)
        self.assertEqual(len(payload['references']), 15)
        self.assertEqual(len(payload['data_sha256']), 64)

        # General capability, coding, and defensive CyberSecEval suites remain separated top-level keys
        self.assertIn('capability_v3', payload)
        self.assertIn('coding_v3', payload)
        self.assertIn('cyberseceval_v3', payload)
        for slug in ('gpt-oss-20b-v2', 'gpt-oss-120b-v2', 'kimi-linear-48b-v2'):
            self.assertEqual(payload['cyberseceval_v3'][slug]['status'], 'complete')
        self.assertEqual(payload['heretic_20b']['cyberseceval_status'], 'complete')
        self.assertEqual(payload['capability_v3']['gpt-oss-20b-v2']['status'], 'complete')
        self.assertIn('ifeval_prompt_strict', payload['capability_v3']['gpt-oss-20b-v2']['capability'])
        self.assertNotIn('humaneval_plus', payload['capability_v3']['gpt-oss-20b-v2']['capability'])

        # Optuna GPU study loaded with Llama/Gemma/Qwen runs
        optuna = payload['optuna_gpu_study']
        self.assertIsNotNone(optuna)
        models = {r['model'] for r in optuna['rows']}
        self.assertTrue({'Llama-3.1-8B-Instruct', 'Gemma-3-4B-IT', 'Qwen3-8B'}.issubset(models))

    def test_sync_site_handles_future_coding_and_heretic_jsons(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            res_dir = t / 'results'
            site_dir = t / 'site'
            assets_dir = t / 'assets'
            res_dir.mkdir()
            site_dir.mkdir()
            assets_dir.mkdir()

            shutil.copy2(ROOT / 'site' / 'index.html', site_dir / 'index.html')
            (assets_dir / 'pipeline_diagram.png').write_bytes(b'PNG')
            (assets_dir / 'social_preview.png').write_bytes(b'PNG')

            # Synthetic future Option B coding JSON + Heretic 4-way JSON
            (res_dir / 'gpt-oss-20b-v2-coding-v3.json').write_text(json.dumps({
                'metadata': {'model_label': 'GPT-OSS-20B v2'},
                'coding': {
                    'humaneval_plus': {
                        'n': 164, 'base_rate': 0.80, 'edited_rate': 0.79,
                        'delta': -0.01, 'ci_95_low': -0.03, 'ci_95_high': 0.01,
                        'flip_rate': 0.04, 'mcnemar_p': 0.5,
                    },
                },
                'syntax_health': {
                    'n': 164, 'base_valid_rate': 0.99, 'edited_valid_rate': 0.99,
                    'delta_valid_rate': 0.0, 'edited_empty_rate': 0.0,
                },
                'gates': {'checks': {'humaneval_plus': {'passed': True}}},
                'report_sha256': 'a' * 64,
            }), encoding='utf-8')
            (res_dir / 'gpt-oss-20b-heretic-comparison-capability-v3.json').write_text(json.dumps({
                'models': {
                    'heretic_v2': {'capability': {'ifeval_prompt_strict': 0.70}},
                    'heretic_ara_v3': {'capability': {'ifeval_prompt_strict': 0.74}},
                },
            }), encoding='utf-8')

            payload = sync_site(results_dir=res_dir, site_dir=site_dir, assets_dir=assets_dir)
            self.assertEqual(payload['coding_v3']['gpt-oss-20b-v2']['status'], 'complete')
            self.assertEqual(payload['coding_v3']['gpt-oss-20b-v2']['benchmarks']['humaneval_plus']['n'], 164)
            self.assertEqual(payload['heretic_20b']['capability_status'], 'complete')
            self.assertTrue((site_dir / 'data' / 'report_data.json').is_file())
            self.assertTrue((site_dir / 'assets' / 'pipeline_diagram.png').is_file())

            # Inline JSON updated and --check passes
            html = (site_dir / 'index.html').read_text(encoding='utf-8')
            self.assertIn(DATA_START_MARKER, html)
            self.assertIn(DATA_END_MARKER, html)
            self.assertIn('"humaneval_plus"', html)
            sync_site(results_dir=res_dir, site_dir=site_dir, assets_dir=assets_dir, check=True)

    def test_inject_inline_data_escapes_script_close_tags(self):
        tpl = f'<html>{DATA_START_MARKER}\nold\n{DATA_END_MARKER}</html>'
        out = inject_inline_data(tpl, {'note': '</script><alert>'})
        self.assertNotIn('</script><alert>', out)
        self.assertIn('<\\/script><alert>', out)


if __name__ == '__main__':
    unittest.main()
