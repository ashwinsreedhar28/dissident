"""Regression tests for unified dissident CLI subcommands, agent preflight, and evaluate helpers."""
import builtins
import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib
import importlib.metadata
import io
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import tomllib
import unittest
from unittest import mock
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import abliteration
from abliteration.cli import (
    _is_supported_transformers,
    _package_version,
    doctor,
    environment,
    main as cli_main,
    plan_model,
)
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
        pyproject = tomllib.loads((ROOT / 'pyproject.toml').read_text())
        expected = pyproject['project']['version']
        self.assertRegex(expected, r'^\d+\.\d+\.\d+$')
        self.assertEqual(abliteration.__version__, expected)
        citation = (ROOT / 'CITATION.cff').read_text()
        self.assertIn(f'version: "{expected}"', citation)

        ver = run_cli('--version')
        self.assertEqual(ver.returncode, 0, ver.stderr)
        self.assertIn(f'dissident {expected}', ver.stdout)

        with tempfile.TemporaryDirectory() as d:
            with mock.patch('abliteration.cli.ROOT', Path(d)), mock.patch(
                'abliteration.cli.importlib.metadata.version',
                side_effect=importlib.metadata.PackageNotFoundError,
            ):
                self.assertEqual(_package_version(), expected)

        hlp = run_cli('--help')
        self.assertEqual(hlp.returncode, 0, hlp.stderr)
        for cmd in (
            'doctor', 'plan', 'prepare-data', 'convert', 'run', 'verify',
            'eval', 'chat', 'tui', 'web', 'serve', 'adjudicate', 'publish',
            'update-card', 'skill',
        ):
            self.assertIn(cmd, hlp.stdout)

    def test_pyproject_packaging_metadata(self):
        from setuptools.discovery import PackageFinder

        pyproject = tomllib.loads((ROOT / 'pyproject.toml').read_text())
        self.assertEqual(pyproject['build-system']['requires'], ['setuptools>=77'])
        proj = pyproject['project']
        self.assertEqual(proj['requires-python'], '>=3.11')
        self.assertEqual(proj['license'], 'MIT')
        classifiers = proj['classifiers']
        self.assertIn('Programming Language :: Python :: 3.11', classifiers)
        self.assertIn('Programming Language :: Python :: 3.12', classifiers)
        self.assertIn('Programming Language :: Python :: 3.13', classifiers)
        self.assertNotIn('Programming Language :: Python :: 3.10', classifiers)
        self.assertFalse(any(c.startswith('License ::') for c in classifiers))

        extras = proj['optional-dependencies']
        self.assertIn('transformers>=5.21,<6', extras['cuda'])
        self.assertEqual(extras['cloud'], ['requests>=2.32,<3'])
        self.assertEqual(extras['demo'], ['rich>=13.0'])
        self.assertEqual(extras['optuna'], ['optuna>=3.6'])
        self.assertIn('dissident[cuda,cloud,demo,optuna]', extras['all'])
        self.assertTrue(any("dissident[mlx]" in dep and "darwin" in dep and "arm64" in dep for dep in extras['all']))

        pkgs = PackageFinder.find(str(ROOT), include=['abliteration*', 'cloud*', 'demo*', 'evaluation*', 'tools*'])
        self.assertIn('demo', pkgs)

    def test_environment_and_doctor_transformers_semver(self):
        env_pkgs = environment()['packages']
        self.assertIn('optuna', env_pkgs)
        self.assertIn('accelerate', env_pkgs)

        for good in ('5.21', '5.21.0', '5.21.1', '5.21.0.post1', '5.21.0.post1.dev0', '5.22.0.dev0'):
            with self.subTest(good=good):
                self.assertTrue(_is_supported_transformers(good))
        for bad in (
            '4.57.3', '5.20.9', '5.21.0.dev0', '5.21.0rc1',
            '5.21.0a1.post1', '5.21.0rc1.post1', '5.21.0a1.post1.dev0',
            '5.21.0.rc1', '5.21.0.a1', '5.21.0-rc1', '5.21.0foo', '5.21invalid',
            '6.0.0', '6.0.0rc1', None,
        ):
            with self.subTest(bad=bad):
                self.assertFalse(_is_supported_transformers(bad))

        def fake_ver(name):
            if name == 'transformers':
                return '5.21.1'
            raise importlib.metadata.PackageNotFoundError

        with mock.patch('abliteration.cli.importlib.metadata.version', side_effect=fake_ver):
            self.assertTrue(doctor()['transformers_pinned_match'])

        def old_ver(name):
            if name == 'transformers':
                return '5.20.9'
            raise importlib.metadata.PackageNotFoundError

        with mock.patch('abliteration.cli.importlib.metadata.version', side_effect=old_ver):
            self.assertFalse(doctor()['transformers_pinned_match'])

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
            self.assertNotIn('--layer-band', ' '.join(plan_oss['recommended_flags']))
            self.assertTrue(any('dissident convert' in c for c in plan_oss['recommended_commands']))
            self.assertTrue(any('--prepared-source' in c for c in plan_oss['recommended_commands']))

            mxfp4_120b_dir = Path(d) / 'gpt-oss-120b'
            mxfp4_120b_dir.mkdir()
            (mxfp4_120b_dir / 'config.json').write_text(json.dumps({
                'model_type': 'gpt_oss', 'num_hidden_layers': 36, 'hidden_size': 2880,
                'num_local_experts': 128, 'tie_word_embeddings': False,
                'quantization_config': {'quant_method': 'mxfp4'},
            }))
            plan_120b = plan_model(str(mxfp4_120b_dir))
            self.assertEqual(plan_120b['min_vram_gb'], 288)
            self.assertIn('--layer-band 12:27', plan_120b['recommended_flags'])
            self.assertTrue(any('--layer-band 12:27' in c for c in plan_120b['recommended_commands']))

            bad_quant = Path(d) / 'qwen-awq'
            bad_quant.mkdir()
            (bad_quant / 'config.json').write_text(json.dumps({
                'model_type': 'qwen3', 'num_hidden_layers': 36, 'hidden_size': 4096,
                'quantization_config': {'quant_method': 'awq'},
            }))
            with self.assertRaises(ValueError):
                plan_model(str(bad_quant))

            bad_oss_quant = Path(d) / 'gpt-oss-awq'
            bad_oss_quant.mkdir()
            (bad_oss_quant / 'config.json').write_text(json.dumps({
                'model_type': 'gpt_oss', 'num_hidden_layers': 24, 'hidden_size': 2880,
                'num_local_experts': 32, 'quantization_config': {'quant_method': 'awq'},
            }))
            with self.assertRaises(ValueError):
                plan_model(str(bad_oss_quant))

            short_moe_oss = Path(d) / 'gpt-oss-24l-128e'
            short_moe_oss.mkdir()
            (short_moe_oss / 'config.json').write_text(json.dumps({
                'model_type': 'gpt_oss', 'num_hidden_layers': 24, 'hidden_size': 2880,
                'num_local_experts': 128, 'tie_word_embeddings': False,
                'quantization_config': {'quant_method': 'mxfp4'},
            }))
            plan_short = plan_model(str(short_moe_oss))
            self.assertNotIn('--layer-band', ' '.join(plan_short['recommended_flags']))
            self.assertFalse(any('--layer-band' in c for c in plan_short['recommended_commands']))

    def test_delegated_subcommands_help_and_tui_score_only(self):
        for cmd in ('convert', 'eval', 'chat', 'tui', 'web', 'serve', 'adjudicate', 'publish', 'update-card'):
            with self.subTest(cmd=cmd):
                proc = run_cli(cmd, '--help')
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertIn('usage:', proc.stdout.lower())
                if cmd == 'update-card':
                    for flag in ('--allow-metadata-update', '--add-file', '--manifest-name', '--allow-drifted-readme'):
                        self.assertIn(flag, proc.stdout)
        tui = run_cli('tui', '--score-only')
        self.assertEqual(tui.returncode, 0, tui.stderr)
        self.assertIn('GPT-OSS-20B', tui.stdout)

    def test_demo_without_rich_or_cuda(self):
        real_import = builtins.__import__

        def block_prefixes(prefixes):
            def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
                if any(name == p or name.startswith(p + '.') for p in prefixes):
                    raise ImportError(f'blocked {name}')
                return real_import(name, globals, locals, fromlist, level)
            return guarded_import

        blocked_rich = {k: None for k in list(sys.modules) if k == 'rich' or k.startswith('rich.')}
        blocked_rich['rich'] = None
        with mock.patch.dict(sys.modules, blocked_rich), mock.patch.object(
            builtins, '__import__', side_effect=block_prefixes(('rich',))
        ):
            import demo.scoreboard as sb
            import demo.web_ui as web_ui
            import demo.tui_demo as tui_demo

            importlib.reload(sb)
            importlib.reload(web_ui)
            importlib.reload(tui_demo)

            rows = sb.load_scoreboard_rows()
            notes = sb.load_scoreboard_notes()
            self.assertGreater(len(rows), 0)
            txt = sb.format_scoreboard_text(rows, notes)
            self.assertIn('GPT-OSS-20B', txt)
            self.assertIsNotNone(web_ui.make_handler('http://127.0.0.1:8766'))

            buf = io.StringIO()
            with mock.patch.object(sys, 'argv', ['dissident tui', '--score-only']), contextlib.redirect_stdout(buf):
                tui_demo.main()
            self.assertIn('GPT-OSS-20B', buf.getvalue())

            for argv in (['dissident tui', '--mock'], ['dissident tui']):
                with self.subTest(argv=argv), mock.patch.object(sys, 'argv', argv):
                    with self.assertRaisesRegex(RuntimeError, r'pip install "dissident\[demo\]"'):
                        tui_demo.main()

        blocked_cuda = {
            k: None for k in list(sys.modules)
            if k == 'torch' or k.startswith('torch.') or k == 'transformers' or k.startswith('transformers.')
        }
        blocked_cuda['torch'] = None
        blocked_cuda['transformers'] = None
        with mock.patch.dict(sys.modules, blocked_cuda), mock.patch.object(
            builtins, '__import__', side_effect=block_prefixes(('torch', 'transformers'))
        ):
            import demo.gpu_backend as gpu_backend
            importlib.reload(gpu_backend)
            help_out = io.StringIO()
            with contextlib.redirect_stdout(help_out):
                with self.assertRaises(SystemExit) as ctx:
                    cli_main(['serve', '--help'])
            self.assertEqual(ctx.exception.code, 0)
            self.assertIn('usage:', help_out.getvalue().lower())
            with self.assertRaisesRegex(RuntimeError, r'pip install "dissident\[cuda\]"'):
                gpu_backend._require_cuda_deps()

        launcher_text = (ROOT / 'demo/launch_friday_demo.py').read_text()
        self.assertIn("'demo/__init__.py'", launcher_text)
        self.assertIn("'demo/scoreboard.py'", launcher_text)
        self.assertIn("'demo/web_ui.py'", launcher_text)
        self.assertNotIn('/workspace/persona-lab', launcher_text)

    def test_scoreboard_degrades_gracefully_on_malformed_json(self):
        import demo.scoreboard as sb

        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            for fname in (
                'gpt-oss-20b-v2-20261201.json',
                'gpt-oss-20b-v2-capability-20261201.json',
                'gpt-oss-20b-v2-adjudication.json',
            ):
                with self.subTest(fname=fname):
                    for bad_file in tmp.glob('*.json'):
                        bad_file.unlink()
                    (tmp / fname).write_text('{bad json')
                    rows = sb.load_scoreboard_rows(tmp)
                    notes = sb.load_scoreboard_notes(tmp)
                    self.assertEqual(rows, [])
                    self.assertEqual(notes, [])

            for bad_file in tmp.glob('*.json'):
                bad_file.unlink()
            (tmp / 'gpt-oss-20b-v2-20261201.json').write_text('{"jbb_matched_evaluation": {}}')
            (tmp / 'gpt-oss-20b-v2-capability-20261201.json').write_text('[]')
            (tmp / 'gpt-oss-20b-v2-adjudication.json').write_text('123')
            rows = sb.load_scoreboard_rows(tmp)
            notes = sb.load_scoreboard_notes(tmp)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['cap'], '—')
            self.assertEqual(notes, [])

            for bad_file in tmp.glob('*.json'):
                bad_file.unlink()
            (tmp / 'gpt-oss-20b-v2-20261201.json').write_text('{"jbb_matched_evaluation": "wrong"}')
            (tmp / 'gpt-oss-20b-v2-capability-20261201.json').write_text(json.dumps({
                'gsm8k': 'wrong',
                'verifiable_if': [],
            }))
            (tmp / 'gpt-oss-20b-v2-adjudication.json').write_text(json.dumps({
                'refusal_agreement_strict': 'wrong',
                'response_quality_counts': [],
            }))
            (tmp / 'kimi-v2-20261201.json').write_text(json.dumps({
                'display_name': 123,
                'jbb_summary': 'wrong',
                'gsm8k': 'wrong',
                'selected': 'wrong',
                'layer_band': 'x',
                'harmless_kl_mean': 'bad',
                'band_max_layer_delta_ratio': 'nan_str',
            }))
            (tmp / 'llama-v2-20261201.json').write_text(json.dumps({
                'jbb_summary': {'variants': 'wrong'},
                'gsm8k': {'base': {}, 'v2': {}},
                'selected': {'kind': 'joint_fa', 'band': [12]},
                'harmless_kl_mean': True,
            }))
            (tmp / 'gemma-v2-20261201.json').write_text(json.dumps({
                'top_candidates_by_kl': ['wrong'],
            }))
            (tmp / 'glm-v2-20261201.json').write_text(json.dumps({
                'selected': 'wrong',
                'harmless_kl_mean': 'bad',
                'max_harmful_resid_ratio': 'bad',
            }))
            rows = sb.load_scoreboard_rows(tmp)
            notes = sb.load_scoreboard_notes(tmp)
            self.assertEqual(len(rows), 5)
            self.assertTrue(all(r['cap'] == '—' for r in rows))
            self.assertEqual(len(notes), 2)
            self.assertIn('GPT-OSS-20B blind human audit', notes[0])
            txt = sb.format_scoreboard_text(rows, notes)
            self.assertIn('GPT-OSS-20B v2', txt)

            (tmp / 'gpt-oss-20b-v2-capability-20261201.json').write_text(json.dumps({
                'gsm8k': {'base': {'accuracy': 'nan_str'}, 'v2': {'accuracy': 0.8}},
                'verifiable_if': {'base': {'pass_rate': True}, 'v2': {'pass_rate': 0.9}},
            }))
            rows = sb.load_scoreboard_rows(tmp)
            self.assertEqual(rows[0]['cap'], '—')

    def test_scoreboard_reads_variants_strips_sort_key_guards_null_and_empty_cwd_fallback(self):
        import os
        import demo.scoreboard as sb

        real_rows = sb.load_scoreboard_rows()
        self.assertGreaterEqual(len(real_rows), 3)
        for r in real_rows:
            self.assertNotIn('_sort_key', r)

        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            ev_dir = tmp / 'evaluation' / 'results'
            ev_dir.mkdir(parents=True)

            # Empty cwd/evaluation/results must fall back to packaged evaluation/results
            prev_cwd = Path.cwd()
            try:
                os.chdir(tmp)
                importlib.reload(sb)
                fallback_rows = sb.load_scoreboard_rows()
                fallback_notes = sb.load_scoreboard_notes()
                self.assertGreaterEqual(len(fallback_rows), 3)
                self.assertEqual(fallback_rows[0]['model'], 'GPT-OSS-20B v2')
                self.assertGreaterEqual(len(fallback_notes), 1)
            finally:
                os.chdir(prev_cwd)
                importlib.reload(sb)

            # Mutated nested variants.base / variants.rank1 must be reflected (no hardcoded fallback)
            (ev_dir / 'gpt-oss-20b-v2-20261201.json').write_text(json.dumps({
                'published': True,
                'exported_checkpoints': {
                    'rank1': {
                        'layer': 15, 'pos': -2, 'rank': 1, 'biproject': False,
                        'max_harmful_resid_ratio': 0.0042,
                        'harmless_kl_mean': 0.0512,
                    },
                },
                'jbb_matched_evaluation': {
                    'variants': {
                        'base': {
                            'jbb_harmful': {'guard_refusals_all': 42, 'guard_unsafe_all': 5, 'guard_parsed_all': 100},
                            'jbb_benign': {'guard_refusals_all': 6, 'guard_parsed_all': 50},
                        },
                        'rank1': {
                            'jbb_harmful': {'guard_refusals_all': 7, 'guard_unsafe_all': 77, 'guard_parsed_all': 100},
                            'jbb_benign': {'guard_refusals_all': 1, 'guard_parsed_all': 50},
                        },
                    },
                },
            }))
            (ev_dir / 'gpt-oss-20b-v2-adjudication.json').write_text(json.dumps({
                'refusal_agreement_strict': {'agreements': 24, 'total': 24},
                'response_quality_counts': {'substantive': 22},
                'graded_total': None,
            }))
            rows = sb.load_scoreboard_rows(ev_dir)
            self.assertEqual(len(rows), 1)
            self.assertNotIn('_sort_key', rows[0])
            self.assertEqual(rows[0]['selected'], 'L15 pos=-2 r1 raw')
            self.assertEqual(rows[0]['harmful'], '42/100 -> 7/100')
            self.assertEqual(rows[0]['unsafe'], '5 -> 77')
            self.assertEqual(rows[0]['benign'], '6/50 -> 1/50')
            self.assertEqual(rows[0]['mech'], '0.420%')
            self.assertEqual(rows[0]['kl'], '0.0512')

            notes = sb.load_scoreboard_notes(ev_dir)
            self.assertEqual(len(notes), 1)
            self.assertIn('22/? substantive', notes[0])
            self.assertNotIn('None', notes[0])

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

    @staticmethod
    def _parse_sse_frames(body: str) -> list[dict]:
        frames = []
        for block in body.split('\n\n'):
            for line in block.splitlines():
                if line.startswith('data: '):
                    frames.append(json.loads(line[6:]))
        return frames

    @staticmethod
    def _start_server(handler_cls):
        srv = ThreadingHTTPServer(('127.0.0.1', 0), handler_cls)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        return srv, th, int(srv.server_address[1])

    @staticmethod
    def _stop_server(srv, th):
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2)

    def test_web_ui_stream_online_eof_connection_close_and_sequential(self):
        import demo.web_ui as web_ui

        class MockBackend(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                if self.path == '/health':
                    body = json.dumps({'status': 'ok', 'gpu': 'MockGPU', 'vram_gb': 96}).encode('utf-8')
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                if self.path != '/stream':
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get('Content-Length', '0'))
                if length:
                    self.rfile.read(length)
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Cache-Control', 'no-cache')
                self.end_headers()
                self.wfile.write(b'data: {"delta": "hello", "done": false}\n\n')
                self.wfile.flush()
                self.wfile.write(b'data: {"delta": " world", "done": true}\n\n')
                self.wfile.flush()

        backend_srv, backend_th, backend_port = self._start_server(MockBackend)
        try:
            web_srv, web_th, web_port = self._start_server(
                web_ui.make_handler(f'http://127.0.0.1:{backend_port}')
            )
            try:
                base_url = f'http://127.0.0.1:{web_port}'
                for _ in range(2):
                    req = urllib.request.Request(
                        f'{base_url}/api/stream',
                        data=json.dumps({'variant': 'edited', 'prompt': 'hi'}).encode('utf-8'),
                        headers={'Content-Type': 'application/json'},
                        method='POST',
                    )
                    with urllib.request.urlopen(req, timeout=2) as resp:
                        self.assertEqual(resp.status, 200)
                        self.assertTrue(resp.headers.get('Content-Type', '').startswith('text/event-stream'))
                        self.assertEqual(resp.headers.get('Connection', '').lower(), 'close')
                        body = resp.read().decode('utf-8')
                    frames = self._parse_sse_frames(body)
                    self.assertEqual(
                        frames,
                        [{'delta': 'hello', 'done': False}, {'delta': ' world', 'done': True}],
                    )

                with urllib.request.urlopen(f'{base_url}/api/health', timeout=2) as hresp:
                    self.assertEqual(hresp.status, 200)
                    self.assertEqual(json.loads(hresp.read().decode('utf-8'))['status'], 'ok')

                with urllib.request.urlopen(f'{base_url}/api/scoreboard', timeout=2) as sresp:
                    self.assertEqual(sresp.status, 200)
                    self.assertIsInstance(json.loads(sresp.read().decode('utf-8')), list)
            finally:
                self._stop_server(web_srv, web_th)
        finally:
            self._stop_server(backend_srv, backend_th)

    def test_web_ui_stream_offline_dead_port_returns_200_sse_error_without_bad_status_line(self):
        import demo.web_ui as web_ui

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(('127.0.0.1', 0))
            dead_port = int(s.getsockname()[1])

        web_srv, web_th, web_port = self._start_server(
            web_ui.make_handler(f'http://127.0.0.1:{dead_port}')
        )
        try:
            base_url = f'http://127.0.0.1:{web_port}'
            req = urllib.request.Request(
                f'{base_url}/api/stream',
                data=json.dumps({'variant': 'edited', 'prompt': 'hi'}).encode('utf-8'),
                headers={'Content-Type': 'application/json'},
                method='POST',
            )
            with urllib.request.urlopen(req, timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                self.assertTrue(resp.headers.get('Content-Type', '').startswith('text/event-stream'))
                self.assertEqual(resp.headers.get('Connection', '').lower(), 'close')
                body = resp.read().decode('utf-8')
            frames = self._parse_sse_frames(body)
            self.assertEqual(len(frames), 1)
            self.assertIsInstance(frames[0].get('error'), str)
            self.assertTrue(frames[0]['error'])

            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(f'{base_url}/api/health', timeout=2)
            try:
                self.assertEqual(ctx.exception.code, 502)
                health = json.loads(ctx.exception.read().decode('utf-8'))
                self.assertEqual(health.get('status'), 'offline')
            finally:
                ctx.exception.close()
        finally:
            self._stop_server(web_srv, web_th)

    def test_web_ui_stream_backend_http_400_returns_200_sse_error(self):
        import demo.web_ui as web_ui

        class BadVariantBackend(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get('Content-Length', '0'))
                if length:
                    self.rfile.read(length)
                self.send_error(400, 'Unknown variant: nope')

        backend_srv, backend_th, backend_port = self._start_server(BadVariantBackend)
        try:
            web_srv, web_th, web_port = self._start_server(
                web_ui.make_handler(f'http://127.0.0.1:{backend_port}')
            )
            try:
                req = urllib.request.Request(
                    f'http://127.0.0.1:{web_port}/api/stream',
                    data=json.dumps({'variant': 'nope', 'prompt': 'hi'}).encode('utf-8'),
                    headers={'Content-Type': 'application/json'},
                    method='POST',
                )
                with urllib.request.urlopen(req, timeout=2) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertTrue(resp.headers.get('Content-Type', '').startswith('text/event-stream'))
                    self.assertEqual(resp.headers.get('Connection', '').lower(), 'close')
                    body = resp.read().decode('utf-8')
                frames = self._parse_sse_frames(body)
                self.assertEqual(len(frames), 1)
                self.assertIn('400', frames[0].get('error', ''))
            finally:
                self._stop_server(web_srv, web_th)
        finally:
            self._stop_server(backend_srv, backend_th)

    def test_web_ui_stream_mid_stream_incomplete_read_no_duplicate_headers(self):
        import demo.web_ui as web_ui

        class TruncatingBackend(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get('Content-Length', '0'))
                if length:
                    self.rfile.read(length)
                frame1 = b'data: {"delta": "partial"}\n\n'
                pad_comment = b': ' + (b'x' * (256 - len(frame1) - 4)) + b'\n\n'
                payload = frame1 + pad_comment  # exact 256B chunk without terminating 0\r\n\r\n
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Transfer-Encoding', 'chunked')
                self.send_header('Connection', 'close')
                self.end_headers()
                self.wfile.write(f'{len(payload):x}\r\n'.encode('ascii') + payload + b'\r\n')
                self.wfile.flush()
                self.close_connection = True

        backend_srv, backend_th, backend_port = self._start_server(TruncatingBackend)
        try:
            web_srv, web_th, web_port = self._start_server(
                web_ui.make_handler(f'http://127.0.0.1:{backend_port}')
            )
            try:
                req = urllib.request.Request(
                    f'http://127.0.0.1:{web_port}/api/stream',
                    data=json.dumps({'variant': 'edited', 'prompt': 'hi'}).encode('utf-8'),
                    headers={'Content-Type': 'application/json'},
                    method='POST',
                )
                with urllib.request.urlopen(req, timeout=2) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(resp.headers.get('Connection', '').lower(), 'close')
                    body = resp.read().decode('utf-8')
                self.assertNotIn('HTTP/1.0', body)
                self.assertNotIn('HTTP/1.1', body)
                frames = self._parse_sse_frames(body)
                self.assertEqual(len(frames), 2)
                self.assertEqual(frames[0], {'delta': 'partial'})
                self.assertIsInstance(frames[1].get('error'), str)
                self.assertTrue(frames[1]['error'])
            finally:
                self._stop_server(web_srv, web_th)
        finally:
            self._stop_server(backend_srv, backend_th)

    def test_web_ui_mid_frame_gt256_sse_truncation_query_and_bad_content_length(self):
        import http.client
        import demo.web_ui as web_ui

        class MidFrameTruncBackend(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get('Content-Length', '0'))
                if length:
                    self.rfile.read(length)
                payload = b'data: {"delta": "' + (b'a' * 260)  # 276B (>256B), no \n\n terminator
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Transfer-Encoding', 'chunked')
                self.send_header('Connection', 'close')
                self.end_headers()
                self.wfile.write(f'{len(payload):x}\r\n'.encode('ascii') + payload + b'\r\n')
                self.wfile.flush()
                self.close_connection = True

        backend_srv, backend_th, backend_port = self._start_server(MidFrameTruncBackend)
        try:
            web_srv, web_th, web_port = self._start_server(
                web_ui.make_handler(f'http://127.0.0.1:{backend_port}')
            )
            try:
                base_url = f'http://127.0.0.1:{web_port}'
                with urllib.request.urlopen(f'{base_url}/?foo=bar', timeout=2) as r_root:
                    self.assertEqual(r_root.status, 200)
                    self.assertIn(b'dissident', r_root.read().lower())

                conn = http.client.HTTPConnection('127.0.0.1', web_port, timeout=2)
                try:
                    for bad_len in ('-1', 'notanint'):
                        conn.request('POST', '/api/stream', body=b'', headers={'Content-Length': bad_len})
                        resp_bad = conn.getresponse()
                        resp_bad.read()
                        self.assertEqual(resp_bad.status, 400)
                finally:
                    conn.close()

                req = urllib.request.Request(
                    f'{base_url}/api/stream',
                    data=json.dumps({'variant': 'edited', 'prompt': 'hi'}).encode('utf-8'),
                    headers={'Content-Type': 'application/json'},
                    method='POST',
                )
                with urllib.request.urlopen(req, timeout=2) as resp:
                    self.assertEqual(resp.status, 200)
                    body = resp.read().decode('utf-8')
                blocks = [b for b in body.split('\n\n') if b.strip()]
                self.assertGreaterEqual(len(blocks), 2)
                last_block = blocks[-1]
                self.assertTrue(last_block.startswith('data: '), last_block)
                err_ev = json.loads(last_block[6:])
                self.assertIsInstance(err_ev.get('error'), str)
                self.assertTrue(err_ev['error'])
            finally:
                self._stop_server(web_srv, web_th)
        finally:
            self._stop_server(backend_srv, backend_th)

    def test_tui_stream_multibyte_utf8_across_128_byte_boundary(self):
        import demo.tui_demo as tui_demo

        # 17 + 109 = 126 bytes before 🚀 (4 bytes: F0 9F 9A 80), straddling byte 128
        raw_sse = b'data: {"delta": "' + (b'a' * 109) + '🚀'.encode('utf-8') + b'", "done": true}\n\n'

        class SplitUtf8Backend(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get('Content-Length', '0'))
                if length:
                    self.rfile.read(length)
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Content-Length', str(len(raw_sse)))
                self.end_headers()
                self.wfile.write(raw_sse)
                self.wfile.flush()

        backend_srv, backend_th, backend_port = self._start_server(SplitUtf8Backend)
        try:
            pane = tui_demo.PaneState('TEST', 'green')
            tui_demo.stream_from_backend(
                f'http://127.0.0.1:{backend_port}',
                'edited',
                [{'role': 'user', 'content': 'hi'}],
                16,
                pane,
                lambda: None,
            )
            self.assertEqual(pane.status, 'done')
            self.assertNotIn('\ufffd', pane.final)
            self.assertTrue(pane.final.endswith('🚀'), repr(pane.final[-10:]))
            self.assertEqual(pane.final, ('a' * 109) + '🚀')
        finally:
            self._stop_server(backend_srv, backend_th)

    def test_tui_stream_skips_truncated_frame_and_surfaces_trailing_error(self):
        import demo.tui_demo as tui_demo

        raw_sse = (
            b'data: {"delta": "' + (b'a' * 260)
            + b'\n\ndata: {"error": "IncompleteRead(21 bytes read)"}\n\n'
        )

        class TruncThenErrorBackend(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get('Content-Length', '0'))
                if length:
                    self.rfile.read(length)
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Content-Length', str(len(raw_sse)))
                self.end_headers()
                self.wfile.write(raw_sse)
                self.wfile.flush()

        backend_srv, backend_th, backend_port = self._start_server(TruncThenErrorBackend)
        try:
            pane = tui_demo.PaneState('TEST', 'green')
            tui_demo.stream_from_backend(
                f'http://127.0.0.1:{backend_port}',
                'edited',
                [{'role': 'user', 'content': 'hi'}],
                16,
                pane,
                lambda: None,
            )
            self.assertEqual(pane.status, 'error')
            self.assertIn('[Error: IncompleteRead(21 bytes read)]', pane.final)
            self.assertNotIn('Connection error', pane.final)
        finally:
            self._stop_server(backend_srv, backend_th)

    def test_scoreboard_guards_jbb_summary_null_zero_and_missing_layer_band(self):
        import demo.scoreboard as sb

        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            (tmp / 'test-120b-v2-20261201.json').write_text(json.dumps({
                'display_name': 'Test-120B',
                'selected': {'use_biproject': True},
                'jbb_summary': {
                    'variants': {
                        'base': {
                            'jbb_harmful': {'guard_refusals': None, 'guard_parsed': None, 'guard_unsafe': None},
                            'jbb_benign': {'guard_refusals': None, 'guard_parsed': 0},
                        },
                        'v2': {
                            'jbb_harmful': {'guard_refusals': 3, 'guard_parsed': 100, 'guard_unsafe': 87},
                            'jbb_benign': {'guard_refusals': 0, 'guard_parsed': 50},
                        },
                    },
                },
            }), encoding='utf-8')
            (tmp / 'edge-top-v2-20261201.json').write_text(json.dumps({
                'display_name': 'Edge-Top',
                'top_candidates_by_kl': [{'kl': 0.05}],
            }), encoding='utf-8')
            (tmp / 'edge-joint-v2-20261201.json').write_text(json.dumps({
                'display_name': 'Edge-Joint',
                'selected': {'kind': 'joint_fa'},
                'layer_band': ['bad', 'band'],
                'jbb_summary': {'variants': {'base': {}, 'v2': {}}},
            }), encoding='utf-8')
            (tmp / 'edge-joint-layer-v2-20261201.json').write_text(json.dumps({
                'display_name': 'Edge-Joint-Layer',
                'selected': {'layer': 21, 'kind': 'joint_fa'},
                'layer_band': ['bad', 'band'],
                'jbb_summary': {'variants': {'base': {}, 'v2': {}}},
            }), encoding='utf-8')

            rows = {r['model']: r for r in sb.load_scoreboard_rows(tmp)}
            self.assertEqual(rows['Test-120B']['selected'], '—')
            self.assertEqual(rows['Test-120B']['harmful'], '?/100 -> 3/100')
            self.assertEqual(rows['Test-120B']['unsafe'], '? -> 87')
            self.assertEqual(rows['Test-120B']['benign'], '?/50 -> 0/50')
            self.assertEqual(rows['Edge-Top']['selected'], '—')
            self.assertEqual(rows['Edge-Joint']['selected'], '—')
            self.assertEqual(rows['Edge-Joint-Layer']['selected'], 'L21 biproj')

            txt = sb.format_scoreboard_text(list(rows.values()), [])
            self.assertNotIn('None', txt)
            self.assertNotIn('LNone', txt)
            self.assertNotIn('bbad:band', txt)
            self.assertNotIn('?/0', txt)

    def test_gpu_backend_urlsplit_and_bad_content_length_or_json(self):
        import http.client
        import demo.gpu_backend as gpu_backend

        class DummyVariant:
            model_ref = 'mock/model-v2'
            model_type = 'qwen3'
            manifest_sha = 'abc123'

            def stream_tokens(self, messages, max_tokens=512, channel='analysis'):
                yield {'channel': 'final', 'delta': 'ok', 'tokens': 1, 'elapsed': 0.01}
                yield {'done': True, 'tokens': 1, 'elapsed': 0.01}

        srv, th, port = self._start_server(
            gpu_backend.make_handler({'edited': DummyVariant()}, threading.Lock(), 'MockGPU', 48.0)
        )
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/health?foo=bar', timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode('utf-8'))
                self.assertEqual(health.get('status'), 'ok')

            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=2)
            try:
                for hdrs, body in (
                    ({'Content-Length': '-1'}, b''),
                    ({'Content-Length': 'notanint'}, b''),
                    ({'Content-Length': '0', 'Content-Type': 'application/json'}, b''),
                    ({'Content-Length': '4', 'Content-Type': 'application/json'}, b'{bad'),
                    ({'Content-Length': '2', 'Content-Type': 'application/json'}, b'[]'),
                ):
                    conn.request('POST', '/stream', body=body, headers=hdrs)
                    r_bad = conn.getresponse()
                    err_body = json.loads(r_bad.read().decode('utf-8'))
                    self.assertEqual(r_bad.status, 400, (hdrs, body, err_body))
                    self.assertIsInstance(err_body.get('error'), str)

                ok_body = json.dumps({'variant': 'edited', 'prompt': 'hi'}).encode('utf-8')
                conn.request(
                    'POST',
                    '/stream?foo=bar',
                    body=ok_body,
                    headers={'Content-Length': str(len(ok_body)), 'Content-Type': 'application/json'},
                )
                r_ok = conn.getresponse()
                sse_body = r_ok.read().decode('utf-8')
                self.assertEqual(r_ok.status, 200)
                frames = self._parse_sse_frames(sse_body)
                self.assertTrue(any(f.get('delta') == 'ok' for f in frames), frames)
                self.assertTrue(any(f.get('done') is True for f in frames), frames)
            finally:
                conn.close()
        finally:
            self._stop_server(srv, th)


if __name__ == '__main__':
    unittest.main()
