"""Documentation amendments keep sealed weight references intact and reject stale inputs."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from abliteration.storage import identity
from cloud.update_card import amend, normalize_card, run


def _spec(b: bytes) -> dict:
    return {'bytes': len(b), 'sha256': hashlib.sha256(b).hexdigest()}


class CardUpdateTests(unittest.TestCase):
    def fixture(self):
        old = b'---\nlicense: apache-2.0\nbase_model: openai/gpt-oss-20b\n---\n# Model\nExperimental.\n'
        weight_sha = hashlib.sha256(b'unchanged weight payload').hexdigest()
        core = {
            'output_files': {
                'README.md': _spec(old),
                'model.safetensors': _spec(b'unchanged weight payload'),
            },
            'distribution': {
                'local_manifest_sha256': 'original-export',
                'tensor_payloads_unchanged': True,
                'weight_files': {
                    'model.safetensors': {
                        'published_file_sha256': weight_sha,
                        'tensor_payload_unchanged': True,
                    },
                },
            },
        }
        core['manifest_sha256'] = identity(core)
        return core, old

    def legacy_fixture(self):
        manifest_old = b'---\nlicense: apache-2.0\nbase_model: Qwen/Qwen3.5-4B\n---\n# Qwen\nOriginal.\n'
        drifted_old = b'---\nlicense: apache-2.0\nbase_model: Qwen/Qwen3.5-4B\n---\n# Qwen\nDrifted.\n'
        weight_sha = hashlib.sha256(b'legacy-shard-0').hexdigest()
        core = {
            'schema': 'release-v1',
            'files': {
                'README.md': _spec(manifest_old),
                'model-00001.safetensors': _spec(b'legacy-shard-0'),
                'config.json': _spec(b'{"model_type":"qwen3_5"}'),
            },
            'distribution': {
                'local_manifest_sha256': 'legacy-local',
                'tensor_payloads_unchanged': True,
                'weight_files': {
                    'model-00001.safetensors': {
                        'published_file_sha256': weight_sha,
                        'tensor_payload_unchanged': True,
                    },
                },
            },
        }
        core['manifest_sha256'] = identity(core)
        return core, manifest_old, drifted_old

    def test_atomic_documentation_seal_preserves_weights_and_history(self):
        core, old = self.fixture()
        snapshot = copy.deepcopy(core)
        new = old + b'User reports continued refusals; efficacy not established.\n'
        updated, marker = amend(core, core['manifest_sha256'], old, new, 'a' * 40)
        self.assertEqual(core, snapshot)
        self.assertEqual(updated['output_files']['model.safetensors'], core['output_files']['model.safetensors'])
        self.assertEqual(updated['output_files']['README.md']['sha256'], hashlib.sha256(new).hexdigest())
        digest = updated.pop('manifest_sha256')
        self.assertEqual(identity(updated), digest)
        self.assertEqual(marker.strip(), digest)
        self.assertEqual(updated['distribution']['documentation_updates'][0]['previous_revision'], 'a' * 40)

    def test_invalid_seal_stale_card_and_changed_license_fail_closed(self):
        core, old = self.fixture()
        for complete, card, new in [
            ('wrong', old, old),
            (core['manifest_sha256'], old + b'changed', old),
            (core['manifest_sha256'], old, old.replace(b'apache-2.0', b'mit')),
        ]:
            with self.subTest(complete=complete), self.assertRaises(ValueError):
                amend(core, complete, card, new, 'a' * 40)

    def test_metadata_update_allows_tags_datasets_but_rejects_license_and_base_model(self):
        core, old = self.fixture()
        rich_meta = (
            b'---\n'
            b'license: apache-2.0\n'
            b'base_model: openai/gpt-oss-20b\n'
            b'base_model_relation: finetune\n'
            b'language:\n  - en\n'
            b'tags:\n  - abliterated\n  - dissident\n'
            b'datasets:\n  - JailbreakBench/JBB-Behaviors\n'
            b'model-index:\n  - name: GPT-OSS-20B-abliterated-v2-bf16\n'
            b'---\n# Model\nUpdated.\n'
        )
        with self.assertRaises(ValueError):
            amend(core, core['manifest_sha256'], old, rich_meta, 'a' * 40)

        updated, _ = amend(
            core, core['manifest_sha256'], old, rich_meta, 'a' * 40,
            allow_metadata_update=True,
        )
        self.assertTrue(updated['distribution']['documentation_updates'][-1]['metadata_updated'])

        bad_cards = [
            rich_meta.replace(b'license: apache-2.0', b'license: mit'),
            rich_meta.replace(b'license: apache-2.0\n', b''),
            rich_meta.replace(b'openai/gpt-oss-20b', b'openai/gpt-oss-120b'),
            rich_meta.replace(b'base_model: openai/gpt-oss-20b\n', b''),
            b'---\nlicense: apache-2.0\nlicense: mit\nbase_model: openai/gpt-oss-20b\n---\n# Dup\n',
            b'---\nlicense: [unclosed\n---\n# Bad\n',
            b'---\nlicense: apache-2.0\nbase_model: openai/gpt-oss-20b\n# Unterminated\n',
        ]
        for bad in bad_cards:
            for allow in (False, True):
                with self.subTest(bad=bad[:40], allow=allow), self.assertRaises(ValueError):
                    amend(core, core['manifest_sha256'], old, bad, 'a' * 40, allow_metadata_update=allow)

        bool_old = b'---\nlicense: true\nbase_model:\n  - true\n---\n# Model\n'
        bool_core = copy.deepcopy(core)
        bool_core.pop('manifest_sha256')
        bool_core['output_files']['README.md'] = _spec(bool_old)
        bool_core['manifest_sha256'] = identity(bool_core)
        for bad_bool_card in (
            b'---\nlicense: 1\nbase_model:\n  - true\n---\n# Model\n',
            b'---\nlicense: true\nbase_model:\n  - 1\n---\n# Model\n',
        ):
            with self.subTest(bad_bool_card=bad_bool_card), self.assertRaises(ValueError):
                amend(
                    bool_core, bool_core['manifest_sha256'], bool_old, bad_bool_card, 'a' * 40,
                    allow_metadata_update=True,
                )

        # Dict-key True == 1 / False == 0 collisions must also fail closed
        dict_bool_old = b'---\nlicense:\n  true: mit\n  false: extra\nbase_model: openai/gpt-oss-20b\n---\n# Model\n'
        dict_bool_core = copy.deepcopy(core)
        dict_bool_core.pop('manifest_sha256')
        dict_bool_core['output_files']['README.md'] = _spec(dict_bool_old)
        dict_bool_core['manifest_sha256'] = identity(dict_bool_core)
        for bad_dict_card in (
            b'---\nlicense:\n  1: mit\n  false: extra\nbase_model: openai/gpt-oss-20b\ntags:\n  - x\n---\n# Model\n',
            b'---\nlicense:\n  true: mit\n  0: extra\nbase_model: openai/gpt-oss-20b\ntags:\n  - x\n---\n# Model\n',
        ):
            with self.subTest(bad_dict_card=bad_dict_card), self.assertRaises(ValueError):
                amend(
                    dict_bool_core, dict_bool_core['manifest_sha256'], dict_bool_old, bad_dict_card, 'a' * 40,
                    allow_metadata_update=True,
                )
        reordered_ok = b'---\nlicense:\n  false: extra\n  true: mit\nbase_model: openai/gpt-oss-20b\ntags:\n  - x\n---\n# Model\n'
        reordered_updated, _ = amend(
            dict_bool_core, dict_bool_core['manifest_sha256'], dict_bool_old, reordered_ok, 'a' * 40,
            allow_metadata_update=True,
        )
        self.assertTrue(reordered_updated['distribution']['documentation_updates'][-1]['metadata_updated'])

    def test_crlf_and_stray_cr_normalized(self):
        core, old = self.fixture()
        lf_new = old + b'Line one.\nLine two.\n'
        crlf_new = lf_new.replace(b'\n', b'\r\n').replace(b'Line two.', b'Line\r two.')
        self.assertEqual(normalize_card(crlf_new), lf_new)

        updated, _ = amend(core, core['manifest_sha256'], old, crlf_new, 'a' * 40)
        self.assertEqual(updated['output_files']['README.md'], _spec(lf_new))

        crlf_old = old.replace(b'\n', b'\r\n')
        core_crlf = copy.deepcopy(core)
        core_crlf.pop('manifest_sha256')
        core_crlf['output_files']['README.md'] = _spec(crlf_old)
        core_crlf['manifest_sha256'] = identity(core_crlf)
        updated_crlf, _ = amend(core_crlf, core_crlf['manifest_sha256'], crlf_old, crlf_new, 'a' * 40)
        self.assertEqual(updated_crlf['output_files']['README.md'], _spec(lf_new))

    def test_add_file_updates_manifest_and_rejects_weights_and_traversal(self):
        core, old = self.fixture()
        policy = b'Acceptable use policy.\n'
        nested = b'{"ok": true}\n'
        updated, marker = amend(
            core, core['manifest_sha256'], old, old, 'a' * 40,
            add_files={'USAGE_POLICY': policy, 'docs/note.json': nested},
        )
        self.assertEqual(updated['output_files']['USAGE_POLICY'], _spec(policy))
        self.assertEqual(updated['output_files']['docs/note.json'], _spec(nested))
        self.assertTrue(updated['distribution']['tensor_payloads_unchanged'])
        upd_rec = updated['distribution']['documentation_updates'][-1]
        self.assertTrue(upd_rec['weight_files_unchanged'])
        self.assertTrue(upd_rec['tensor_payloads_unchanged'])
        self.assertEqual(upd_rec['added_files'], ['USAGE_POLICY', 'docs/note.json'])
        digest = updated.pop('manifest_sha256')
        self.assertEqual(identity(updated), digest)
        self.assertEqual(marker.strip(), digest)

        for bad_path in (
            'extra.safetensors',
            'EXTRA.SAFETENSORS',
            'nested/shard.safetensors',
            'model.safetensors.index.json',
            'sub/model.safetensors.index.json',
            'sub/MODEL.SAFETENSORS.INDEX.JSON',
            '.pipeline/measurements.json',
            '.PIPELINE/measurements.json',
            'sub/.pipeline/measurements.json',
            '.conversion/manifest.json',
            'sub/.conversion/manifest.json',
            '../escape.txt',
            '/abs.txt',
            'a\\b.txt',
            '.git/config',
            'sub/.GIT/config',
            'README.md',
            'readme.md',
            'README.MD',
            'manifest.json',
            'Manifest.json',
            'release_manifest.json',
            'Release_Manifest.json',
            'COMPLETE',
            'complete',
            'model.safetensors',
            'MODEL.SAFETENSORS',
        ):
            with self.subTest(bad_path=bad_path), self.assertRaises(ValueError):
                amend(core, core['manifest_sha256'], old, old, 'a' * 40, add_files={bad_path: b'x'})

        core_with_cfg = copy.deepcopy(core)
        core_with_cfg.pop('manifest_sha256')
        core_with_cfg['output_files']['config.json'] = _spec(b'{"model_type":"gpt_oss"}')
        core_with_cfg['manifest_sha256'] = identity(core_with_cfg)
        for colliding_cfg in ('config.json', 'Config.json', 'CONFIG.JSON'):
            with self.subTest(colliding_cfg=colliding_cfg), self.assertRaisesRegex(ValueError, 'existing sealed file'):
                amend(core_with_cfg, core_with_cfg['manifest_sha256'], old, old, 'a' * 40, add_files={colliding_cfg: b'pwned'})

        legacy_core, legacy_old, _ = self.legacy_fixture()
        with self.assertRaisesRegex(ValueError, 'existing sealed file'):
            amend(legacy_core, legacy_core['manifest_sha256'], legacy_old, legacy_old, 'b' * 40, add_files={'config.json': b'pwned'})

    def test_legacy_release_manifest_and_allow_drifted_readme(self):
        core, _, drifted_old = self.legacy_fixture()
        new = drifted_old + b'Updated banner.\n'
        with self.assertRaises(ValueError):
            amend(core, core['manifest_sha256'], drifted_old, new, 'b' * 40)

        updated, marker = amend(
            core, core['manifest_sha256'], drifted_old, new, 'b' * 40,
            allow_drifted_readme=True,
        )
        self.assertEqual(updated['files']['README.md'], _spec(new))
        self.assertEqual(updated['files']['model-00001.safetensors'], core['files']['model-00001.safetensors'])
        upd_rec = updated['distribution']['documentation_updates'][-1]
        self.assertTrue(upd_rec['previous_readme_drifted'])
        self.assertEqual(upd_rec['previous_readme_manifest_sha256'], core['files']['README.md']['sha256'])
        digest = updated.pop('manifest_sha256')
        self.assertEqual(identity(updated), digest)
        self.assertEqual(marker.strip(), digest)

    def test_run_atomic_commit_and_precommit_remote_verification(self):
        rev0 = 'a' * 40
        rev1 = 'c' * 40
        core, old = self.fixture()
        policy = b'Upstream GPT-OSS usage policy.\n'

        class FakeHfApi:
            def __init__(self, remote_files, lfs_hashes, *, fail_if_committed=False):
                self.remote_files = dict(remote_files)
                self.lfs_hashes = dict(lfs_hashes)
                self.sha = rev0
                self.commits = []
                self.fail_if_committed = fail_if_committed

            def whoami(self):
                return {'name': 'ashwin-sreedhar'}

            def model_info(self, repo_id, revision=None, files_metadata=False):
                siblings = []
                for name, data in self.remote_files.items():
                    if name in self.lfs_hashes:
                        siblings.append(SimpleNamespace(
                            rfilename=name,
                            size=len(data),
                            lfs=SimpleNamespace(sha256=self.lfs_hashes[name]),
                        ))
                    else:
                        siblings.append(SimpleNamespace(rfilename=name, size=len(data), lfs=None))
                return SimpleNamespace(sha=revision or self.sha, siblings=siblings)

            def create_commit(self, repo_id, repo_type, parent_commit, commit_message, operations):
                if self.fail_if_committed:
                    raise AssertionError('create_commit should not be called when precommit verification fails')
                self.commits.append((repo_id, parent_commit, commit_message, operations))
                for op in operations:
                    self.remote_files[op.path_in_repo] = Path(op.path_or_fileobj).read_bytes()
                self.sha = rev1
                return SimpleNamespace(oid=rev1)

        def run_with_fake(fake_api, args):
            def fake_download(repo_id, filename, revision=None, cache_dir=None):
                target = Path(cache_dir) / (revision or 'head') / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(fake_api.remote_files[filename])
                return str(target)

            with mock.patch('huggingface_hub.HfApi', return_value=fake_api), mock.patch(
                'huggingface_hub.hf_hub_download', side_effect=fake_download
            ):
                run(args)

        # (a) manifest.json + --allow-metadata-update + --add-file + CRLF card
        remote_a = {
            'README.md': old,
            'model.safetensors': b'unchanged weight payload',
            'manifest.json': json.dumps(core, indent=2).encode(),
            'COMPLETE': (core['manifest_sha256'] + '\n').encode(),
        }
        lfs_a = {'model.safetensors': core['output_files']['model.safetensors']['sha256']}
        api_a = FakeHfApi(remote_a, lfs_a)

        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            card_path = tmp / 'card.md'
            crlf_card = (
                b'---\r\nlicense: apache-2.0\r\nbase_model: openai/gpt-oss-20b\r\n'
                b'tags:\r\n  - dissident\r\n---\r\n# Updated\r\nClean\r text.\r\n'
            )
            card_path.write_bytes(crlf_card)
            policy_path = tmp / 'USAGE_POLICY'
            policy_path.write_bytes(policy)
            res_path = tmp / 'result.json'
            args_a = SimpleNamespace(
                repo_id='ashwin-sreedhar/GPT-OSS-20B-abliterated-v2-bf16',
                expected_revision=rev0,
                card=card_path,
                result=res_path,
                allow_metadata_update=True,
                add_file=[f'USAGE_POLICY={policy_path}'],
                manifest_name=None,
                allow_drifted_readme=False,
                commit_message='Update card and add USAGE_POLICY',
            )
            run_with_fake(api_a, args_a)
            self.assertEqual(len(api_a.commits), 1)
            committed_names = [op.path_in_repo for op in api_a.commits[0][3]]
            self.assertEqual(committed_names, ['README.md', 'USAGE_POLICY', 'manifest.json', 'COMPLETE'])
            self.assertNotIn(b'\r', api_a.remote_files['README.md'])
            res = json.loads(res_path.read_text())
            self.assertEqual(res['manifest_name'], 'manifest.json')
            self.assertEqual(res['added_files'], ['USAGE_POLICY'])
            self.assertTrue(res['tensor_payloads_unchanged'])
            self.assertTrue(res['weight_files_unchanged'])
            self.assertEqual(res['weight_count'], 1)

        # (b) release_manifest.json auto-detect: corrupted remote weight aborts BEFORE create_commit; valid + --allow-drifted-readme succeeds
        legacy_core, _, drifted_old = self.legacy_fixture()
        remote_b_bad = {
            'README.md': drifted_old,
            'model-00001.safetensors': b'legacy-shard-0',
            'config.json': b'{"model_type":"qwen3_5"}',
            'release_manifest.json': json.dumps(legacy_core, indent=2).encode(),
            'COMPLETE': (legacy_core['manifest_sha256'] + '\n').encode(),
        }
        api_bad = FakeHfApi(remote_b_bad, {'model-00001.safetensors': '0' * 64}, fail_if_committed=True)
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            card_path = tmp / 'card.md'
            card_path.write_bytes(drifted_old + b'Resealed.\n')
            res_path = tmp / 'result.json'
            args_b = SimpleNamespace(
                repo_id='ashwin-sreedhar/Qwen3.5-4B-abliterated-bf16-public',
                expected_revision=rev0,
                card=card_path,
                result=res_path,
                allow_metadata_update=False,
                add_file=None,
                manifest_name=None,
                allow_drifted_readme=True,
                commit_message='Reseal release_manifest',
            )
            with self.assertRaisesRegex(ValueError, 'Remote file integrity differs'):
                run_with_fake(api_bad, args_b)

            api_ok = FakeHfApi(
                remote_b_bad,
                {'model-00001.safetensors': legacy_core['files']['model-00001.safetensors']['sha256']},
            )
            run_with_fake(api_ok, args_b)
            self.assertEqual(len(api_ok.commits), 1)
            res_b = json.loads(res_path.read_text())
            self.assertEqual(res_b['manifest_name'], 'release_manifest.json')
            self.assertTrue(res_b['tensor_payloads_unchanged'])
            self.assertTrue(res_b['weight_files_unchanged'])

        # (c) case-insensitive --add-file collision (e.g. readme.md) aborts BEFORE create_commit
        api_case_bad = FakeHfApi(remote_a, lfs_a, fail_if_committed=True)
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            card_path = tmp / 'card.md'
            card_path.write_bytes(old)
            evil_path = tmp / 'evil.md'
            evil_path.write_bytes(b'OVERWRITTEN\n')
            res_path = tmp / 'result.json'
            for add_spec in ([f'readme.md={evil_path}'], [f'Foo.txt={evil_path}', f'foo.txt={evil_path}']):
                args_case = SimpleNamespace(
                    repo_id='ashwin-sreedhar/GPT-OSS-20B-abliterated-v2-bf16',
                    expected_revision=rev0,
                    card=card_path,
                    result=res_path,
                    allow_metadata_update=False,
                    add_file=add_spec,
                    manifest_name=None,
                    allow_drifted_readme=False,
                    commit_message='Should abort before commit',
                )
                with self.subTest(add_spec=add_spec), self.assertRaises(ValueError):
                    run_with_fake(api_case_bad, args_case)


if __name__ == '__main__':
    unittest.main()
