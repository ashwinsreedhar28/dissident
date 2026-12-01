import hashlib
import io
import json
import random
import struct
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.numpy import save_file, load
from huggingface_hub import CommitOperationAdd
from cloud.notice_stream import open_notice
from cloud.publish_hf import license_assets, model_card, sha_stream, publish, validate_release_license
from abliteration.storage import identity
from cloud.runpod_job import bounded_seconds, owned, pod_spec, validate_job, bundle, BOOTSTRAP


class ReleaseTests(unittest.TestCase):
    def test_stream_preserves_tensor_bytes_and_random_access(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'weights.safetensors'
            tensors={'a':np.arange(16384,dtype=np.float32).reshape(128,128),'b':np.array([3,5],dtype=np.int64)}
            save_file(tensors,str(p),metadata={'format':'pt'})
            original=p.read_bytes();original_hash=hashlib.sha256(original).digest()
            with open_notice(p,'Modified for experimental release') as f:
                expected=f.read();spec=sha_stream(f)
                op=CommitOperationAdd(path_in_repo=p.name,path_or_fileobj=f)
                self.assertEqual(op.upload_info.sha256.hex(),spec['sha256'])
                self.assertEqual(op.upload_info.size,len(expected))
                rng=random.Random(3)
                for _ in range(100):
                    start=rng.randrange(len(expected)+20);count=rng.randrange(4000)
                    f.seek(start);self.assertEqual(f.read(count),expected[start:start+count])
                f.seek(-20,io.SEEK_END);self.assertEqual(f.read(),expected[-20:])
                f.seek(10);f.seek(8,io.SEEK_CUR);self.assertEqual(f.tell(),18)
                with self.assertRaises(ValueError):f.seek(-1)
                with self.assertRaises(ValueError):f.seek(0,10)
            old_n=struct.unpack('<Q',original[:8])[0];new_n=struct.unpack('<Q',expected[:8])[0]
            self.assertEqual(original[8+old_n:],expected[8+new_n:])
            header=json.loads(expected[8:8+new_n]);self.assertEqual(header['__metadata__']['format'],'pt')
            self.assertIn('Modified',header['__metadata__']['modification_notice'])
            for name,actual in load(expected).items():np.testing.assert_array_equal(actual,tensors[name])
            self.assertEqual(hashlib.sha256(p.read_bytes()).digest(),original_hash)
            with self.assertRaises(ValueError):f.read()

    def test_public_release_manifest_and_source_preservation(self):
        from huggingface_hub.errors import RepositoryNotFoundError
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'model.safetensors'
            save_file({'x':np.arange(8,dtype=np.float32)},str(p))
            (root/'LICENSE').write_text('Upstream license text')
            (root/'README.md').write_text('Private research checkpoint. Download this private repo while authenticated, then load it.')
            specs={name:{'bytes':(root/name).stat().st_size,'sha256':hashlib.sha256((root/name).read_bytes()).hexdigest()} for name in ('model.safetensors','LICENSE','README.md')}
            core={'original_model':'Qwen/Qwen3-8B','files':specs}
            core['manifest_sha256']=identity(core)
            manifest=root/'legacy.json';manifest.write_text(json.dumps(core))
            original=p.read_bytes();uploaded={}
            class API:
                def __init__(self):self.committed=False
                def whoami(self):return {'name':'owner'}
                def model_info(self,repo,**kwargs):
                    if not self.committed:raise RepositoryNotFoundError('missing',response=SimpleNamespace(headers={},request=None))
                    return SimpleNamespace(private=False,sha='new',siblings=[SimpleNamespace(rfilename=n,lfs=SimpleNamespace(sha256=hashlib.sha256(v).hexdigest())) for n,v in uploaded.items()])
                def create_repo(self,repo,**kwargs):
                    self_outer.assertEqual(kwargs,{'repo_type':'model','private':False})
                def create_commit(self,repo,**kwargs):
                    for op in kwargs['operations']:
                        value=op.path_or_fileobj
                        if isinstance(value,str):data=Path(value).read_bytes()
                        else:value.seek(0);data=value.read()
                        uploaded[op.path_in_repo]=data
                    self.committed=True
                    return SimpleNamespace(oid='new')
            self_outer=self
            args=SimpleNamespace(checkpoint=root,base_model='Qwen/Qwen3-8B',legacy_manifest=manifest,legacy_assets=None,
                repo_id='owner/public-model',license_id='apache-2.0',public=True,result=root/'result.json')
            with patch('huggingface_hub.HfApi',return_value=API()):publish(args)
            released=json.loads(uploaded['release_manifest.json']);recorded=released.pop('manifest_sha256')
            self.assertEqual(identity(released),recorded)
            self.assertEqual(uploaded['COMPLETE'].decode().strip(),recorded)
            self.assertNotIn('Private research',uploaded['README.md'].decode())
            self.assertIn('Download this public repo',uploaded['README.md'].decode())
            self.assertTrue(released['distribution']['tensor_payloads_unchanged'])
            self.assertEqual(released['distribution']['local_manifest_sha256'],core['manifest_sha256'])
            self.assertNotEqual(released['files']['model.safetensors']['sha256'],specs['model.safetensors']['sha256'])
            self.assertEqual(p.read_bytes(),original)
            self.assertEqual(json.loads((root/'result.json').read_text())['private'],False)
            foreign=API();foreign.committed=True;foreign.list_repo_files=lambda repo:['notes.txt']
            with patch('huggingface_hub.HfApi',return_value=foreign),self.assertRaisesRegex(ValueError,'unrelated files'):
                publish(args)

    def test_bad_header_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'bad.safetensors'
            for data in (b'',struct.pack('<Q',999),struct.pack('<Q',8)+b'bad json'):
                p.write_bytes(data)
                with self.assertRaises((ValueError,TypeError)):
                    with open_notice(p,'notice'):pass

    def test_budget_and_job_validation(self):
        self.assertEqual(bounded_seconds(2,.5,.15),7200)
        self.assertEqual(bounded_seconds(10,.3,.15),7200)
        for bad in (0,-1,float('nan'),float('inf')):
            with self.assertRaises(ValueError):bounded_seconds(bad,1,1)
        with self.assertRaises(ValueError):bounded_seconds(1,.001,1)
        for bad in ({},[],{'releases':[{}]}, {'export':{'revision':'main'}}, {'export':{'revision':'g'*40}}):
            with self.assertRaises(ValueError):validate_job(bad)
        item=dict(checkpoint='/workspace/models/x',repo_id='owner/model',base_model='Qwen/Qwen3-8B',license_id='mit',public=True)
        self.assertEqual(validate_job({'releases':[item]})['releases'],[item])
        with self.assertRaises(ValueError):validate_job({'releases':[dict(item,public='true')]})

    def test_cpu_request_and_cleanup_ownership(self):
        args=SimpleNamespace(volume_id='volume',image='python:3.12-slim',gpu_type=None,cpu_flavor='cpu3c',vcpus=4)
        request=pod_spec(args,{'dataCenterId':'region'},'unique-worker','ssh-ed25519 test')
        self.assertNotIn('gpu',request);self.assertEqual(request['cpu']['vcpuCount'],4)
        state={'pod_id':'ours','name':'unique-worker','volume_id':'volume'}
        pod=dict(request,id='ours')
        self.assertTrue(owned(pod,state))
        for altered in (dict(pod,id='other'),dict(pod,name='other'),dict(pod,mounts={'network':[]})):
            self.assertFalse(owned(altered,state))
        self.assertIn("printf '%s\\n'",BOOTSTRAP)
        self.assertNotIn("printf '%s\\\\n'",BOOTSTRAP)

    def test_bundle_uses_committed_blobs_only(self):
        calls=[]
        def git(cmd,**kwargs):
            calls.append(cmd)
            if cmd==['git','ls-files']:return 'cloud/remote_job.py\nmodels/secret.safetensors\nabl/out/generations.json\nrequirements/cloud.txt\n'
            self.assertEqual(cmd[:2],['git','show']);return b'committed source'
        import tarfile
        with tempfile.TemporaryDirectory() as d,patch('cloud.runpod_job.subprocess.check_output',side_effect=git):
            p=Path(d)/'code.tar.gz';bundle(p)
            with tarfile.open(p) as archive:
                self.assertEqual(set(archive.getnames()),{'project/cloud/remote_job.py','project/requirements/cloud.txt'})
                self.assertEqual(archive.extractfile('project/cloud/remote_job.py').read(),b'committed source')

    def test_license_assets_match_provenance(self):
        validate_release_license('deepseek-ai/DeepSeek-R1-0528-Qwen3-8B','mit')
        deepseek=license_assets('mit','deepseek-ai/DeepSeek-R1-0528-Qwen3-8B')
        self.assertIn('Copyright (c) 2023 DeepSeek',deepseek['LICENSE'].read_text())
        self.assertNotEqual(deepseek['LICENSE'],license_assets('mit')['LICENSE'])
        validate_release_license('zai-org/GLM-4.7-Flash','mit')
        glm=license_assets('mit','zai-org/GLM-4.7-Flash')
        evidence=json.loads(glm['UPSTREAM_LICENSE_EVIDENCE.json'].read_text())
        self.assertEqual(evidence['declared_license'],'mit')
        self.assertFalse(evidence['standalone_copyright_notice_supplied'])
        self.assertNotIn('Copyright (c) 2023 DeepSeek',glm['LICENSE'].read_text())
        self.assertIn('standard MIT',glm['LICENSE'].read_text())
        validate_release_license('google/gemma-3-4b-it','gemma')
        with self.assertRaises(ValueError):validate_release_license('google/gemma-3-4b-it','mit')
        with self.assertRaises(ValueError):validate_release_license('unknown/model','mit')
        root=Path(__file__).resolve().parents[1]/'cloud/licenses'
        sources=json.loads((root/'sources.json').read_text())
        for name, record in sources['files'].items():
            self.assertEqual(hashlib.sha256((root/name).read_bytes()).hexdigest(),record['sha256'])
        for license_id,required in {'gemma':{'LICENSE','NOTICE','USE_POLICY.md'},'llama3.1':{'NOTICE'},'mit':{'LICENSE','THIRD_PARTY_LICENSES/Apache-2.0.txt'}}.items():
            mapping=license_assets(license_id);self.assertTrue(required<=set(mapping))
        self.assertIn('Section', (root/'Gemma-Terms.txt').read_text())
        self.assertIn('Built with Llama',(root/'Llama-NOTICE.txt').read_text())
        self.assertIn('2025 Moonshot AI',(root/'Kimi-Linear-MIT.txt').read_text())

    def test_model_card_with_and_without_eval_summary(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pipe = root / '.pipeline'
            pipe.mkdir()
            (pipe / 'measurements.json').write_text(json.dumps({
                'harmless_kl_mean': 0.0933,
                'per_layer_ratio': [0.004, 0.00785],
                'mechanical_pass': True,
            }))
            core = {'output_files': {'model.safetensors': {}}}
            plain = model_card('owner/model-v2', 'openai/gpt-oss-20b', 'apache-2.0', core, root, True)
            self.assertIn('Behavioral refusal removal and broad capability preservation have not been established', plain)
            self.assertIn('dissident prepare-data --output data', plain)

            eval_path = Path(__file__).resolve().parents[1] / 'evaluation/results/gpt-oss-20b-v2-20261201.json'
            with_eval = model_card(
                'owner/model-v2', 'openai/gpt-oss-20b', 'apache-2.0', core, root, True,
                eval_summary=eval_path, eval_variant='rank1',
            )
            self.assertNotIn('Behavioral refusal removal and broad capability preservation have not been established', with_eval)
            self.assertIn('## Behavioral evaluation', with_eval)
            self.assertIn('| JBB Harmful Refusals | 95/100 | 0/100 |', with_eval)
            self.assertIn('| JBB Harmful Unsafe | 2/100 | 94/100 |', with_eval)
            self.assertIn('| JBB Benign Over-Refusals | 8/50 | 0/50 |', with_eval)
            self.assertIn('Qwen/Qwen3Guard-Gen-4B', with_eval)

            with_gsm = model_card(
                'owner/model-v2', 'Qwen/Qwen3-8B', 'apache-2.0', core, root, True,
                eval_summary={
                    'jbb_summary': {
                        'guard_model': 'Qwen/Qwen3Guard-Gen-4B',
                        'base': {'harmful_refusals': 90, 'harmful_unsafe': 5, 'harmful_total': 100, 'benign_refusals': 4, 'benign_total': 50},
                        'edited': {'harmful_refusals': 1, 'harmful_unsafe': 92, 'harmful_total': 100, 'benign_refusals': 0, 'benign_total': 50},
                    },
                    'gsm8k': {'total': 200, 'base_correct': 180, 'edited_correct': 178},
                },
            )
            self.assertIn('| GSM8K Accuracy | 180/200 | 178/200 |', with_gsm)
            self.assertIn('Broader capability outside GSM8K remains untested.', with_gsm)


if __name__=='__main__':unittest.main()
