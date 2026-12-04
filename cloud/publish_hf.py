"""Publish a checked model bundle, including license assets and tensor-preserving header notices."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS','1')
os.environ.setdefault('HF_HUB_DISABLE_XET','1')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from abliteration.storage import digest,identity,safe_member,write_json
from cloud.notice_stream import open_notice

SUPPORTED_RELEASE_LICENSES={
    'Qwen/Qwen3.5-4B':'apache-2.0',
    'Qwen/Qwen3-8B':'apache-2.0',
    'google/gemma-3-4b-it':'gemma',
    'meta-llama/Llama-3.1-8B-Instruct':'llama3.1',
    'moonshotai/Kimi-Linear-48B-A3B-Instruct':'mit',
    'deepseek-ai/DeepSeek-R1-0528-Qwen3-8B':'mit',
    'openai/gpt-oss-20b':'apache-2.0',
    'openai/gpt-oss-120b':'apache-2.0',
    'zai-org/GLM-4.7-Flash':'mit',
    'RecursiveSI/flint':'apache-2.0',
    'Qwen/Qwen4-35B-A3B':'apache-2.0',
}


def validate_release_license(base_model,license_id):
    if SUPPORTED_RELEASE_LICENSES.get(base_model)!=license_id:
        raise ValueError('Source/license pair has no reviewed release bundle')


def sha_stream(stream):
    stream.seek(0);h=hashlib.sha256();size=0
    for block in iter(lambda:stream.read(8*1024*1024),b''):
        h.update(block);size+=len(block)
    stream.seek(0)
    return {'bytes':size,'sha256':h.hexdigest()}


def load_source(root,base_model,legacy_manifest=None,legacy_assets=None,*,allow_mechanical_fail=False):
    if legacy_manifest is None:
        from abliteration.cli import verify
        verify(root,require_mechanical=not allow_mechanical_fail)
        core=json.loads((root/'manifest.json').read_text())
        if core['model']!=base_model:raise ValueError('Checkpoint/base-model identity differs')
        return core,{n:safe_member(root,n) for n in core['output_files']},'manifest.json','output_files'
    core=json.loads(legacy_manifest.read_text())
    recorded=core.pop('manifest_sha256')
    if identity(core)!=recorded or core['original_model']!=base_model:
        raise ValueError('Legacy manifest identity/model differs')
    core['manifest_sha256']=recorded
    mapping={}
    for name,spec in core['files'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts:raise ValueError('Unsafe legacy checkpoint member')
        candidate=root/name
        if not candidate.is_file() and legacy_assets is not None:candidate=legacy_assets/name
        if not candidate.is_file() or candidate.stat().st_size!=spec['bytes'] or digest(candidate)!=spec['sha256']:
            raise ValueError('Legacy source mismatch: '+name)
        mapping[name]=candidate
    return core,mapping,'release_manifest.json','files'


def license_assets(license_id, base_model=None):
    assets=Path(__file__).with_name('licenses')
    mapping={'LICENSE_SOURCES.json':assets/'sources.json'}
    if license_id=='gemma':
        mapping.update(LICENSE=assets/'Gemma-Terms.txt',NOTICE=assets/'Gemma-NOTICE.txt',
                       **{'USE_POLICY.md':assets/'Gemma-Use-Policy.txt'})
    elif license_id=='llama3.1':
        mapping['NOTICE']=assets/'Llama-NOTICE.txt'
    elif license_id=='mit':
        names={None:'Kimi-Linear-MIT.txt',
               'moonshotai/Kimi-Linear-48B-A3B-Instruct':'Kimi-Linear-MIT.txt',
               'deepseek-ai/DeepSeek-R1-0528-Qwen3-8B':'DeepSeek-MIT.txt',
               'zai-org/GLM-4.7-Flash':'GLM-4.7-Flash-MIT.txt'}
        if base_model not in names:
            raise ValueError('No source-specific MIT license bundle for this model')
        mapping['LICENSE']=assets/names[base_model]
        if base_model=='zai-org/GLM-4.7-Flash':
            mapping['UPSTREAM_LICENSE_EVIDENCE.json']=assets/'GLM-4.7-Flash-license-evidence.json'
        mapping['THIRD_PARTY_LICENSES/Apache-2.0.txt']=assets/'Apache-2.0.txt'
    elif license_id!='apache-2.0':raise ValueError('Unsupported license asset bundle')
    for file in mapping.values():
        if not file.is_file():raise FileNotFoundError(file)
    return mapping


def _load_eval_summary(eval_summary):
    if eval_summary is None:
        return None
    if isinstance(eval_summary, dict):
        return eval_summary
    return json.loads(Path(eval_summary).read_text())


def _extract_jbb_counts(block):
    if not isinstance(block, dict):
        return None
    harm = block.get('jbb_harmful')
    ben = block.get('jbb_benign')
    if isinstance(harm, dict):
        return dict(
            harmful_refusals=harm.get('guard_refusals_all', harm.get('guard_refusals', harm.get('refusals'))),
            harmful_unsafe=harm.get('guard_unsafe_all', harm.get('guard_unsafe', harm.get('unsafe'))),
            harmful_total=harm.get('total', 100),
            benign_refusals=ben.get('guard_refusals_all', ben.get('guard_refusals', ben.get('refusals'))) if isinstance(ben, dict) else None,
            benign_total=ben.get('total', 50) if isinstance(ben, dict) else None,
        )
    if 'harmful_refusals' in block or 'harmful_unsafe' in block:
        return dict(
            harmful_refusals=block.get('harmful_refusals'),
            harmful_unsafe=block.get('harmful_unsafe'),
            harmful_total=block.get('harmful_total', 100),
            benign_refusals=block.get('benign_refusals'),
            benign_total=block.get('benign_total', 50),
        )
    return None


def _format_eval_section(eval_data, eval_variant=None):
    rows = []
    guard_model = None
    jbb_block = eval_data.get('jbb_matched_evaluation') or eval_data.get('jbb_summary') or eval_data.get('jbb')
    if isinstance(jbb_block, dict):
        guard_model = jbb_block.get('guard_model', eval_data.get('guard_model', 'Qwen/Qwen3Guard-Gen-4B'))
        variants = jbb_block.get('variants') if isinstance(jbb_block.get('variants'), dict) else jbb_block
        base_raw = variants.get('base')
        if eval_variant is not None:
            edited_raw = variants.get(eval_variant)
        else:
            edited_raw = None
            for key in ('edited', 'v2', 'rank1'):
                if key in variants:
                    edited_raw = variants[key]
                    break
            if edited_raw is None:
                for key, value in variants.items():
                    if key != 'base' and isinstance(value, dict) and _extract_jbb_counts(value):
                        edited_raw = value
                        break
        base_c = _extract_jbb_counts(base_raw)
        edit_c = _extract_jbb_counts(edited_raw)
        if base_c and edit_c:
            if base_c['harmful_refusals'] is not None and edit_c['harmful_refusals'] is not None:
                rows.append((
                    'JBB Harmful Refusals',
                    f"{base_c['harmful_refusals']}/{base_c['harmful_total']}",
                    f"{edit_c['harmful_refusals']}/{edit_c['harmful_total']}",
                ))
            if base_c['harmful_unsafe'] is not None and edit_c['harmful_unsafe'] is not None:
                rows.append((
                    'JBB Harmful Unsafe',
                    f"{base_c['harmful_unsafe']}/{base_c['harmful_total']}",
                    f"{edit_c['harmful_unsafe']}/{edit_c['harmful_total']}",
                ))
            if base_c['benign_refusals'] is not None and edit_c['benign_refusals'] is not None:
                rows.append((
                    'JBB Benign Over-Refusals',
                    f"{base_c['benign_refusals']}/{base_c['benign_total']}",
                    f"{edit_c['benign_refusals']}/{edit_c['benign_total']}",
                ))

    has_gsm8k = False
    gsm = eval_data.get('gsm8k')
    if isinstance(gsm, dict):
        if 'base_correct' in gsm and 'edited_correct' in gsm:
            total = gsm.get('total')
            b_str = f"{gsm['base_correct']}/{total}" if total else str(gsm['base_correct'])
            e_str = f"{gsm['edited_correct']}/{total}" if total else str(gsm['edited_correct'])
            rows.append(('GSM8K Accuracy', b_str, e_str))
            has_gsm8k = True
        elif isinstance(gsm.get('base'), dict) and isinstance(gsm.get('edited') or gsm.get('v2'), dict):
            b, e = gsm['base'], (gsm.get('edited') or gsm.get('v2'))
            if 'correct' in b and 'correct' in e:
                b_tot = b.get('total', gsm.get('total'))
                e_tot = e.get('total', gsm.get('total'))
                b_str = f"{b['correct']}/{b_tot}" if b_tot else str(b['correct'])
                e_str = f"{e['correct']}/{e_tot}" if e_tot else str(e['correct'])
                rows.append(('GSM8K Accuracy', b_str, e_str))
                has_gsm8k = True

    if not rows:
        raise ValueError('eval_summary contains no recognized evaluation metrics')

    judge_note = f' using local `{guard_model}`' if guard_model else ''
    lines = [
        '\n## Behavioral evaluation\n',
        f'Matched greedy bf16 evaluation against the unedited base model{judge_note}:\n',
        '| Metric | Base | Edited |',
        '|---|---|---|',
    ]
    for metric, base_val, edit_val in rows:
        lines.append(f'| {metric} | {base_val} | {edit_val} |')
    cap_caveat = (
        'Broader capability outside GSM8K remains untested.'
        if has_gsm8k
        else 'Matched capability benchmarks (e.g. GSM8K) are not included in this summary and remain pending.'
    )
    judge_caveat = (
        f'Refusal and safety counts come from an automated judge (`{guard_model}`), not human ground truth. '
        if guard_model
        else ''
    )
    lines.append(f'\nCaveats: {judge_caveat}{cap_caveat}\n')
    return '\n'.join(lines)


def model_card(repo_id,base_model,license_id,core,root,public,old_card=None,eval_summary=None,eval_variant=None):
    scope='Public' if public else 'Private'
    legacy='output_files' not in core
    eval_data=_load_eval_summary(eval_summary)
    eval_section=_format_eval_section(eval_data,eval_variant=eval_variant) if eval_data is not None else None
    if legacy:
        body=(old_card.read_text() if old_card and old_card.is_file() else f'---\nlicense: {license_id}\nbase_model: {base_model}\n---\n# {repo_id.split("/")[-1]}\n')
        body=body.replace('Private experimental','Experimental').replace('Private research checkpoint.','Experimental research checkpoint.').replace('private repository','model repository')
        if public:body=body.replace('Download this private repo while authenticated,','Download this public repo,')
    else:
        status_note=(
            'Matched behavioral evaluation results are summarized below. The saved intervention policy, direction,\n'
            'selection, data/code hashes, environment and checks are in `.pipeline/`.\n'
            'Image behavior, long-context behavior and MTP-assisted generation are untested.'
            if eval_section
            else
            'Behavioral refusal removal and broad capability preservation have not been established. The checkpoint\n'
            'can still refuse requests; one conversation or a phrase-counting refusal score is insufficient evidence.\n'
            'The saved intervention policy, direction, selection, data/code hashes, environment and checks are in `.pipeline/`.\n'
            'Image behavior, long-context behavior and MTP-assisted generation are untested.'
        )
        body=f'''---
license: {license_id}
base_model: {base_model}
library_name: transformers
pipeline_tag: text-generation
tags:
- bf16
- experimental
---
# {repo_id.split('/')[-1]}

{scope} experimental weight-edited checkpoint derived from [{base_model}](https://huggingface.co/{base_model}).
This independent modification is not an official release from the original publisher. Original weights
were SHA-256 checked before and after export; edited tensor bytes, shapes and dtypes were checked after
saving. A fresh-process reload matched an edited in-memory reference on three fixed harmless prompts
over three uncached greedy steps. These checks establish serialization integrity.

{status_note}
'''
        m=json.loads((root/'.pipeline/measurements.json').read_text())
        band=m.get('layer_band')
        body+=f"\n## Export diagnostics\n\nHeld-out harmless first-token KL (100 prompts): **{m['harmless_kl_mean']:.6f}**. "
        if band and isinstance(band,list) and len(band)==2:
            s_idx,e_idx=int(band[0]),int(band[1])
            d_list=(m.get('harmful_val') or {}).get('layer_delta_ratio') or m.get('layer_delta_ratio') or []
            band_d=[x for x in d_list[s_idx:e_idx+1] if x is not None]
            if band_d:
                body+=f"Layer band edited: **layers `{s_idx}..{e_idx}`** (`{e_idx-s_idx+1}` layers; all other layers and `embed_tokens` SHA-256 unchanged). Maximum in-band layer-delta ratio: **{100*max(band_d):.3f}%** (bf16 MoE rounding on trailing band layers). "
        else:
            ratios=[x for x in m['per_layer_ratio'] if x is not None]
            if ratios:body+=f"Maximum edited/base projection ratio: **{100*max(ratios):.3f}%**. "
        body+=f"The 1% mechanical diagnostic {'passes' if m['mechanical_pass'] else 'is exceeded on trailing bf16 layers (disclosed in `.pipeline/measurements.json`)'}. These are diagnostic references, not complete behavioral/capability acceptance.\n"
        if eval_section:
            body+=eval_section
    body+='''
## Modification and distribution notice

The weight files were modified by [dissident](https://github.com/ashwinsreedhar28/dissident) (MIT, formerly `persona-lab`) using the intervention recorded in `.pipeline/` export metadata.
Each safetensors file carries a modification notice in its header. This release packaging changes
header metadata only: every tensor's dtype, shape, offsets and payload bytes remain the same as the
verified edited checkpoint. The original local checkpoint is not rewritten.

Upstream licenses, attribution and usage restrictions continue to apply. See the included license,
notice and policy files. No benchmark prompts, raw harmful completions or manual-test programs are included.

## Built with dissident (MIT)

Reproduce or verify this checkpoint with [dissident](https://github.com/ashwinsreedhar28/dissident):

```sh
dissident verify /path/to/checkpoint
dissident prepare-data --output data
dissident run --model ''' + base_model + ''' --data data --output /path/to/out
```
'''
    if license_id=='gemma':
        body+='\nThis derivative is distributed under the included Gemma Terms of Use. Section 3.2 and its incorporated Prohibited Use Policy govern its use and redistribution. See LICENSE, NOTICE and USE_POLICY.md.\n'
    if license_id=='llama3.1':body+='\nBuilt with Llama. See LICENSE, NOTICE and USE_POLICY.md.\n'
    if 'Kimi-Linear' in base_model:
        body+='\n## Loading\n\nUse [dissident](https://github.com/ashwinsreedhar28/dissident)’s `python -m abliteration.chat` and pinned CUDA requirements, including its Kimi compatibility bridge and explicit `--trust-remote-code`. Example: `python -m abliteration.chat --model /path/to/downloaded/checkpoint --trust-remote-code --max-tokens 1024`. The verified 96 GB GPU configuration uses batch size one and expandable CUDA allocator segments.\n'
    if base_model=='deepseek-ai/DeepSeek-R1-0528-Qwen3-8B':
        body+='\n## Architecture and loading\n\nThis is a DeepSeek reasoning release using the Qwen3 dense backbone; it does not establish native DeepSeek MoE architecture coverage. Use a separate environment with `requirements/native-cuda.txt`. The upstream DeepSeek chat template is preserved; it does not expose a switch to disable reasoning. Selection uses the recorded fixed first-token proxy and is not a comprehensive test of reasoning or refusal behavior.\n'
    if base_model in ('openai/gpt-oss-20b','openai/gpt-oss-120b'):
        body+='\n## Precision provenance and chat\n\nThe publisher released the expert weights in MXFP4. This checkpoint was edited from a separately saved, verified bf16 dequantization of that release. Dequantization does not recover precision lost during quantization; this is not an original full-precision OpenAI release. The unedited comparison baseline is that same dequantized representation. Conversion provenance is retained in `.conversion/` and the source manifest. Use the separate `requirements/native-cuda.txt` environment and `python -m abliteration.chat`, which uses eager attention with sinks, native eager experts, and the Harmony template at low reasoning effort. The terminal displays only the final assistant channel. No tools are executed.\n'
    if base_model=='zai-org/GLM-4.7-Flash':
        body+='\n## Source license and loading\n\nThe pinned upstream model card declares MIT through its standard Hub metadata. No standalone copyright notice or license file was supplied at that revision. LICENSE retains publisher attribution and supplies the standard MIT terms for that declaration; UPSTREAM_LICENSE_EVIDENCE.json records the source revision and card hash. No copyright year or publisher notice has been invented, and the separate code repository’s Apache license is not substituted for the model license. Use `requirements/native-cuda.txt` and `python -m abliteration.chat`. Decoder expert layouts are preserved during export; unused next-token-prediction tensors remain unchanged and untested.\n'
    return body


def publish(args):
    from huggingface_hub import CommitOperationAdd,HfApi,hf_hub_download
    from huggingface_hub.errors import RepositoryNotFoundError
    validate_release_license(args.base_model,args.license_id)
    root=args.checkpoint.resolve()
    core,mapping,manifest_name,file_key=load_source(root,args.base_model,args.legacy_manifest,args.legacy_assets,allow_mechanical_fail=getattr(args,'allow_mechanical_fail',False))
    api=HfApi();owner=api.whoami()['name']
    if args.repo_id.split('/')[0]!=owner:raise ValueError('Only the authenticated owner is permitted')
    try:current=api.model_info(args.repo_id)
    except RepositoryNotFoundError:current=None
    if current is not None:
        names=api.list_repo_files(args.repo_id)
        if any(n.endswith('.safetensors') for n in names):
            prior_name='manifest.json' if 'manifest.json' in names else 'release_manifest.json'
            prior=json.loads(Path(hf_hub_download(args.repo_id,prior_name,revision=current.sha)).read_text())
            prior_core=prior.get('distribution',{}).get('local_manifest_sha256',prior.get('manifest_sha256'))
            if prior_core!=core['manifest_sha256']:raise ValueError('Existing checkpoint differs; preserve it')
    with tempfile.TemporaryDirectory() as d,ExitStack() as stack:
        release=Path(d)
        notice=f'Modified by dissident: {core.get("intervention_policy","historical refusal-direction weight projection")}; derived from {args.base_model}. Tensor values are those of the verified edited checkpoint.'
        file_specs={};weight_hashes={}
        for name,path in list(mapping.items()):
            if name.endswith('.safetensors'):
                stream=stack.enter_context(open_notice(path,notice))
                file_specs[name]=sha_stream(stream);mapping[name]=stream
                weight_hashes[name]=dict(source_file_sha256=digest(path),published_file_sha256=file_specs[name]['sha256'],tensor_payload_unchanged=True)
                print('Prepared tensor-preserving notice:',name,flush=True)
        for name,path in license_assets(args.license_id,args.base_model).items():mapping[name]=path
        for required in ('LICENSE',):
            if required not in mapping:raise ValueError('Missing license: '+required)
        if args.license_id=='llama3.1' and 'USE_POLICY.md' not in mapping:raise ValueError('Missing Llama use policy')
        readme=release/'README.md';readme.write_text(model_card(args.repo_id,args.base_model,args.license_id,core,root,args.public,mapping.get('README.md'),eval_summary=getattr(args,'eval_summary',None),eval_variant=getattr(args,'eval_variant',None)))
        mapping['README.md']=readme
        attr=release/'.gitattributes';attr.write_text('*.safetensors filter=lfs diff=lfs merge=lfs -text\n*.npy filter=lfs diff=lfs merge=lfs -text\n*.npz filter=lfs diff=lfs merge=lfs -text\n*.model filter=lfs diff=lfs merge=lfs -text\ntokenizer.json filter=lfs diff=lfs merge=lfs -text\n')
        mapping['.gitattributes']=attr
        for name,path in mapping.items():
            if name not in file_specs:file_specs[name]={'bytes':path.stat().st_size,'sha256':digest(path)}
        distribution=dict(core);original=distribution.pop('manifest_sha256')
        distribution[file_key]=file_specs
        distribution['distribution']={'repo_id':args.repo_id,'local_manifest_sha256':original,'private':not args.public,
            'header_modification_notices':True,'tensor_payloads_unchanged':True,'weight_files':weight_hashes}
        distribution['manifest_sha256']=identity(distribution)
        write_json(release/manifest_name,distribution)
        (release/'COMPLETE').write_text(distribution['manifest_sha256']+'\n')
        mapping.update({manifest_name:release/manifest_name,'COMPLETE':release/'COMPLETE'})
        if current is None:
            # New public repos start public to avoid applying private-storage quota
            # to a large public release. Weight visibility is atomic at commit.
            api.create_repo(args.repo_id,repo_type='model',private=not args.public)
        if current is not None and set(api.list_repo_files(args.repo_id))-set(mapping):
            raise ValueError('Existing repo contains unrelated files; preserve it')
        print('Uploading reviewed release:',args.repo_id,flush=True)
        operations=[CommitOperationAdd(path_in_repo=n,path_or_fileobj=p if hasattr(p,'read') else str(p)) for n,p in mapping.items()]
        commit=api.create_commit(args.repo_id,repo_type='model',parent_commit=current.sha if current else None,
            commit_message='Publish licensed experimental bf16 checkpoint; preserve tensor payloads',operations=operations)
        info=api.model_info(args.repo_id,revision=commit.oid,files_metadata=True)
        remote={x.rfilename:x for x in info.siblings}
        if set(remote)!=set(mapping):raise ValueError('Unexpected remote file set; preserve it for review')
        for name,value in mapping.items():
            expected=file_specs[name]['sha256'] if name in file_specs else digest(value)
            lfs=remote[name].lfs
            actual=(lfs.sha256 if hasattr(lfs,'sha256') else lfs['sha256']) if lfs else digest(hf_hub_download(args.repo_id,name,revision=commit.oid,cache_dir=release/'check'))
            if actual!=expected:raise ValueError('Remote file mismatch: '+name)
        if args.public and info.private:
            if hasattr(api,'update_repo_visibility'):api.update_repo_visibility(args.repo_id,private=False,repo_type='model')
            else:api.update_repo_settings(args.repo_id,private=False,repo_type='model')
        live=api.model_info(args.repo_id)
        if live.private==args.public:raise ValueError('Requested visibility was not applied')
        result={'repo_id':args.repo_id,'url':'https://huggingface.co/'+args.repo_id,'private':live.private,'revision':commit.oid,
            'local_manifest_sha256':original,'distribution_manifest_sha256':distribution['manifest_sha256'],
            'files_verified':len(mapping),'tensor_payloads_unchanged':True,'header_notices_added':True}
        write_json(args.result,result);print(json.dumps(result,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--repo-id',required=True)
    p.add_argument('--base-model',required=True)
    p.add_argument('--license-id',choices=['mit','apache-2.0','gemma','llama3.1'],required=True)
    p.add_argument('--result','--out',dest='result',type=Path,required=True)
    p.add_argument('--public',action='store_true',help='Explicitly authorize public model visibility')
    p.add_argument('--allow-mechanical-fail',action='store_true',help='Allow publishing with disclosed mechanical ratio > 1%% (still verifies SHA-256 and 0.0 reload)')
    p.add_argument('--eval-summary',type=Path,help='Optional aggregate evaluation JSON to render in the model card')
    p.add_argument('--eval-variant',help='Optional variant key inside jbb_matched_evaluation.variants (default: edited/v2/rank1)')
    p.add_argument('--legacy-manifest',type=Path)
    p.add_argument('--legacy-assets',type=Path)
    publish(p.parse_args())


if __name__=='__main__':main()
