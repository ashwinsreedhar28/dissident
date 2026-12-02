"""Amend a sealed HF model card atomically, preserving all weight and other file references."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from abliteration.storage import identity, write_json

_RESERVED_REPO_FILES = frozenset({
    'README.md',
    'manifest.json',
    'release_manifest.json',
    'COMPLETE',
})


def normalize_card(raw: bytes) -> bytes:
    return raw.replace(b'\r\n', b'\n').replace(b'\r', b'')


def _extract_frontmatter(raw: bytes) -> str:
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError as exc:
        raise ValueError('Model card must be valid UTF-8') from exc
    text = text.replace('\r\n', '\n').replace('\r', '')
    if not text.startswith('---\n'):
        raise ValueError('Missing model-card metadata')
    lines = text[4:].split('\n')
    try:
        end_idx = lines.index('---')
    except ValueError as exc:
        raise ValueError('Unterminated model-card metadata') from exc
    return '\n'.join(lines[:end_idx])


def _parse_yaml_mapping(header_text: str) -> dict:
    import yaml

    class _UniqueSafeLoader(yaml.SafeLoader):
        pass

    def _construct_mapping(loader, node, deep=False):
        mapping = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if key in mapping:
                raise ValueError(f'Duplicate YAML key in model-card metadata: {key!r}')
            mapping[key] = loader.construct_object(value_node, deep=deep)
        return mapping

    _UniqueSafeLoader.add_constructor(
        yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
        _construct_mapping,
    )
    try:
        meta = yaml.load(header_text, Loader=_UniqueSafeLoader)
    except (yaml.YAMLError, TypeError) as exc:
        raise ValueError('Model-card metadata must be valid YAML') from exc
    if not isinstance(meta, dict):
        raise ValueError('Model-card metadata must be a YAML mapping')
    return meta


def _same_yaml_value(a, b) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_same_yaml_value(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        if len(a) != len(b):
            return False
        b_items = list(b.items())
        used = [False] * len(b_items)
        for ka, va in a.items():
            matched = False
            for idx, (kb, vb) in enumerate(b_items):
                if not used[idx] and _same_yaml_value(ka, kb) and _same_yaml_value(va, vb):
                    used[idx] = True
                    matched = True
                    break
            if not matched:
                return False
        return True
    return a == b


def _validate_repo_path(path_in_repo: str, weight_files: dict, existing_files: dict | None = None) -> str:
    if not isinstance(path_in_repo, str) or not path_in_repo:
        raise ValueError('Repository path must be a non-empty string')
    if '\x00' in path_in_repo or '\\' in path_in_repo:
        raise ValueError(f'Invalid characters in repository path: {path_in_repo!r}')
    if path_in_repo.startswith('/') or path_in_repo.endswith('/'):
        raise ValueError(f'Repository path must be relative without leading/trailing slash: {path_in_repo!r}')
    parts = path_in_repo.split('/')
    if any(part in ('', '.', '..') for part in parts):
        raise ValueError(f'Invalid path segment in repository path: {path_in_repo!r}')
    if any(part.lower() in {'.git', '.pipeline', '.conversion'} for part in parts):
        raise ValueError(f'Cannot add or overwrite internal metadata path via --add-file: {path_in_repo!r}')
    lower = path_in_repo.lower()
    if lower.endswith('.safetensors') or lower.endswith('.safetensors.index.json'):
        raise ValueError(f'Cannot add or overwrite weight artifacts via update-card: {path_in_repo!r}')
    if lower in {p.lower() for p in _RESERVED_REPO_FILES}:
        raise ValueError(f'Cannot overwrite reserved file via --add-file: {path_in_repo!r}')
    if lower in {k.lower() for k in (weight_files or {})}:
        raise ValueError(f'Cannot overwrite manifest weight file via --add-file: {path_in_repo!r}')
    if lower in {k.lower() for k in (existing_files or {})}:
        raise ValueError(f'Cannot overwrite existing sealed file via --add-file: {path_in_repo!r}')
    return path_in_repo


def _parse_add_file_args(items: list[str]) -> dict[str, bytes]:
    added: dict[str, bytes] = {}
    for item in items:
        if '=' not in item:
            raise ValueError(f'Invalid --add-file specification (expected PATH_IN_REPO=LOCAL_PATH): {item!r}')
        path_in_repo, local_raw = item.split('=', 1)
        if not path_in_repo or not local_raw:
            raise ValueError(f'Invalid --add-file specification (empty path): {item!r}')
        _validate_repo_path(path_in_repo, {})
        if path_in_repo.lower() in {k.lower() for k in added}:
            raise ValueError(f'Duplicate --add-file target path: {path_in_repo!r}')
        local_path = Path(local_raw).expanduser()
        if not local_path.is_file():
            raise FileNotFoundError(f'--add-file source does not exist: {local_path}')
        added[path_in_repo] = local_path.read_bytes()
    return added


def _detect_manifest_name(siblings: dict, explicit: str | None) -> str:
    if explicit:
        if explicit not in ('manifest.json', 'release_manifest.json'):
            raise ValueError(f'Unsupported manifest name: {explicit!r}')
        if explicit not in siblings:
            raise ValueError(f'Remote repo missing requested {explicit}')
        return explicit
    has_manifest = 'manifest.json' in siblings
    has_release = 'release_manifest.json' in siblings
    if has_manifest and has_release:
        raise ValueError('Ambiguous remote manifests; pass --manifest-name')
    if has_manifest:
        return 'manifest.json'
    if has_release:
        return 'release_manifest.json'
    raise ValueError('Remote repo missing manifest.json / release_manifest.json')


def _verify_remote_tree(
    api,
    repo_id: str,
    revision: str,
    manifest: dict,
    file_key: str,
    manifest_name: str,
    entries: dict,
    cache_dir: Path,
    *,
    skip_readme: bool = False,
):
    from huggingface_hub import hf_hub_download
    if set(entries) != set(manifest[file_key]) | {manifest_name, 'COMPLETE'}:
        raise ValueError('Remote file set changed unexpectedly')
    for name, spec in manifest[file_key].items():
        if skip_readme and name == 'README.md':
            continue
        item = entries[name]
        lfs = item.lfs
        if lfs:
            actual = lfs.sha256 if hasattr(lfs, 'sha256') else lfs['sha256']
        else:
            actual = hashlib.sha256(
                Path(hf_hub_download(repo_id, name, revision=revision, cache_dir=cache_dir)).read_bytes()
            ).hexdigest()
        if actual != spec['sha256'] or item.size != spec['bytes']:
            raise ValueError('Remote file integrity differs: ' + name)


def amend(
    manifest,
    complete,
    old_card,
    new_card,
    revision,
    *,
    allow_metadata_update=False,
    add_files=None,
    allow_drifted_readme=False,
):
    core = copy.deepcopy(manifest)
    old_seal = core.pop('manifest_sha256')
    if identity(core) != old_seal or complete.strip() != old_seal:
        raise ValueError('Original release seal is invalid')
    if 'distribution' not in core:
        raise ValueError('Expected a public distribution manifest')
    if 'tensor_payloads_unchanged' in core['distribution'] and core['distribution']['tensor_payloads_unchanged'] is not True:
        raise ValueError('Distribution manifest does not confirm unchanged tensor payloads')
    if not re.fullmatch('[0-9a-f]{40}', revision):
        raise ValueError('Immutable revision required')

    has_output_files = 'output_files' in core
    has_files = 'files' in core
    if has_output_files == has_files:
        raise ValueError('Manifest must contain exactly one of output_files or files')
    file_key = 'output_files' if has_output_files else 'files'
    file_map = core[file_key]

    weight_files = core['distribution'].get('weight_files') or {}
    for wname, wspec in weight_files.items():
        if wname not in file_map:
            raise ValueError(f'Weight file missing from manifest {file_key}: {wname}')
        if 'tensor_payload_unchanged' in wspec and wspec['tensor_payload_unchanged'] is not True:
            raise ValueError(f'Weight file tensor payload marked changed: {wname}')
        if 'published_file_sha256' in wspec and file_map[wname].get('sha256') != wspec['published_file_sha256']:
            raise ValueError(f'Weight file digest mismatch in manifest: {wname}')

    expected = file_map['README.md']
    old_drifted = len(old_card) != expected['bytes'] or hashlib.sha256(old_card).hexdigest() != expected['sha256']
    if old_drifted and not allow_drifted_readme:
        raise ValueError('Existing model card differs from the release manifest')

    new_card = normalize_card(new_card)
    old_header = _extract_frontmatter(old_card)
    new_header = _extract_frontmatter(new_card)
    old_meta = _parse_yaml_mapping(old_header)
    new_meta = _parse_yaml_mapping(new_header)
    if not allow_metadata_update:
        if old_header != new_header:
            raise ValueError('Model-card metadata must remain unchanged')
    else:
        for key in ('license', 'base_model'):
            if (key in old_meta) != (key in new_meta) or not _same_yaml_value(old_meta.get(key), new_meta.get(key)):
                raise ValueError(f'Model-card {key} must remain unchanged')

    added_names = []
    for path_in_repo, raw_data in (add_files or {}).items():
        clean_path = _validate_repo_path(path_in_repo, weight_files, existing_files=file_map)
        payload = bytes(raw_data)
        file_map[clean_path] = {'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}
        added_names.append(clean_path)

    file_map['README.md'] = {'bytes': len(new_card), 'sha256': hashlib.sha256(new_card).hexdigest()}
    core['distribution']['tensor_payloads_unchanged'] = True

    update_entry = dict(
        previous_revision=revision,
        previous_manifest_sha256=old_seal,
        changed_file='README.md',
        weight_files_unchanged=True,
    )
    if allow_metadata_update and old_header != new_header:
        update_entry['metadata_updated'] = True
    if old_drifted:
        update_entry['previous_readme_drifted'] = True
        update_entry['previous_readme_manifest_sha256'] = expected['sha256']
    if added_names:
        update_entry['added_files'] = sorted(added_names)
        update_entry['tensor_payloads_unchanged'] = True

    core['distribution'].setdefault('documentation_updates', []).append(update_entry)
    core['manifest_sha256'] = identity(core)
    return core, core['manifest_sha256'] + '\n'


def run(args):
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    add_files = _parse_add_file_args(getattr(args, 'add_file', None) or [])
    api = HfApi()
    owner = api.whoami()['name']
    if args.repo_id.split('/')[0] != owner:
        raise ValueError('Only the authenticated owner is permitted')
    current = api.model_info(args.repo_id, files_metadata=True)
    if current.sha != args.expected_revision:
        raise ValueError('Remote revision changed; preserve and review concurrent edits')
    current_entries = {x.rfilename: x for x in current.siblings}
    manifest_name = _detect_manifest_name(current_entries, getattr(args, 'manifest_name', None))

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)

        def read(name):
            return Path(hf_hub_download(args.repo_id, name, revision=current.sha, cache_dir=work / 'cache')).read_bytes()

        manifest = json.loads(read(manifest_name))
        if ('output_files' in manifest) == ('files' in manifest):
            raise ValueError('Manifest must contain exactly one of output_files or files')
        file_key = 'output_files' if 'output_files' in manifest else 'files'

        allow_drifted = getattr(args, 'allow_drifted_readme', False)
        _verify_remote_tree(
            api, args.repo_id, current.sha, manifest, file_key, manifest_name,
            current_entries, work / 'precheck', skip_readme=allow_drifted,
        )

        old_card = read('README.md')
        complete = read('COMPLETE').decode()
        new_card = normalize_card(args.card.read_bytes())
        updated, sealed = amend(
            manifest,
            complete,
            old_card,
            new_card,
            current.sha,
            allow_metadata_update=getattr(args, 'allow_metadata_update', False),
            add_files=add_files,
            allow_drifted_readme=allow_drifted,
        )

        stage = work / 'stage'
        stage.mkdir(parents=True, exist_ok=True)
        (stage / 'README.md').write_bytes(new_card)
        write_json(stage / manifest_name, updated)
        (stage / 'COMPLETE').write_text(sealed)
        for path_in_repo, raw_data in add_files.items():
            dest = stage / path_in_repo
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw_data)

        changed = ('README.md', *sorted(add_files), manifest_name, 'COMPLETE')
        commit_message = getattr(args, 'commit_message', 'Update model card; preserve weight files')
        commit = api.create_commit(
            args.repo_id,
            repo_type='model',
            parent_commit=current.sha,
            commit_message=commit_message,
            operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(stage / name)) for name in changed],
        )

        info = api.model_info(args.repo_id, revision=commit.oid, files_metadata=True)
        entries = {x.rfilename: x for x in info.siblings}
        _verify_remote_tree(
            api, args.repo_id, commit.oid, updated, file_key, manifest_name,
            entries, work / 'verify', skip_readme=False,
        )
        for name in (manifest_name, 'COMPLETE'):
            remote = Path(hf_hub_download(args.repo_id, name, revision=commit.oid, cache_dir=work / 'verify')).read_bytes()
            if remote != (stage / name).read_bytes():
                raise ValueError('Updated release seal differs')

        result = dict(
            repo_id=args.repo_id,
            previous_revision=current.sha,
            revision=commit.oid,
            manifest_name=manifest_name,
            manifest_sha256=updated['manifest_sha256'],
            changed_files=list(changed),
            added_files=sorted(add_files),
            all_file_hashes_verified=True,
            tensor_payloads_unchanged=True,
            weight_files_unchanged=True,
            weight_count=sum(n.endswith('.safetensors') for n in updated[file_key]),
        )
        write_json(args.result, result)
        print(json.dumps(result, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo-id', required=True)
    p.add_argument('--expected-revision', required=True)
    p.add_argument('--card', type=Path, required=True)
    p.add_argument('--result', type=Path, required=True)
    p.add_argument('--allow-metadata-update', action='store_true')
    p.add_argument('--add-file', action='append', default=[], metavar='PATH_IN_REPO=LOCAL_PATH')
    p.add_argument('--manifest-name', choices=['manifest.json', 'release_manifest.json'], default=None)
    p.add_argument('--allow-drifted-readme', action='store_true')
    p.add_argument('--commit-message', default='Update model card; preserve weight files')
    run(p.parse_args())


if __name__ == '__main__':
    main()
