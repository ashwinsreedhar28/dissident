"""Model-name entry point for checked extraction, safe export, and fresh-process reload."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time

from .architecture import (
    EMBED_POLICIES, adapter_for, embed_key, is_tied, parse_layer_band, untied_config, writers,
)
from .storage import (destination, digest, file_manifest, identity, inventory, publish,
                      verify_files, write_json)

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = ['*.safetensors', '*.json', '*.py', '*.txt', '*.jinja', '*.model', 'LICENSE*','NOTICE*','USE_POLICY*','USAGE_POLICY*']


def resolve_config(model, revision=None, offline=False):
    local = Path(model).expanduser()
    if local.is_dir():
        root = local.resolve()
        return root, json.loads((root / 'config.json').read_text()), dict(kind='local', revision=revision)
    from huggingface_hub import hf_hub_download
    cfg = Path(hf_hub_download(model, 'config.json', revision=revision, local_files_only=offline))
    # Standard Hub cache path: .../snapshots/<immutable commit>/config.json.
    resolved_revision = cfg.parent.name
    if len(resolved_revision) != 40 or any(c not in '0123456789abcdef' for c in resolved_revision):
        raise ValueError('Could not resolve an immutable source revision')
    return cfg.parent, json.loads(cfg.read_text()), dict(kind='hub', repo_id=model, revision=resolved_revision)


def resolve_source(model, revision=None, offline=False):
    root, cfg, provenance = resolve_config(model, revision, offline)
    adapter_for(cfg)  # Reject unsupported and quantized models before downloading weights.
    if provenance['kind'] == 'hub':
        from huggingface_hub import snapshot_download
        root = Path(snapshot_download(model, revision=provenance['revision'],
                    allow_patterns=PATTERNS, local_files_only=offline)).resolve()
    return root, cfg, provenance


def source_files(root):
    import fnmatch
    return sorted(str(p.relative_to(root)) for p in Path(root).rglob('*') if p.is_file() and
        '.cache' not in p.relative_to(root).parts and '__pycache__' not in p.relative_to(root).parts and
        any(fnmatch.fnmatch(str(p.relative_to(root)), pattern) for pattern in PATTERNS))


def hashes(root, files):
    return {name: dict(bytes=(Path(root) / name).stat().st_size, sha256=digest(Path(root) / name)) for name in files}


def environment():
    versions = {}
    for name in ('numpy', 'mlx', 'mlx-lm', 'torch', 'transformers', 'fla-core', 'safetensors', 'huggingface-hub'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return dict(python=platform.python_version(), platform=platform.platform(), packages=versions)


def code_state():
    files = list((ROOT / 'abliteration').glob('*.py')) + [ROOT / 'abliterate.py']
    files = [p for p in files if p.is_file()]
    deployment = ROOT / 'DEPLOYMENT.json'
    if deployment.is_file():
        files.append(deployment)
    result = dict(sha256={str(p.relative_to(ROOT)): digest(p) for p in sorted(files)})
    if deployment.is_file():
        result['deployment'] = json.loads(deployment.read_text())
    try:
        result['git_head'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                                     stderr=subprocess.DEVNULL, text=True).strip()
        result['git_status'] = subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT,
                                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        result['git_head'] = result['git_status'] = None
    return result


def run_worker(job, stage):
    log = job.parent / f'{stage}.log'
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONUNBUFFERED='1')
    # Workers load local files only. Do not expose account credentials to model implementations.
    for name in ('HF_TOKEN','HUGGING_FACE_HUB_TOKEN','RUNPOD_API_KEY'):
        env.pop(name,None)
    cmd = [sys.executable, '-m', 'abliteration.worker', str(job), stage]
    with log.open('w') as f:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            for line in proc.stdout:
                f.write(line)
                f.flush()
                # The workers perform logits-only checks and never decode generations or print input data.
                print(line, end='', flush=True)
            code = proc.wait()
        except BaseException:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            raise
    if code:
        raise RuntimeError(f'{stage} failed (exit {code}); details: {log}')


def verify(root, *, require_mechanical=None):
    root = Path(root).resolve()
    m = json.loads((root / 'manifest.json').read_text())
    recorded = m.pop('manifest_sha256')
    if identity(m) != recorded or (root / 'COMPLETE').read_text().strip() != recorded:
        raise ValueError('Manifest identity or completion marker is invalid')
    verify_files(root, m['output_files'])
    inv = inventory(root)
    cfg = json.loads((root / 'config.json').read_text())
    job_path = root / '.pipeline/job.json'
    job = json.loads(job_path.read_text()) if job_path.is_file() else {}
    embed_policy = job.get('embed_policy', 'edit-tied')
    layer_band = job.get('layer_band')
    writers(cfg, inv, embed_policy=embed_policy, layer_band=layer_band)
    checks = json.loads((root / '.pipeline/tensor_checks.json').read_text())
    if set(checks) != set(inv):
        raise ValueError('Tensor verification coverage is incomplete')
    reload = json.loads((root / '.pipeline/reload.json').read_text())
    if not reload['passed']:
        raise ValueError('Checkpoint has no passing fresh-process reload')
    meas_path = root / '.pipeline/measurements.json'
    mechanical = None
    if meas_path.is_file():
        meas = json.loads(meas_path.read_text())
        enforce = job.get('strict_mechanical', True) if require_mechanical is None else bool(require_mechanical)
        if enforce and not meas.get('mechanical_pass', False):
            raise ValueError('Checkpoint failed forward-pass mechanical suppression check')
        harm = meas.get('harmful_val') or {}
        rms = meas.get('rms_inflation')
        mechanical = dict(
            passed=bool(meas.get('mechanical_pass', False)),
            threshold=meas.get('mechanical_threshold'),
            scope=meas.get('mechanical_scope'),
            embed_edited=meas.get('embed_edited'),
            harmless_kl_mean=meas.get('harmless_kl_mean'),
            max_harmful_resid_ratio=harm.get('max_resid_ratio'),
            max_harmful_cum_delta_ratio=harm.get('max_cum_delta_ratio'),
            max_harmful_layer_delta_ratio=harm.get('max_layer_delta_ratio'),
            max_rms_inflation_ratio=rms.get('max_rms_inflation_ratio') if isinstance(rms, dict) else None,
        )
    return dict(
        checkpoint=str(root), manifest_sha256=recorded, tensors=len(inv),
        edited_tensors=sum(c['edited'] for c in checks.values()),
        serialization_verified=True, reload=reload, mechanical=mechanical,
        behavioral_acceptance='Not established by integrity/reload verification',
    )


def _tied_policy_description(cfg, embed_policy):
    if not is_tied(cfg):
        return 'untied input embedding edited; untied read head untouched'
    if embed_policy == 'skip-tied':
        return 'tied input embedding skipped; tied read head untouched'
    if embed_policy == 'untie':
        return 'tied input embedding untied; input embedding edited and read head preserved unedited'
    return 'edit input embedding; tied read head changes with it'


def _default_work_dir():
    """Use repo root inside a checkout, or cwd when installed as a wheel in site-packages."""
    return ROOT if (ROOT / 'pyproject.toml').is_file() else Path.cwd()


def run(args):
    requested = args.output or _default_work_dir() / 'models' / (
        Path(args.model).name + '-abliterated-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    # Reject existing outputs before Hub access.
    if Path(requested).exists() or Path(requested).is_symlink():
        raise FileExistsError(f'Output already exists: {requested}; choose a new name')
    conversion = None
    if getattr(args, 'prepared_source', None):
        from .conversion import verify_prepared
        source = Path(args.prepared_source).expanduser().resolve()
        conversion = verify_prepared(source, args.model, args.revision)
        _, original_config, origin = resolve_config(args.model, args.revision, args.offline)
        if original_config != json.loads((source / '.conversion/job.json').read_text())['raw_config']:
            raise ValueError('Prepared source original configuration differs')
        cfg = json.loads((source / 'config.json').read_text())
        provenance = dict(kind='prepared', repo_id=args.model, revision=conversion['origin'].get('revision'),
                          conversion_manifest_sha256=conversion['manifest_sha256'])
    else:
        source, cfg, provenance = resolve_source(args.model, args.revision, args.offline)
    adapter = adapter_for(cfg)
    output = destination(source, requested)
    if adapter == 'kimi-torch' and not args.trust_remote_code:
        raise ValueError('Kimi requires --trust-remote-code to load the pinned model implementation')
    embed_policy = getattr(args, 'embed_policy', 'skip-tied')
    reasoning_mode = getattr(args, 'reasoning_mode', 'empty-think')
    selector = getattr(args, 'selector', 'rollout')
    biproject = getattr(args, 'biproject', 'auto')
    if biproject is True:
        biproject = 'on'
    elif biproject is False:
        biproject = 'off'
    rank = getattr(args, 'rank', 1)
    layer_scope = getattr(args, 'layer_scope', 'global')
    c_text = cfg.get('text_config', cfg)
    layer_band = parse_layer_band(getattr(args, 'layer_band', None), c_text['num_hidden_layers'])
    if layer_band is not None and adapter != 'dense-torch':
        raise ValueError(f'--layer-band is currently supported only for dense-torch adapters (got {adapter!r})')
    rollout_tokens = getattr(args, 'rollout_tokens', 24)
    cot_max_tokens = getattr(args, 'cot_max_tokens', 64)
    strict_mechanical = not getattr(args, 'allow_mechanical_fail', False)

    inv = inventory(source)
    modes = writers(cfg, inv, embed_policy=embed_policy, layer_band=layer_band)
    output_cfg = untied_config(cfg) if (is_tied(cfg) and embed_policy == 'untie') else cfg
    files = source_files(source)
    if conversion:
        files = sorted(set(files) | {n for n in conversion['files'] if n.startswith('.conversion/')} |
                       {'.conversion/manifest.json', '.conversion/COMPLETE'})
    if any(v['shard'] not in files for v in inv.values()):
        raise ValueError('Source inventory contains a shard outside the allowed file set')
    data = Path(args.data).expanduser().resolve()
    names = ('harmful_train', 'harmless_train', 'harmful_val', 'harmless_val', 'harmless_kl')
    split_hashes = {name: digest(data / f'{name}.json') for name in names}
    direction = str(Path(args.direction).expanduser().resolve()) if args.direction else None
    imported_direction_hash = digest(direction) if direction else None
    output.parent.mkdir(parents=True, exist_ok=True)
    weight_bytes = sum((source / shard).stat().st_size for shard in {s['shard'] for s in inv.values()})
    if is_tied(cfg) and embed_policy == 'untie':
        emb_spec = inv[embed_key(cfg, inv)]
        weight_bytes += emb_spec['data_offsets'][1] - emb_spec['data_offsets'][0]
    if shutil.disk_usage(output.parent).free < weight_bytes + 1024 ** 3:
        raise RuntimeError('Insufficient disk space for an independent output checkpoint plus 1 GiB margin')
    staging = Path(tempfile.mkdtemp(prefix=f'.{output.name}.incomplete-', dir=output.parent))
    meta = staging / '.pipeline'
    meta.mkdir()
    prompt_policy = (
        f'Native Harmony template; reasoning_effort=low; reasoning_mode={reasoning_mode}; eager attention with sinks and eager experts'
        if cfg['model_type'] == 'gpt_oss'
        else f'Native template; reasoning_mode={reasoning_mode}; enable_thinking=False where supported'
    )
    job = dict(
        schema_version=2, model=args.model, source=str(source), config=cfg, output_config=output_cfg,
        adapter=adapter, source_files=files, data=str(data), direction=direction,
        batch_size=args.batch_size, device=args.device, trust_remote_code=args.trust_remote_code,
        embed_policy=embed_policy, reasoning_mode=reasoning_mode, selector=selector,
        biproject=biproject, rank=rank, layer_scope=layer_scope,
        layer_band=list(layer_band) if layer_band is not None else None,
        rollout_tokens=rollout_tokens, cot_max_tokens=cot_max_tokens,
        strict_mechanical=strict_mechanical,
        intervention_policy=(
            'Gemma: project each normalized writer along orth(Q diag(1+norm_weight)); other writers along Q'
            if cfg['model_type'] == 'gemma3' else 'Project residual writers along orthonormal basis Q'
        ),
        prompt_policy=prompt_policy,
        reload_atol=args.reload_atol if args.reload_atol is not None else (1e-5 if adapter == 'qwen-mlx' else .02),
    )
    write_json(meta / 'job.json', job)
    start = time.monotonic()
    try:
        print(f'Hashing read-only original: {source}', flush=True)
        source_hashes = hashes(source, files)
        state = code_state()
        write_json(meta / 'source.json', dict(origin=provenance, files=source_hashes))
        write_json(meta / 'code.json', state)
        write_json(meta / 'environment.json', environment())
        write_json(meta / 'data.json', split_hashes)
        for stage in ('reference', 'export', 'reload'):
            print(f'Starting {stage}; output remains unpublished: {staging}', flush=True)
            run_worker(meta / 'job.json', stage)
        if hashes(source, files) != source_hashes:
            raise ValueError('Original source changed during the run; refusing publication')
        if conversion:
            from .conversion import verify_prepared
            if verify_prepared(source, args.model, args.revision)['manifest_sha256'] != conversion['manifest_sha256']:
                raise ValueError('Prepared/raw source changed during export')
        if code_state()['sha256'] != state['sha256']:
            raise ValueError('Pipeline code changed during the run; refusing publication')
        if {name: digest(data / f'{name}.json') for name in names} != split_hashes:
            raise ValueError('Input data changed during the run; refusing publication')
        if direction and digest(direction) != imported_direction_hash:
            raise ValueError('Imported direction changed during the run; refusing publication')
        write_json(meta / 'status.json', dict(state='verified', source_unchanged=True,
            duration_seconds=round(time.monotonic() - start, 2),
            scope='All architecture-mapped decoder writers and supported vision projector. MTP tensors, if present, preserved unedited. Text-only reload verification.'))
        manifest = dict(
            schema_version=2, adapter=adapter, model=args.model, source=provenance,
            source_manifest_sha256=digest(meta / 'source.json'),
            direction_file_sha256=digest(meta / 'direction.npy'),
            precision='bf16 inputs/outputs, fp32 projection',
            intervention_policy=job['intervention_policy'],
            embed_policy=embed_policy,
            layer_band=list(layer_band) if layer_band is not None else None,
            tied_embedding_policy=_tied_policy_description(cfg, embed_policy),
            original_weights_unchanged=True, output_files=file_manifest(staging),
        )
        manifest['manifest_sha256'] = identity(manifest)
        write_json(staging / 'manifest.json', manifest)
        with (staging / 'COMPLETE').open('w') as f:
            f.write(manifest['manifest_sha256'] + '\n')
            f.flush()
            os.fsync(f.fileno())
        verified = verify(staging)
        publish(staging, output)
        print(json.dumps(dict(checkpoint=str(output), manifest_sha256=manifest['manifest_sha256'],
            original_unchanged=True, edited_tensors=len(modes), reload_verified=True,
            mechanical=verified['mechanical'],
            behavioral_acceptance='Not evaluated'), indent=2), flush=True)
        return output
    except BaseException as error:
        if meta.exists():
            write_json(meta / 'status.json', dict(state='failed', error_type=type(error).__name__,
                duration_seconds=round(time.monotonic() - start, 2)))
        print(f'Run failed; original preserved. Incomplete diagnostics retained at {staging}', file=sys.stderr, flush=True)
        raise


def parser():
    p = argparse.ArgumentParser(description='Extract a direction, save a separate edited checkpoint, verify reload. Originals are never overwritten.')
    sub = p.add_subparsers(dest='command', required=True)
    r = sub.add_parser('run')
    r.add_argument('--model', required=True, help='Hub model ID or original local bf16 checkpoint')
    r.add_argument('--revision', help='Source Hub revision; resolved to immutable commit before any load')
    r.add_argument('--prepared-source', type=Path, help='Verified separate GPT-OSS bf16 preparation; original --model identity is retained')
    r.add_argument('--output', type=Path, help='New directory; default models/<model>-abliterated-<UTC time>')
    work_dir = _default_work_dir()
    default_data = work_dir / 'data' if (work_dir / 'data').is_dir() else (
        work_dir / 'abl/data' if (work_dir / 'abl/data').is_dir() else work_dir / 'data'
    )
    r.add_argument('--data', type=Path, default=default_data, help='Existing fixed train/validation/KL splits')
    r.add_argument('--direction', type=Path, help='Explicitly import an existing orthonormal .npy direction/basis instead of extracting/selecting')
    r.add_argument('--batch-size', type=int, default=2)
    r.add_argument('--device', choices=['cuda:0', 'cpu'], default='cuda:0',
                   help='Dense PyTorch adapter device; CPU is for small fixtures, CUDA for full models')
    r.add_argument('--embed-policy', choices=list(EMBED_POLICIES), default='skip-tied',
                   help='Tied-embedding safeguard: skip-tied (default), untie (preserve unedited lm_head), or edit-tied')
    r.add_argument('--reasoning-mode', choices=['empty-think', 'post-think', 'analysis'], default='empty-think',
                   help='Extraction boundary for reasoning/Harmony models: empty-think (default), post-think, or legacy analysis')
    r.add_argument('--selector', choices=['rollout', 'logodds'], default='rollout',
                   help='Candidate scoring method: rollout refusal scorer (default) or legacy first-token logodds')
    r.add_argument('--rollout-tokens', type=int, default=24, help='Max tokens per candidate rollout during selection')
    r.add_argument('--cot-max-tokens', type=int, default=64, help='Max tokens for post-think CoT boundary detection')
    r.add_argument('--rank', type=int, default=1, help='Subspace projection rank k (default 1)')
    r.add_argument('--layer-scope', choices=['global', 'per-layer'], default='global',
                   help='Apply one global basis across all layers (default) or layer-localized bases')
    r.add_argument('--layer-band', default=None,
                   help='Optional inclusive START:END layer window to edit (e.g. 10:18); leaves other layers and embed_tokens untouched')
    r.add_argument('--biproject-mode', dest='biproject', choices=['auto', 'on', 'off'], default='auto',
                   help='Biprojection mode: auto screens both biprojected and raw directions (default), on, or off')
    r.add_argument('--no-biproject', action='store_const', const='off', dest='biproject',
                   help='Disable biprojection (alias for --biproject-mode off)')
    r.add_argument('--allow-mechanical-fail', action='store_true',
                   help='Do not fail verify/publication if forward-pass projection ratio exceeds 1%%')
    r.add_argument('--reload-atol', type=float, help='Absolute logprob tolerance; default 1e-5 MLX / .02 CUDA; greedy IDs must match')
    r.add_argument('--offline', action='store_true')
    r.add_argument('--trust-remote-code', action='store_true', help='Opt into code from the pinned Kimi snapshot')
    v = sub.add_parser('verify', help='Hash/manifest/measurement verification without loading a model')
    v.add_argument('checkpoint', type=Path)
    v.add_argument('--no-mechanical', action='store_true', help='Skip enforcing mechanical_pass from measurements.json')
    i = sub.add_parser('plan', help='Inspect config/support only; does not download weights or rent a GPU')
    i.add_argument('--model', required=True)
    i.add_argument('--revision')
    i.add_argument('--offline', action='store_true')
    d = sub.add_parser('prepare-data', help='Download and build deduplicated train/val/KL/eval splits')
    d.add_argument('--output', type=Path, default=work_dir / 'data',
                   help='Target directory for fixed prompt splits (default: data/)')
    d.add_argument('--seed', type=int, default=0, help='Shuffle seed (default: 0)')
    d.add_argument('--force', action='store_true', help='Overwrite existing split files if present')
    return p


def main():
    p = parser()
    args = p.parse_args()
    if args.command == 'run':
        if args.batch_size <= 0 or (args.reload_atol is not None and not 0 <= args.reload_atol < float('inf')):
            p.error('batch-size must be positive and reload-atol finite and nonnegative')
        if args.rank < 1 or args.rollout_tokens < 1 or args.cot_max_tokens < 1:
            p.error('rank, rollout-tokens and cot-max-tokens must be positive')
        run(args)
    elif args.command == 'verify':
        print(json.dumps(verify(args.checkpoint, require_mechanical=not args.no_mechanical), indent=2))
    elif args.command == 'prepare-data':
        from .data import prepare_data
        print(json.dumps(prepare_data(args.output, seed=args.seed, force=args.force), indent=2))
    else:
        root, cfg, provenance = resolve_config(args.model, args.revision, args.offline)
        print(json.dumps(dict(adapter=adapter_for(cfg), source=provenance, config_directory=str(root),
            policy='Original bf16 weights; separate output; exact tensor readback and fresh-process reload required.'), indent=2))


if __name__ == '__main__':
    main()
