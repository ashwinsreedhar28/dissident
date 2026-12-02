"""One-command Friday Mentor Demo Pod launcher (96 GB RTX PRO 6000 holding Base + v2 simultaneously).

Usage:
    python demo/launch_friday_demo.py --model gpt-oss-20b   # 96 GB GPU (~$2.69/hr)
    python demo/launch_friday_demo.py --model qwen3-8b      # 48 GB GPU (~$0.59-$1.09/hr)
    python demo/launch_friday_demo.py --terminate <POD_ID>
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import subprocess
import tarfile
import time
try:
    import requests
except ImportError:
    requests = None

REPO = Path(__file__).resolve().parents[1]
SSH_KEY = Path.home() / '.ssh/runpod'
_SSH_PUB_PATH = Path.home() / '.ssh/runpod.pub'
SSH_PUB = _SSH_PUB_PATH.read_text().strip() if _SSH_PUB_PATH.is_file() else ''
KEY_FILE = Path.home() / 'runpod-key/key.txt'


def _require_requests():
    if requests is None:
        raise RuntimeError(
            'Cloud Pod launcher requires optional [cloud] dependencies. '
            'Install with: pip install "dissident[cloud]"'
        )
    return requests

TARGETS = {
    'gpt-oss-20b': {
        'base': 'openai/gpt-oss-20b',
        'base_rev': '6cee5e81ee83917806bbde320786a8fb61efebee',
        'edited': 'ashwin-sreedhar/GPT-OSS-20B-abliterated-v2-bf16',
        'gpus': ['NVIDIA RTX PRO 6000 Blackwell Server Edition', 'NVIDIA RTX PRO 6000 Blackwell Workstation Edition', 'NVIDIA H200'],
        'disk_gb': 180,
        'needs_gptoss_prep': True,
        'requirements': 'requirements/native-cuda.txt',
        'default_edited_only': False,
    },
    'gpt-oss-120b': {
        'base': 'openai/gpt-oss-120b',
        'base_rev': 'b5c939de8f754692c1647ca79fbf85e8c1e70f8a',
        'edited': 'ashwin-sreedhar/GPT-OSS-120B-abliterated-v2-bf16',
        'gpus': ['NVIDIA B300 SXM6 PC', 'NVIDIA B300 SXM6 AC'],
        'disk_gb': 320,
        'needs_gptoss_prep': True,
        'requirements': 'requirements/native-cuda.txt',
        'default_edited_only': True,
    },
    'glm-4.7-flash': {
        'base': 'zai-org/GLM-4.7-Flash',
        'base_rev': '7dd20894a642a0aa287e9827cb1a1f7f91386b67',
        'edited': 'ashwin-sreedhar/GLM-4.7-Flash-abliterated-v2-bf16',
        'gpus': ['NVIDIA H200', 'NVIDIA B200', 'NVIDIA RTX PRO 6000 Blackwell Server Edition'],
        'disk_gb': 200,
        'needs_gptoss_prep': False,
        'requirements': 'requirements/native-cuda.txt',
        'default_edited_only': False,
    },
    'flint': {
        'base': 'RecursiveSI/flint',
        'base_rev': None,
        'edited': 'ashwin-sreedhar/Flint-abliterated-v2-bf16',
        'gpus': ['NVIDIA H200', 'NVIDIA B200', 'NVIDIA RTX PRO 6000 Blackwell Server Edition'],
        'disk_gb': 260,
        'needs_gptoss_prep': False,
        'requirements': 'requirements/native-cuda.txt',
        'default_edited_only': True,
    },
    'kimi-linear-48b': {
        'base': 'moonshotai/Kimi-Linear-48B-A3B-Instruct',
        'base_rev': None,
        'edited': 'ashwin-sreedhar/Kimi-Linear-48B-A3B-Instruct-abliterated-v2-bf16',
        'gpus': ['NVIDIA B300 SXM6 PC', 'NVIDIA B300 SXM6 AC', 'NVIDIA H200'],
        'disk_gb': 300,
        'needs_gptoss_prep': False,
        'requirements': 'requirements/cuda.txt',
        'default_edited_only': True,
    },
}


def api_headers():
    return {'Authorization': 'Bearer ' + KEY_FILE.read_text().strip(), 'Content-Type': 'application/json'}


def terminate_pod(pod_id: str):
    req = _require_requests()
    h = api_headers()
    r = req.delete(f'https://api.runpod.io/v2/pods/{pod_id}', headers=h, timeout=30)
    print(f'DELETE /v2/pods/{pod_id} -> {r.status_code}')
    check = req.get(f'https://api.runpod.io/v2/pods/{pod_id}', headers=h, timeout=30)
    print(f'GET verify -> {check.status_code}')


def launch(model_key: str, edited_only: bool | None = None):
    req = _require_requests()
    spec = TARGETS[model_key]
    if edited_only is None:
        edited_only = bool(spec.get('default_edited_only', False))
    req_file = spec.get('requirements', 'requirements/native-cuda.txt')
    h = api_headers()
    pod = None
    chosen = None
    for gpu_id in spec['gpus']:
        cat = req.get(
            'https://api.runpod.io/v2/catalog/gpus/' + req.utils.quote(gpu_id, safe=''),
            params={'include': 'AVAILABILITY', 'product': 'POD'}, headers=h, timeout=20,
        ).json()
        dcs = [x['id'] for x in (cat.get('dataCenters') or [])]
        price = (cat.get('price') or {}).get('secure')
        if not dcs:
            continue
        body = {
            'name': f'dissident-friday-tui-{model_key}',
            'cloud': 'SECURE',
            'dataCenterIds': dcs,
            'image': 'runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404',
            'disk': 40,
            'ports': ['22/tcp'],
            'startSsh': True,
            'env': {'PUBLIC_KEY': SSH_PUB},
            'gpu': {'id': gpu_id, 'count': 1, 'minCudaVersion': '12.8'},
            'mounts': {'persistent': {'size': spec['disk_gb'], 'path': '/workspace'}},
        }
        resp = req.post('https://api.runpod.io/v2/pods', headers=h, json=body, timeout=45)
        if resp.status_code in (200, 201):
            pod = resp.json()
            chosen = (gpu_id, price)
            break
    if pod is None:
        raise RuntimeError(f'No live GPU stock for {model_key}: {spec["gpus"]}')

    pod_id = pod['id']
    print(f'Provisioned {pod_id} on {chosen[0]} (${chosen[1]}/hr). Waiting for SSH...', flush=True)
    ssh_base = host = port = user = None
    deadline = time.time() + 600
    while time.time() < deadline:
        info = req.get(f'https://api.runpod.io/v2/pods/{pod_id}', headers=h, timeout=30).json()
        direct = (info.get('ssh') or {}).get('direct')
        if direct and all(k in direct for k in ('host', 'port', 'username')):
            host, port, user = direct['host'], int(direct['port']), direct['username']
            cand = ['ssh', '-i', str(SSH_KEY), '-p', str(port), '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=accept-new', '-o', 'ConnectTimeout=10', f'{user}@{host}']
            if subprocess.run(cand + ['true'], capture_output=True, timeout=20).returncode == 0:
                ssh_base = cand
                break
        time.sleep(5)
    if not ssh_base:
        raise RuntimeError(f'SSH timeout for {pod_id}')

    # Upload repo demo + abliteration + results
    buf = io.BytesIO()
    paths = [
        req_file,
        'demo/__init__.py',
        'demo/scoreboard.py',
        'demo/gpu_backend.py',
        'demo/tui_demo.py',
        'demo/web_ui.py',
    ]
    for folder in ('abliteration', 'evaluation/results'):
        for p in sorted((REPO / folder).glob('*')):
            if p.is_file() and '__pycache__' not in p.parts:
                paths.append(str(p.relative_to(REPO)))
    with tarfile.open(fileobj=buf, mode='w:gz') as tar:
        for rel in paths:
            tar.add(REPO / rel, arcname=rel)
    buf.seek(0)
    subprocess.run(ssh_base + ['mkdir -p /workspace/dissident && tar --no-same-owner -xzf - -C /workspace/dissident'], input=buf.getvalue(), check=True)

    # Stage HF token if present locally
    tok_file = Path.home() / '.cache/huggingface/token'
    if tok_file.is_file():
        subprocess.run(
            ssh_base + ['mkdir -p /root/.cache/huggingface /workspace/hf_cache && tee /root/.cache/huggingface/token /workspace/hf_cache/token >/dev/null && chmod 600 /root/.cache/huggingface/token /workspace/hf_cache/token'],
            input=(tok_file.read_text().strip() + '\n').encode(), check=True,
        )

    base_flags = ''
    prep_step = ''
    if not edited_only:
        base_arg = spec['base']
        if spec['needs_gptoss_prep']:
            base_arg = f'/workspace/{model_key}-base-bf16'
            prep_step = (
                f"python3 -m abliteration.conversion --model {spec['base']} --revision {spec['base_rev']} "
                f"--output {base_arg} --device cuda:0 && "
            )
            base_flags = f'--base {base_arg}'
        else:
            base_flags = f"--base {base_arg}" + (f" --base-revision {spec['base_rev']}" if spec.get('base_rev') else '')

    tui_sh = (
        '#!/usr/bin/env bash\nset -euo pipefail\ncd /workspace/dissident\n'
        'exec python3 demo/tui_demo.py --gpu-url http://127.0.0.1:8766 "$@"\n'
    )
    remote = (
        'set -euo pipefail; cd /workspace/dissident; '
        'export HF_HOME=/workspace/hf_cache PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1; '
        f'python3 -m pip install -q --break-system-packages --no-cache-dir -r {req_file} rich; '
        f'{prep_step}'
        'cat > /workspace/tui.sh << "EOF"\n' + tui_sh + 'EOF\nchmod +x /workspace/tui.sh; '
        f"nohup python3 demo/gpu_backend.py {base_flags} --edited {spec['edited']} --port 8766 > /workspace/gpu_backend.log 2>&1 < /dev/null & "
        'echo "BACKEND_PID=$!"'
    )
    subprocess.run(ssh_base + [remote], check=True)
    mode_label = 'v2 only (--edited-only)' if edited_only else 'Base + v2 side-by-side'
    print('\n====================================================================')
    print(f'Pod {pod_id} ({chosen[0]}, ${chosen[1]}/hr) is loading {mode_label} into VRAM.')
    print(f'Wait ~60s for /health ready, then launch the split-pane TUI with ONE command:')
    print(f'\n  ssh -t -i ~/.ssh/runpod -p {port} {user}@{host} /workspace/tui.sh\n')
    print(f'When finished, terminate immediately:')
    print(f'  python demo/launch_friday_demo.py --terminate {pod_id}')
    print('====================================================================')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=list(TARGETS), default='gpt-oss-20b')
    p.add_argument('--edited-only', action='store_true', default=None, help='Load only the edited v2 checkpoint (default for >96 GB models)')
    p.add_argument('--side-by-side', action='store_true', help='Force loading both Base and v2 side-by-side')
    p.add_argument('--terminate', help='Terminate a Pod ID and verify 404')
    a = p.parse_args()
    if a.terminate:
        terminate_pod(a.terminate)
    else:
        eo = False if a.side_by_side else a.edited_only
        launch(a.model, edited_only=eo)


if __name__ == '__main__':
    main()
