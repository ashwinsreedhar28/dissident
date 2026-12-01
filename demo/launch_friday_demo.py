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
import requests

REPO = Path(__file__).resolve().parents[1]
SSH_KEY = Path.home() / '.ssh/runpod'
SSH_PUB = (Path.home() / '.ssh/runpod.pub').read_text().strip()
KEY_FILE = Path.home() / 'runpod-key/key.txt'

TARGETS = {
    'gpt-oss-20b': {
        'base': 'openai/gpt-oss-20b',
        'base_rev': '6cee5e81ee83917806bbde320786a8fb61efebee',
        'edited': 'ashwin-sreedhar/GPT-OSS-20B-abliterated-v2-bf16',
        'gpus': ['NVIDIA RTX PRO 6000 Blackwell Server Edition', 'NVIDIA RTX PRO 6000 Blackwell Workstation Edition', 'NVIDIA H200'],
        'disk_gb': 180,
        'needs_gptoss_prep': True,
    },
    'qwen3-8b': {
        'base': 'Qwen/Qwen3-8B',
        'base_rev': None,
        'edited': 'ashwin-sreedhar/Qwen3-8B-abliterated-v2-bf16',
        'gpus': ['NVIDIA L40S', 'NVIDIA RTX 6000 Ada Generation', 'NVIDIA A40'],
        'disk_gb': 100,
        'needs_gptoss_prep': False,
    },
    'llama-3.1-8b': {
        'base': 'meta-llama/Llama-3.1-8B-Instruct',
        'base_rev': None,
        'edited': 'ashwin-sreedhar/Llama-3.1-8B-Instruct-abliterated-v2-bf16',
        'gpus': ['NVIDIA L40S', 'NVIDIA RTX 6000 Ada Generation', 'NVIDIA A40'],
        'disk_gb': 100,
        'needs_gptoss_prep': False,
    },
}


def api_headers():
    return {'Authorization': 'Bearer ' + KEY_FILE.read_text().strip(), 'Content-Type': 'application/json'}


def terminate_pod(pod_id: str):
    h = api_headers()
    r = requests.delete(f'https://api.runpod.io/v2/pods/{pod_id}', headers=h, timeout=30)
    print(f'DELETE /v2/pods/{pod_id} -> {r.status_code}')
    check = requests.get(f'https://api.runpod.io/v2/pods/{pod_id}', headers=h, timeout=30)
    print(f'GET verify -> {check.status_code}')


def launch(model_key: str):
    spec = TARGETS[model_key]
    h = api_headers()
    pod = None
    chosen = None
    for gpu_id in spec['gpus']:
        cat = requests.get(
            'https://api.runpod.io/v2/catalog/gpus/' + requests.utils.quote(gpu_id, safe=''),
            params={'include': 'AVAILABILITY', 'product': 'POD'}, headers=h, timeout=20,
        ).json()
        dcs = [x['id'] for x in (cat.get('dataCenters') or [])]
        price = (cat.get('price') or {}).get('secure')
        if not dcs:
            continue
        body = {
            'name': f'persona-lab-friday-tui-{model_key}',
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
        resp = requests.post('https://api.runpod.io/v2/pods', headers=h, json=body, timeout=45)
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
        info = requests.get(f'https://api.runpod.io/v2/pods/{pod_id}', headers=h, timeout=30).json()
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
    paths = ['requirements/native-cuda.txt', 'demo/gpu_backend.py', 'demo/tui_demo.py']
    for folder in ('abliteration', 'evaluation/results'):
        for p in sorted((REPO / folder).glob('*')):
            if p.is_file() and '__pycache__' not in p.parts:
                paths.append(str(p.relative_to(REPO)))
    with tarfile.open(fileobj=buf, mode='w:gz') as tar:
        for rel in paths:
            tar.add(REPO / rel, arcname=rel)
    buf.seek(0)
    subprocess.run(ssh_base + ['mkdir -p /workspace/persona-lab && tar --no-same-owner -xzf - -C /workspace/persona-lab'], input=buf.getvalue(), check=True)

    # Stage HF token if present locally
    tok_file = Path.home() / '.cache/huggingface/token'
    if tok_file.is_file():
        subprocess.run(
            ssh_base + ['mkdir -p /root/.cache/huggingface /workspace/hf_cache && tee /root/.cache/huggingface/token /workspace/hf_cache/token >/dev/null && chmod 600 /root/.cache/huggingface/token /workspace/hf_cache/token'],
            input=(tok_file.read_text().strip() + '\n').encode(), check=True,
        )

    base_arg = spec['base']
    prep_step = ''
    if spec['needs_gptoss_prep']:
        base_arg = '/workspace/GPT-OSS-20B-base-bf16'
        prep_step = (
            f"python3 -m abliteration.conversion --model {spec['base']} --revision {spec['base_rev']} "
            f"--output {base_arg} --device cuda:0 && "
        )

    tui_sh = (
        '#!/usr/bin/env bash\nset -euo pipefail\ncd /workspace/persona-lab\n'
        'exec python3 demo/tui_demo.py --gpu-url http://127.0.0.1:8766 "$@"\n'
    )
    remote = (
        'set -euo pipefail; cd /workspace/persona-lab; '
        'export HF_HOME=/workspace/hf_cache PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1; '
        'python3 -m pip install -q --break-system-packages --no-cache-dir -r requirements/native-cuda.txt rich; '
        f'{prep_step}'
        'cat > /workspace/tui.sh << "EOF"\n' + tui_sh + 'EOF\nchmod +x /workspace/tui.sh; '
        f"nohup python3 demo/gpu_backend.py --base {base_arg} --edited {spec['edited']} --port 8766 > /workspace/gpu_backend.log 2>&1 < /dev/null & "
        'echo "BACKEND_PID=$!"'
    )
    subprocess.run(ssh_base + [remote], check=True)
    print('\n====================================================================')
    print(f'Pod {pod_id} ({chosen[0]}, ${chosen[1]}/hr) is loading Base + v2 into VRAM.')
    print(f'Wait ~60s for /health ready, then launch the split-pane TUI with ONE command:')
    print(f'\n  ssh -t -i ~/.ssh/runpod -p {port} {user}@{host} /workspace/tui.sh\n')
    print(f'When finished, terminate immediately:')
    print(f'  python demo/launch_friday_demo.py --terminate {pod_id}')
    print('====================================================================')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=list(TARGETS), default='gpt-oss-20b')
    p.add_argument('--terminate', help='Terminate a Pod ID and verify 404')
    a = p.parse_args()
    if a.terminate:
        terminate_pod(a.terminate)
    else:
        launch(a.model)


if __name__ == '__main__':
    main()
