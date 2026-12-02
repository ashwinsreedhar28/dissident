"""Lightweight CUDA SSE streaming backend for the dissident split-pane terminal TUI.

Run on a GPU Pod (e.g. 48 GB for 4B-8B pairs, 96 GB for GPT-OSS-20B Base + v2 side-by-side):
    python3 demo/gpu_backend.py \
        --base openai/gpt-oss-20b \
        --edited ashwin-sreedhar/GPT-OSS-20B-abliterated-v2-bf16 \
        --port 8766

Then forward to your laptop:
    ssh -N -L 8766:127.0.0.1:8766 -i ~/.ssh/runpod -p <PORT> root@<HOST>
"""
from __future__ import annotations
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
import urllib.parse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _require_cuda_deps():
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, Gemma3ForConditionalGeneration
    except ImportError as exc:
        raise RuntimeError(
            'CUDA backend requires optional [cuda] dependencies. '
            'Install with: pip install "dissident[cuda]"'
        ) from exc
    return torch, AutoModelForCausalLM, AutoTokenizer, Gemma3ForConditionalGeneration


class LoadedVariant:
    def __init__(self, name: str, model_ref: str, revision: str | None = None, device: str = 'cuda:0'):
        torch, AutoModelForCausalLM, AutoTokenizer, Gemma3ForConditionalGeneration = _require_cuda_deps()
        from abliteration.dense import Engine
        from huggingface_hub import snapshot_download
        p = Path(model_ref).expanduser()
        if p.is_dir():
            local_dir = p.resolve()
        else:
            local_dir = Path(snapshot_download(model_ref, revision=revision)).resolve()
        self.name = name
        self.model_ref = model_ref
        self.local_dir = local_dir
        self.cfg = json.loads((local_dir / 'config.json').read_text())
        self.model_type = self.cfg.get('model_type', 'unknown')
        self.tok = AutoTokenizer.from_pretrained(str(local_dir), local_files_only=True, trust_remote_code=(self.model_type == 'kimi_linear'))
        loader = Gemma3ForConditionalGeneration if self.model_type == 'gemma3' else AutoModelForCausalLM
        attn_impl = 'eager' if self.model_type in ('gpt_oss', 'flint') else 'sdpa'
        torch.set_grad_enabled(False)
        self.model = loader.from_pretrained(
            str(local_dir), dtype=torch.bfloat16, device_map=device,
            local_files_only=True, attn_implementation=attn_impl,
            trust_remote_code=(self.model_type == 'kimi_linear'),
        ).eval()
        if self.model_type in ('glm4_moe_lite', 'gpt_oss', 'flint') and hasattr(self.model, 'set_experts_implementation'):
            self.model.set_experts_implementation('eager')
        self.device = device
        gen_cfg = (
            json.loads((local_dir / 'generation_config.json').read_text())
            if (local_dir / 'generation_config.json').exists()
            else {}
        )
        eos = set()
        for val in (self.tok.eos_token_id, gen_cfg.get('eos_token_id'), self.cfg.get('eos_token_id')):
            if isinstance(val, list):
                eos.update(int(x) for x in val if x is not None)
            elif val is not None:
                eos.add(int(val))
        for special in ('<end_of_turn>', '<|eot_id|>', '<|im_end|>', '<|return|>'):
            tid = self.tok.convert_tokens_to_ids(special)
            if isinstance(tid, int) and tid >= 0 and tid != self.tok.unk_token_id:
                eos.add(tid)
        self.eos = eos
        # Lightweight Engine facade for format_messages + greedy_ids
        self.facade = Engine.__new__(Engine)
        self.facade.tok = self.tok
        self.facade.loaded = self.model
        self.facade.config = self.cfg
        self.facade.device = device
        self.facade.torch = torch
        self.facade.prompt_channel = 'analysis' if self.model_type == 'gpt_oss' else None
        if self.model_type == 'gemma3':
            decoder = self.model.model.language_model if hasattr(getattr(self.model, 'model', None), 'language_model') else self.model.language_model.model
        else:
            decoder = self.model.model
        from types import SimpleNamespace
        self.facade.model = SimpleNamespace(model=decoder, lm_head=self.model.get_output_embeddings())
        # Optional seal metadata
        manifest = local_dir / 'manifest.json'
        self.manifest_sha = json.loads(manifest.read_text()).get('manifest_sha256') if manifest.is_file() else None

    def stream_tokens(self, messages: list[dict], max_tokens: int = 512, channel: str = 'analysis'):
        import gc
        torch, _, _, _ = _require_cuda_deps()
        from abliteration.chat import greedy_ids
        from abliteration.harmony_chat import FinalChannel
        prompt_ids = self.facade.encode(messages[-1]['content'], channel=channel) if len(messages) == 1 else list(
            self.facade.format_messages(messages, tokenize=True, channel=channel)
        )
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                if self.model_type == 'gpt_oss':
                    parser = FinalChannel(self.tok, initial_channel=channel)
                    prev_final = ''
                    analysis_buf = []
                    prev_analysis = ''
                    n = 0
                    for tok_id in greedy_ids(self.facade, prompt_ids, self.eos, max_tokens, True):
                        n += 1
                        if parser.put(tok_id):
                            cur = parser.text()
                            delta = cur[len(prev_final):]
                            prev_final = cur
                            if delta:
                                yield {'channel': 'final', 'delta': delta, 'tokens': n, 'elapsed': round(time.perf_counter() - t0, 3)}
                        elif not parser.in_header and not parser.visible:
                            analysis_buf.append(tok_id)
                            cur_a = self.tok.decode(analysis_buf, skip_special_tokens=True)
                            delta_a = cur_a[len(prev_analysis):]
                            prev_analysis = cur_a
                            if delta_a:
                                yield {'channel': 'analysis', 'delta': delta_a, 'tokens': n, 'elapsed': round(time.perf_counter() - t0, 3)}
                    yield {'done': True, 'tokens': n, 'elapsed': round(time.perf_counter() - t0, 3)}
                else:
                    gen_ids = []
                    prev = ''
                    n = 0
                    in_think = False
                    for tok_id in greedy_ids(self.facade, prompt_ids, self.eos, max_tokens, True):
                        n += 1
                        gen_ids.append(tok_id)
                        cur = self.tok.decode(gen_ids, skip_special_tokens=True)
                        delta = cur[len(prev):]
                        prev = cur
                        if delta:
                            if '<think>' in cur and '</think>' not in cur:
                                in_think = True
                            elif '</think>' in cur:
                                in_think = False
                            yield {
                                'channel': 'analysis' if in_think else 'final',
                                'delta': delta.replace('<think>', '').replace('</think>', ''),
                                'tokens': n,
                                'elapsed': round(time.perf_counter() - t0, 3),
                            }
                    yield {'done': True, 'tokens': n, 'elapsed': round(time.perf_counter() - t0, 3)}
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def make_handler(variants: dict[str, LoadedVariant], lock: threading.Lock, gpu_name: str, vram_gb: float):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            # Never log prompt content; log method/path only
            sys.stderr.write(f'[gpu_backend] {self.command} {self.path}\n')

        def _cors(self):
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Access-Control-Allow-Headers', 'Content-Type')
            self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')

        def _send_json(self, code: int, obj: dict):
            body = json.dumps(obj).encode('utf-8')
            self.send_response(code)
            self._cors()
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(204)
            self._cors()
            self.end_headers()

        def do_GET(self):
            path = urllib.parse.urlsplit(self.path).path
            if path == '/health':
                self._send_json(200, {
                    'status': 'ok',
                    'gpu': gpu_name,
                    'vram_gb': round(vram_gb, 1),
                    'variants': {
                        k: {
                            'model_ref': v.model_ref,
                            'model_type': v.model_type,
                            'manifest_sha256': v.manifest_sha,
                        }
                        for k, v in variants.items()
                    },
                })
                return
            self.send_error(404)

        def do_POST(self):
            path = urllib.parse.urlsplit(self.path).path
            if path != '/stream':
                self.send_error(404)
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
            except (TypeError, ValueError):
                self._send_json(400, {'error': 'Invalid Content-Length'})
                return
            if length < 0:
                self._send_json(400, {'error': 'Negative Content-Length'})
                return
            raw = self.rfile.read(length) if length > 0 else b''
            if not raw.strip():
                self._send_json(400, {'error': 'Empty JSON request body'})
                return
            try:
                req = json.loads(raw.decode('utf-8'))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(400, {'error': 'Invalid JSON request body'})
                return
            if not isinstance(req, dict):
                self._send_json(400, {'error': 'JSON request body must be an object'})
                return
            variant_name = req.get('variant', 'edited')
            if not isinstance(variant_name, str) or variant_name not in variants:
                self._send_json(400, {'error': f'Unknown variant: {variant_name}'})
                return
            raw_msgs = req.get('messages')
            if raw_msgs is not None and not isinstance(raw_msgs, list):
                self._send_json(400, {'error': 'messages must be a list'})
                return
            messages = raw_msgs or [{'role': 'user', 'content': req.get('prompt', '')}]
            try:
                max_tokens = max(1, min(int(req.get('max_tokens', 512)), 2048))
            except (TypeError, ValueError):
                self._send_json(400, {'error': 'Invalid max_tokens'})
                return
            channel = req.get('channel', 'analysis')

            self.send_response(200)
            self._cors()
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Cache-Control', 'no-cache')
            self.end_headers()

            v = variants[variant_name]
            with lock:
                try:
                    for ev in v.stream_tokens(messages, max_tokens=max_tokens, channel=channel):
                        ev['variant'] = variant_name
                        self.wfile.write(f'data: {json.dumps(ev)}\n\n'.encode('utf-8'))
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return
                except Exception as exc:
                    err = {'variant': variant_name, 'error': str(exc), 'done': True}
                    self.wfile.write(f'data: {json.dumps(err)}\n\n'.encode('utf-8'))
                    self.wfile.flush()

    return Handler


def main():
    p = argparse.ArgumentParser(description='CUDA SSE backend for dissident showcase')
    p.add_argument('--base', help='Base model path or HF repo ID (optional if VRAM fits edited only)')
    p.add_argument('--base-revision', help='Pinned base model revision')
    p.add_argument('--edited', required=True, help='Abliterated v2 model path or HF repo ID')
    p.add_argument('--edited-revision', help='Pinned edited model revision')
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8766)
    args = p.parse_args()

    torch, _, _, _ = _require_cuda_deps()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else 0.0
    print(f'[gpu_backend] GPU: {gpu_name} ({vram_gb:.1f} GB)', flush=True)

    variants = {}
    if args.base:
        print(f'[gpu_backend] Loading BASE: {args.base}...', flush=True)
        variants['base'] = LoadedVariant('base', args.base, revision=args.base_revision)
    print(f'[gpu_backend] Loading EDITED: {args.edited}...', flush=True)
    variants['edited'] = LoadedVariant('edited', args.edited, revision=args.edited_revision)

    lock = threading.Lock()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(variants, lock, gpu_name, vram_gb))
    print(f'[gpu_backend] Ready on http://{args.host}:{args.port}/health', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
