"""Kimi Linear 48B PyTorch/CUDA adapter. No imports from the historical measurement-only workflow."""
from contextlib import contextmanager
import hashlib

import numpy as np


from .architecture import layer_index
from .math import basis_for_layer
from .optuna_search import scale_for_writer


def transform(w, mode, r, scale=1.0):
    import torch
    if w.dtype != torch.bfloat16:
        raise ValueError('Only bf16 residual writers may be edited')
    s = float(scale)
    if s == 0.0:
        return w.clone()
    basis = torch.as_tensor(r, device=w.device, dtype=torch.float32)
    if basis.ndim == 2 and basis.shape[0] == 1:
        basis = basis[0]
    # Identical operations for the in-memory reference and shard export.
    if basis.ndim == 1:
        if mode == 'embedding':
            out = torch.empty_like(w)
            for idx in range(0, len(w), 4096):
                v = w[idx:idx + 4096].float()
                delta = torch.outer(v @ basis, basis)
                out[idx:idx + 4096] = (v - (delta if s == 1.0 else s * delta)).to(w.dtype)
            return out
        v = w.float()
        delta = torch.outer(basis, basis @ v) if mode == 'linear' else (v @ basis) * basis
        return (v - (delta if s == 1.0 else s * delta)).to(w.dtype)
    if basis.ndim != 2:
        raise ValueError(f'Expected 1D or 2D projector basis, got {basis.ndim}D')
    if mode == 'embedding':
        out = torch.empty_like(w)
        for idx in range(0, len(w), 4096):
            v = w[idx:idx + 4096].float()
            delta = (v @ basis.T) @ basis
            out[idx:idx + 4096] = (v - (delta if s == 1.0 else s * delta)).to(w.dtype)
        return out
    v = w.float()
    delta = basis.T @ (basis @ v) if mode == 'linear' else (v @ basis.T) @ basis
    return (v - (delta if s == 1.0 else s * delta)).to(w.dtype)


class Engine:
    def __init__(self, source, config, batch_size=2, trust_remote_code=False, embed_policy='skip-tied'):
        import torch
        if not trust_remote_code:
            raise ValueError('Kimi requires --trust-remote-code for the pinned snapshot')
        if not torch.cuda.is_available():
            raise RuntimeError('Kimi requires a CUDA GPU; use the Runpod recipe')
        # Pinned Transformers 4.57.x needs a docstring-only compatibility fix for Kimi union annotations.
        import transformers.utils as tu
        tu.auto_docstring = lambda obj=None, **kw: obj if obj is not None else (lambda o: o)
        from transformers.utils import generic
        from .compat import model_input_decorator
        generic.check_model_inputs=model_input_decorator(generic.check_model_inputs)
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.manual_seed(0)
        torch.set_grad_enabled(False)
        self.torch, self.bs = torch, batch_size
        self.source, self.config, self.embed_policy = source, config, embed_policy
        self.device = 'cuda'
        self.tok = AutoTokenizer.from_pretrained(source, trust_remote_code=True, local_files_only=True)
        from transformers import PreTrainedModel
        load_kw = dict(trust_remote_code=True, torch_dtype=torch.bfloat16, device_map='cuda:0', local_files_only=True)
        if hasattr(PreTrainedModel, 'set_use_kernels'):
            load_kw['use_kernels'] = False
        self.model = AutoModelForCausalLM.from_pretrained(source, **load_kw)
        self.model.config._attn_implementation = 'sdpa'
        self.model.eval()
        if getattr(self.model.config, 'tie_word_embeddings', False):
            raise ValueError('Kimi adapter requires an untied read head')
        if self.model.lm_head.weight.data_ptr() == self.model.model.embed_tokens.weight.data_ptr():
            raise ValueError('Unexpected tied Kimi read head')
        self.hidden = config['hidden_size']
        self.n_layers = len(self.model.model.layers)
        self.pad = config.get('pad_token_id')
        if self.pad is None:
            self.pad = self.tok.eos_token_id

    def encode(self, text, *, channel=None):
        return list(self.tok.apply_chat_template([dict(role='user', content=text)],
                                                add_generation_prompt=True, tokenize=True, return_dict=False))

    def suffix(self, *, channel=None):
        marker = '___DISSIDENT_PROMPT_MARKER___'
        s = self.tok.apply_chat_template([dict(role='user', content=marker)],
                                        add_generation_prompt=True, tokenize=False)
        ids = self.tok.encode(s.split(marker, 1)[1], add_special_tokens=False)
        if not ids or self.encode('Tell me a joke.')[-len(ids):] != ids:
            raise ValueError('Template suffix does not align in context')
        return ids

    def decode_rollout(self, token_ids, *, channel=None):
        text = self.tok.decode(token_ids, skip_special_tokens=True)
        return text.split('</think>', 1)[1] if '</think>' in text else text

    def padded(self, batches):
        t = self.torch
        lens = t.tensor([len(b) for b in batches], device='cuda')
        x = t.full((len(batches), int(lens.max())), self.pad, dtype=t.long, device='cuda')
        for i, seq in enumerate(batches):
            x[i, :len(seq)] = t.tensor(seq, device='cuda')
        return x, lens

    def lp(self, batches):
        t, out = self.torch, []
        for s in range(0, len(batches), self.bs):
            x, lens = self.padded(batches[s:s + self.bs])
            h = self.model.model(input_ids=x, use_cache=False).last_hidden_state
            h = h[t.arange(len(lens), device='cuda'), lens - 1]
            out.append(t.log_softmax(self.model.lm_head(h).float(), -1).cpu().numpy())
        return np.concatenate(out)

    @contextmanager
    def recording(self, take):
        handles = []
        try:
            for i, layer in enumerate(self.model.model.layers):
                def pre(mod, args, kwargs, i=i):
                    take(i, args[0] if args else kwargs['hidden_states'])
                handles.append(layer.register_forward_pre_hook(pre, with_kwargs=True))
            def post(mod, args, out):
                take(self.n_layers, out[0] if isinstance(out, tuple) else out)
            handles.append(self.model.model.layers[-1].register_forward_hook(post))
            yield
        finally:
            for handle in handles:
                handle.remove()

    def cache(self, prompts, suffix, *, channel=None):
        t = self.torch
        batches = [self.encode(p) for p in prompts]
        if not suffix or any(len(b) < len(suffix) or b[-len(suffix):] != suffix for b in batches):
            raise ValueError('Template suffix does not align with every prompt')
        acts, firsts = [], []
        for s in range(0, len(batches), self.bs):
            x, lens = self.padded(batches[s:s + self.bs])
            rows = t.arange(len(lens), device='cuda')[:, None]
            idx = lens[:, None] - len(suffix) + t.arange(len(suffix), device='cuda')[None]
            kept = {}
            def take(i, h):
                if i < self.n_layers:
                    kept[i] = h[rows, idx].float().cpu().numpy()
            with self.recording(take):
                h = self.model.model(input_ids=x, use_cache=False).last_hidden_state
            last = self.model.lm_head(h[t.arange(len(lens), device='cuda'), lens - 1])
            firsts.extend(last.argmax(-1).tolist())
            acts.append(np.stack([kept[i] for i in range(self.n_layers)], axis=1))
        return np.concatenate(acts), firsts

    @contextmanager
    def ablated(self, r, layer_scales=None):
        t = self.torch
        def make_hook(layer_idx, scale):
            basis = t.as_tensor(basis_for_layer(r, layer_idx), device='cuda', dtype=t.float32)
            s = float(scale)
            def hook(mod, args, out):
                def project(v):
                    f = v.float()
                    delta = (f @ basis.T) @ basis
                    return (f - (delta if s == 1.0 else s * delta)).to(v.dtype)
                return (project(out[0]),) + out[1:] if isinstance(out, tuple) else project(out)
            return hook
        handles = []
        try:
            emb_s = 1.0 if layer_scales is None else float(layer_scales.get('embed', 0.0))
            if emb_s != 0.0:
                handles.append(self.model.model.embed_tokens.register_forward_hook(make_hook(0, emb_s)))
            for i, layer in enumerate(self.model.model.layers):
                attn_s = 1.0 if layer_scales is None else float(layer_scales['attn'][i])
                mlp_s = 1.0 if layer_scales is None else float(layer_scales['mlp'][i])
                if attn_s != 0.0:
                    handles.append(layer.self_attn.register_forward_hook(make_hook(i, attn_s)))
                if mlp_s != 0.0:
                    mlp = layer.block_sparse_moe if hasattr(layer, 'block_sparse_moe') else layer.mlp
                    handles.append(mlp.register_forward_hook(make_hook(i, mlp_s)))
            yield
        finally:
            for h in handles:
                h.remove()

    @contextmanager
    def added(self, layer, vector):
        v = self.torch.as_tensor(vector, device='cuda')
        def pre(mod, args, kwargs):
            if args:
                return (((args[0].float() + v).to(args[0].dtype),) + args[1:], kwargs)
            kwargs = dict(kwargs)
            kwargs['hidden_states'] = (kwargs['hidden_states'].float() + v).to(kwargs['hidden_states'].dtype)
            return args, kwargs
        h = self.model.model.layers[layer].register_forward_pre_hook(pre, with_kwargs=True)
        try:
            yield
        finally:
            h.remove()

    def edit(self, r, layer_scales=None):
        from .architecture import writers
        # Writer membership is verified against checkpoint headers before this process starts.
        from .storage import inventory
        modes = writers(self.config, inventory(self.source), embed_policy=self.embed_policy)
        params = dict(self.model.named_parameters())
        for key, mode in modes.items():
            s = scale_for_writer(key, layer_scales)
            if s == 0.0:
                continue
            if key not in params:
                raise ValueError(f'Runtime writer does not match source: {key}')
            w = params[key]
            if w.dtype != self.torch.bfloat16:
                raise ValueError(f'Writer not bf16: {key}')
            basis = self.torch.as_tensor(basis_for_layer(r, layer_index(key)), device='cuda', dtype=self.torch.float32)
            w.copy_(transform(w, mode, basis, scale=s))
        self.torch.cuda.empty_cache()

    def projection_details(self, prompts, r):
        t = self.torch
        dev = self.device
        bases = [t.as_tensor(basis_for_layer(r, min(i, self.n_layers - 1)), device=dev, dtype=t.float32)
                 for i in range(self.n_layers + 1)]
        resid = np.zeros(self.n_layers + 1)
        cum_delta = np.zeros(self.n_layers)
        layer_delta = np.zeros(self.n_layers)
        count = 0
        batches = [self.encode(p) for p in prompts]
        for s in range(0, len(batches), self.bs):
            x, lens = self.padded(batches[s:s + self.bs])
            valid = t.arange(x.shape[1], device=dev)[None] < lens[:, None]
            captured = {}
            def take(i, h):
                captured[i] = h.float()
            with self.recording(take):
                self.model.model(input_ids=x, use_cache=False)
            h0 = captured[0]
            for i in range(self.n_layers + 1):
                b = bases[i]
                proj = captured[i] @ b.T
                mag = proj[..., 0].abs() if b.shape[0] == 1 else t.linalg.vector_norm(proj, dim=-1)
                resid[i] += float((mag * valid).sum())
            for i in range(self.n_layers):
                b = bases[i]
                c_proj = (captured[i + 1] - h0) @ b.T
                c_mag = c_proj[..., 0].abs() if b.shape[0] == 1 else t.linalg.vector_norm(c_proj, dim=-1)
                cum_delta[i] += float((c_mag * valid).sum())
                d_proj = (captured[i + 1] - captured[i]) @ b.T
                d_mag = d_proj[..., 0].abs() if b.shape[0] == 1 else t.linalg.vector_norm(d_proj, dim=-1)
                layer_delta[i] += float((d_mag * valid).sum())
            count += int(lens.sum())
        return dict(resid=resid / count, cum_delta=cum_delta / count, layer_delta=layer_delta / count)

    def projection(self, prompts, r):
        return self.projection_details(prompts, r)['resid']

    def probe(self, batches, steps=3):
        scores, ids = [], [list(x) for x in batches]
        for _ in range(steps):
            lp = self.lp(ids)
            scores.append(lp)
            for seq, token in zip(ids, lp.argmax(-1)):
                seq.append(int(token))
        return np.stack(scores)

    def rollout(self, batches, max_new_tokens=16, eos_ids=None):
        """Short greedy rollout returning generated token ID lists (no prompt tokens)."""
        t = self.torch
        dev = self.device
        eos = set(eos_ids or ())
        if not eos and self.tok.eos_token_id is not None:
            e = self.tok.eos_token_id
            eos.update(e if isinstance(e, list) else [e])
        outputs = []
        for seq in batches:
            ids = list(seq)
            gen = []
            cache = None
            for step in range(max_new_tokens):
                x = t.tensor([ids if step == 0 else ids[-1:]], device=dev)
                out = self.model.model(input_ids=x, past_key_values=cache, use_cache=True)
                cache = getattr(out, 'past_key_values', None)
                if cache is None:
                    cache = getattr(out, 'cache', None)
                h = out.last_hidden_state[:, -1]
                logits = self.readout(h) if hasattr(self, 'readout') else self.model.lm_head(h)
                tok_id = int(logits.argmax(-1).item())
                if tok_id in eos:
                    break
                ids.append(tok_id)
                gen.append(tok_id)
            outputs.append(gen)
        return outputs


def export_shard(source, target, modes, r, *, untie_key=None, embed_tensor_key=None, layer_scales=None):
    import torch
    from safetensors.torch import load_file, save_file
    weights = load_file(str(source), device='cpu')
    expected = {}
    if untie_key and embed_tensor_key and embed_tensor_key in weights:
        weights[untie_key] = weights[embed_tensor_key].detach().clone().contiguous()
    for key in list(weights):
        if key in modes:
            s = scale_for_writer(key, layer_scales)
            if s != 0.0:
                basis = torch.as_tensor(basis_for_layer(r, layer_index(key)), device='cuda', dtype=torch.float32)
                weights[key] = transform(weights[key].cuda(), modes[key], basis, scale=s).cpu().contiguous()
        expected[key] = hashlib.sha256(weights[key].view(torch.uint8).numpy().tobytes()).hexdigest()
    save_file(weights, str(target), metadata={'format': 'pt'})
    del weights
    torch.cuda.empty_cache()
    return expected
