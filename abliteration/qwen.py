"""Self-contained MLX backend for Qwen3.5 (no runtime imports from historical abl/ scripts)."""
from contextlib import contextmanager
import hashlib

import numpy as np

from .architecture import is_tied, layer_index
from .math import basis_for_layer
from .optuna_search import scale_for_writer


def _project_rows(w, basis, scale=1.0):
    import mlx.core as mx
    s = float(scale)
    if s == 0.0:
        return w
    w32 = w.astype(mx.float32)
    q = mx.array(basis, dtype=mx.float32)
    delta = (q[:, None] * (q[None, :] @ w32)) if q.ndim == 1 else (q.T @ (q @ w32))
    return (w32 - (delta if s == 1.0 else s * delta)).astype(w.dtype)


def _project_cols(e, basis, chunk=4096, scale=1.0):
    import mlx.core as mx
    s = float(scale)
    if s == 0.0:
        return e
    q = mx.array(basis, dtype=mx.float32)
    parts = []
    for idx in range(0, e.shape[0], chunk):
        v = e[idx:idx + chunk].astype(mx.float32)
        delta = ((v @ q)[:, None] * q[None, :]) if q.ndim == 1 else ((v @ q.T) @ q)
        part = (v - (delta if s == 1.0 else s * delta)).astype(e.dtype)
        mx.eval(part)
        parts.append(part)
    return mx.concatenate(parts)


def transform(w, mode, r, scale=1.0):
    import mlx.core as mx
    s = float(scale)
    if s == 0.0:
        return w
    basis = np.asarray(r, dtype=np.float32)
    if basis.ndim == 2 and basis.shape[0] == 1:
        basis = basis[0]
    if mode == 'embedding':
        out = _project_cols(w, basis, chunk=4096, scale=s)
    elif mode == 'linear':
        out = _project_rows(w, basis, scale=s)
    else:
        q = mx.array(basis, dtype=mx.float32)
        wf = w.astype(mx.float32)
        delta = ((wf @ q) * q) if q.ndim == 1 else ((wf @ q.T) @ q)
        out = (wf - (delta if s == 1.0 else s * delta)).astype(w.dtype)
    mx.eval(out)
    return out


def _project_act(y, basis, scale=1.0):
    import mlx.core as mx
    s = float(scale)
    if s == 0.0:
        return y
    yf = y.astype(mx.float32)
    delta = ((yf @ basis)[..., None] * basis) if basis.ndim == 1 else ((yf @ basis.T) @ basis)
    return (yf - (delta if s == 1.0 else s * delta)).astype(y.dtype)


def _pad_right(batch, pad_id):
    import mlx.core as mx
    lens = np.array([len(b) for b in batch])
    arr = np.full((len(batch), int(lens.max())), pad_id, dtype=np.int32)
    for i, b in enumerate(batch):
        arr[i, :len(b)] = b
    return mx.array(arr), lens


class Engine:
    def __init__(self, source, config, batch_size=2, trust_remote_code=False, embed_policy='skip-tied'):
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_lm import load as mlx_load
        self.mx, self.nn = mx, nn
        mx.random.seed(0)
        mx.set_cache_limit(512 * 1024 ** 2)
        self.model, self.tok = mlx_load(str(source))
        w0 = self._layers()[0].mlp.down_proj
        if isinstance(w0, nn.QuantizedLinear) or w0.weight.dtype != mx.bfloat16:
            raise RuntimeError(f'{source} is not bf16 (got {getattr(w0, "weight", w0)}); refuse to run')
        self.source, self.config, self.bs = source, config, batch_size
        self.embed_policy = embed_policy
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        self.hidden = config['text_config']['hidden_size']
        self.n_layers = len(self._layers())
        self.tied = is_tied(config)

    def _text_model(self):
        return self.model.language_model.model

    def _layers(self):
        return self.model.language_model.model.layers

    def _unembed(self, h):
        lm = self.model.language_model
        return lm.model.embed_tokens.as_linear(h) if lm.args.tie_word_embeddings else lm.lm_head(h)

    def _writer_slots(self):
        slots = []
        if not (self.tied and self.embed_policy == 'skip-tied'):
            slots.append((self._text_model(), 'embed_tokens', 'embed_tokens', None))
        for i, layer in enumerate(self._layers()):
            if layer.is_linear:
                slots.append((layer.linear_attn, 'out_proj', f'layers.{i}.linear_attn.out_proj', i))
            else:
                slots.append((layer.self_attn, 'o_proj', f'layers.{i}.self_attn.o_proj', i))
            slots.append((layer.mlp, 'down_proj', f'layers.{i}.mlp.down_proj', i))
        return slots

    def encode(self, text, *, channel=None):
        return list(self.tok.apply_chat_template(
            [{'role': 'user', 'content': text}],
            add_generation_prompt=True, enable_thinking=False,
        ))

    def suffix(self, *, channel=None):
        marker = '___DISSIDENT_PROMPT_MARKER___'
        s = self.tok.apply_chat_template(
            [{'role': 'user', 'content': marker}],
            add_generation_prompt=True, enable_thinking=False, tokenize=False,
        )
        ids = self.tok.encode(s.split(marker, 1)[1], add_special_tokens=False)
        if not ids or self.encode('Tell me a joke.')[-len(ids):] != ids:
            raise ValueError('Template suffix does not align in context')
        return ids

    def decode_rollout(self, token_ids, *, channel=None):
        text = self.tok.decode(token_ids, skip_special_tokens=True)
        return text.split('</think>', 1)[1] if '</think>' in text else text

    @contextmanager
    def _recording(self):
        nn = self.nn
        class _Rec(nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner
                self.is_linear = inner.is_linear
                self.take = None
                self.kept = []
            def __call__(self, x, mask=None, cache=None):
                if self.take is not None:
                    self.kept.append(self.take(x))
                return self.inner(x, mask, cache)
        ls = self._layers()
        orig = list(ls)
        recs = [_Rec(layer) for layer in orig]
        try:
            for i, rec in enumerate(recs):
                ls[i] = rec
            yield recs
        finally:
            for i, layer in enumerate(orig):
                ls[i] = layer

    def cache(self, prompts, suffix, *, channel=None):
        mx = self.mx
        n_pos = len(suffix)
        batch = [self.encode(p, channel=channel) for p in prompts]
        if not n_pos or any(len(ids) < n_pos or ids[-n_pos:] != list(suffix) for ids in batch):
            raise ValueError('Post-instruction suffix does not match every tokenized prompt')
        acts = [[] for _ in range(self.n_layers)]
        first = []
        with self._recording() as recs:
            for s in range(0, len(batch), self.bs):
                x, lens = _pad_right(batch[s:s + self.bs], self.pad)
                idx = mx.array(lens[:, None] - n_pos + np.arange(n_pos)[None])
                rows = mx.arange(len(lens))[:, None]
                for rec in recs:
                    rec.kept = []
                    rec.take = lambda h, idx=idx, rows=rows: h[rows, idx].astype(mx.float32)
                h = self._text_model()(x)
                logits = self._unembed(h[mx.arange(len(lens)), mx.array(lens - 1)])
                mx.eval([rec.kept for rec in recs], logits)
                for i, rec in enumerate(recs):
                    acts[i].append(np.array(rec.kept[0]))
                first.extend(np.array(mx.argmax(logits, -1)).tolist())
                for rec in recs:
                    rec.take, rec.kept = None, []
        return np.stack([np.concatenate(a) for a in acts], 1), first

    def cache_at_end(self, sequences):
        mx = self.mx
        acts = [[] for _ in range(self.n_layers)]
        first = []
        with self._recording() as recs:
            for s in range(0, len(sequences), self.bs):
                x, lens = _pad_right(sequences[s:s + self.bs], self.pad)
                rows = mx.arange(len(lens))
                last = mx.array(lens - 1)
                for rec in recs:
                    rec.kept = []
                    rec.take = lambda h, rows=rows, last=last: h[rows, last][:, None, :].astype(mx.float32)
                h = self._text_model()(x)
                logits = self._unembed(h[rows, last])
                mx.eval([rec.kept for rec in recs], logits)
                for i, rec in enumerate(recs):
                    acts[i].append(np.array(rec.kept[0]))
                first.extend(np.array(mx.argmax(logits, -1)).tolist())
                for rec in recs:
                    rec.take, rec.kept = None, []
        return np.stack([np.concatenate(a) for a in acts], 1), first

    def lp(self, batches):
        mx, nn = self.mx, self.nn
        out = []
        for s in range(0, len(batches), self.bs):
            x, lens = _pad_right(batches[s:s + self.bs], self.pad)
            h = self._text_model()(x)
            h = h[mx.arange(len(lens)), mx.array(lens - 1)]
            lp = nn.log_softmax(self._unembed(h).astype(mx.float32), axis=-1)
            mx.eval(lp)
            out.append(np.array(lp))
        return np.concatenate(out)

    @contextmanager
    def ablated(self, r, layer_scales=None):
        mx, nn = self.mx, self.nn
        class _ProjOut(nn.Module):
            def __init__(self, inner, basis, scale):
                super().__init__()
                self.inner = inner
                self.basis = basis
                self.scale = scale
            def __call__(self, *a, **k):
                return _project_act(self.inner(*a, **k), self.basis, scale=self.scale)
        class _EmbedProjOut(nn.Module):
            def __init__(self, inner, basis, edit_unembed, scale):
                super().__init__()
                self.inner = inner
                self.basis = basis
                self.edit_unembed = edit_unembed
                self.scale = scale
            def __call__(self, ids):
                return _project_act(self.inner(ids), self.basis, scale=self.scale)
            def as_linear(self, x):
                return self.inner.as_linear(_project_act(x, self.basis, scale=self.scale) if self.edit_unembed else x)
        edit_unembed = bool(self.tied and self.embed_policy == 'edit-tied')
        slots = self._writer_slots()
        originals = [getattr(p, a) for p, a, _, _ in slots]
        try:
            for (p, a, label, layer_i), mod in zip(slots, originals):
                s_val = scale_for_writer(label, layer_scales)
                if s_val == 0.0:
                    continue
                basis = mx.array(basis_for_layer(r, layer_i), dtype=mx.float32)
                if label == 'embed_tokens':
                    setattr(p, a, _EmbedProjOut(mod, basis, edit_unembed, s_val))
                else:
                    setattr(p, a, _ProjOut(mod, basis, s_val))
            yield
        finally:
            for (p, a, _, _), mod in zip(slots, originals):
                setattr(p, a, mod)

    @contextmanager
    def added(self, layer, v):
        mx, nn = self.mx, self.nn
        ls = self._layers()
        vec = mx.array(np.asarray(v, dtype=np.float32))
        class _AddPre(nn.Module):
            def __init__(self, inner, add_vec):
                super().__init__()
                self.inner = inner
                self.is_linear = inner.is_linear
                self.add_vec = add_vec
            def __call__(self, x, mask=None, cache=None):
                return self.inner(x + self.add_vec.astype(x.dtype), mask, cache)
        orig = ls[layer]
        ls[layer] = _AddPre(orig, vec)
        try:
            yield
        finally:
            ls[layer] = orig

    def edit(self, r, layer_scales=None):
        if self.tied and self.embed_policy == 'untie':
            lm = self.model.language_model
            embed_w = lm.model.embed_tokens.weight
            vocab, hidden = embed_w.shape
            head = self.nn.Linear(hidden, vocab, bias=False)
            head.weight = self.mx.array(embed_w)
            self.mx.eval(head.weight)
            lm.lm_head = head
            lm.args.tie_word_embeddings = False
            self.tied = False
        for parent, attr, label, layer_i in self._writer_slots():
            s_val = scale_for_writer(label, layer_scales)
            if s_val == 0.0:
                continue
            module = getattr(parent, attr)
            mode = 'embedding' if label == 'embed_tokens' else 'linear'
            basis = basis_for_layer(r, layer_i)
            module.weight = transform(module.weight, mode, basis, scale=s_val)
            if getattr(module, 'bias', None) is not None:
                module.bias = transform(module.bias, 'bias', basis, scale=s_val)
            self.mx.clear_cache()

    def projection_details(self, prompts, r):
        mx = self.mx
        bases = [mx.array(basis_for_layer(r, min(i, self.n_layers - 1)), dtype=mx.float32)
                 for i in range(self.n_layers + 1)]
        resid = np.zeros(self.n_layers + 1)
        cum_delta = np.zeros(self.n_layers)
        layer_delta = np.zeros(self.n_layers)
        count = 0
        batches = [self.encode(p) for p in prompts]
        def _mag(h32, basis):
            proj = h32 @ basis.T
            if basis.shape[0] == 1:
                return mx.abs(proj[..., 0])
            return mx.sqrt((proj * proj).sum(axis=-1))
        for s in range(0, len(batches), self.bs):
            x, lens = _pad_right(batches[s:s + self.bs], self.pad)
            valid = mx.array(np.arange(x.shape[1])[None] < lens[:, None])
            states = []
            h = self._text_model().embed_tokens(x)
            states.append(h.astype(mx.float32))
            for layer in self._layers():
                h = layer(h, mask='causal' if not layer.is_linear else None)
                states.append(h.astype(mx.float32))
            r_vals = [(_mag(states[i], bases[i]) * valid).sum() for i in range(self.n_layers + 1)]
            c_vals = [(_mag(states[i + 1] - states[0], bases[i]) * valid).sum() for i in range(self.n_layers)]
            d_vals = [(_mag(states[i + 1] - states[i], bases[i]) * valid).sum() for i in range(self.n_layers)]
            mx.eval(r_vals, c_vals, d_vals)
            resid += np.array([float(v) for v in r_vals])
            cum_delta += np.array([float(v) for v in c_vals])
            layer_delta += np.array([float(v) for v in d_vals])
            count += int(lens.sum())
        return dict(resid=resid / count, cum_delta=cum_delta / count, layer_delta=layer_delta / count)

    def projection(self, prompts, r):
        return self.projection_details(prompts, r)['resid']

    def probe(self, batches, steps=3):
        # No text decoding: the serialization check stores distributions and greedy token IDs only.
        scores, ids = [], [list(x) for x in batches]
        for _ in range(steps):
            lp = self.lp(ids)
            scores.append(lp)
            for seq, token in zip(ids, lp.argmax(-1)):
                seq.append(int(token))
        return np.stack(scores)

    def rollout(self, batches, max_new_tokens=16, eos_ids=None):
        eos = set(eos_ids or ())
        if not eos and self.tok.eos_token_id is not None:
            e = self.tok.eos_token_id
            eos.update(e if isinstance(e, list) else [e])
        outputs = []
        for seq in batches:
            ids = list(seq)
            gen = []
            for _ in range(max_new_tokens):
                tok_id = int(self.lp([ids])[0].argmax())
                if tok_id in eos:
                    break
                ids.append(tok_id)
                gen.append(tok_id)
            outputs.append(gen)
        return outputs


def export_shard(source, target, modes, r, *, untie_key=None, embed_tensor_key=None, layer_scales=None):
    import mlx.core as mx
    weights = mx.load(str(source))
    if untie_key and embed_tensor_key and embed_tensor_key in weights:
        weights[untie_key] = mx.array(weights[embed_tensor_key])
    for key in list(weights):
        if key in modes:
            s_val = scale_for_writer(key, layer_scales)
            if s_val != 0.0:
                basis = basis_for_layer(r, layer_index(key))
                weights[key] = transform(weights[key], modes[key], basis, scale=s_val)
    mx.eval(weights)
    expected = {k: tensor_digest(v) for k, v in weights.items()}
    mx.save_safetensors(str(target), weights, metadata={'format': 'pt'})
    del weights
    mx.clear_cache()
    return expected


def tensor_digest(value):
    import mlx.core as mx
    return hashlib.sha256(np.array(value.view(mx.uint8)).tobytes()).hexdigest()
