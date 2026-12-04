"""PyTorch adapters for Qwen3, Llama, normalization-aware Gemma3 and GLM MoE."""
from contextlib import contextmanager
import hashlib
from types import SimpleNamespace

import numpy as np

from .architecture import embed_key, is_tied, layer_index, normalization_scales, untied_lm_head_key, writers
from .kimi import Engine as KimiEngine, transform
from .math import basis_for_layer
from .optuna_search import scale_for_writer
from .storage import inventory


def weighted_norm_basis(r, norm_weight):
    """Return an orthonormal basis spanning row(Q * diag(1 + norm_weight)), or None if zero."""
    import torch
    basis = torch.as_tensor(r, device=norm_weight.device, dtype=torch.float32)
    gamma = 1.0 + norm_weight.float()
    if not torch.isfinite(gamma).all():
        raise ValueError('Nonfinite Gemma post-writer scale')
    if basis.ndim == 1 or (basis.ndim == 2 and basis.shape[0] == 1):
        vec = (basis[0] if basis.ndim == 2 else basis) * gamma
        norm = torch.linalg.vector_norm(vec)
        if not torch.isfinite(norm):
            raise ValueError('Nonfinite Gemma post-writer scale')
        if float(norm) < 1e-8:
            return None
        return vec / norm
    if basis.ndim != 2:
        raise ValueError(f'Expected 1D or 2D projector basis, got {basis.ndim}D')
    weighted = basis * gamma[None, :]
    if not torch.isfinite(weighted).all():
        raise ValueError('Nonfinite Gemma post-writer scale')
    _, s, vh = torch.linalg.svd(weighted, full_matrices=False)
    if not s.numel() or not torch.isfinite(s[0]) or float(s[0]) < 1e-8:
        return None
    keep = s > max(1e-8, 1e-8 * float(s[0]))
    if not bool(keep.any()):
        return None
    return vh[keep]


def project(w, mode, r, norm_weight=None, scale=1.0):
    """For Gemma y = diag(gamma) W x / RMS(Wx), enforce Q diag(gamma) W' = 0 (at scale=1.0).

    Projects W along orth(Q diag(gamma)), gamma = 1 + norm_weight, scaled by ``scale``.
    A scalar RMS denominator cannot recreate the removed coordinates. Selection therefore
    uses actual temporary weight edits, including the changed denominator.
    """
    import torch
    s = float(scale)
    if s == 0.0:
        return w.clone()
    if mode in ('expert_linear', 'expert_embedding'):
        if w.ndim != 3 or norm_weight is not None:
            raise ValueError('Expert projections require unnormalized [expert, out, in] tensors')
        return torch.stack([transform(expert, 'linear' if mode == 'expert_linear' else 'embedding', r, scale=s) for expert in w])
    if mode == 'expert_bias':
        if w.ndim != 2 or norm_weight is not None:
            raise ValueError('Expert biases require [expert, hidden] tensors')
        return transform(w, 'embedding', r, scale=s)
    if norm_weight is not None:
        r = weighted_norm_basis(r, norm_weight)
        if r is None:
            return w.clone()  # This writer's scaled outputs are already orthogonal to the subspace.
    return transform(w, mode, r, scale=s)


class Engine(KimiEngine):
    def __init__(self, source, config, batch_size=2, trust_remote_code=False, device='cuda:0',
                 embed_policy='skip-tied', prompt_channel=None, layer_band=None):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer, Gemma3ForConditionalGeneration
        if device.startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError('Dense bf16 adapter requires a CUDA GPU; CPU is an explicit small-test option')
        torch.set_grad_enabled(False)
        torch.manual_seed(0)
        if config['model_type'] == 'gemma3':
            loader = Gemma3ForConditionalGeneration
        elif config['model_type'] == 'qwen4_moe':
            loader = getattr(transformers, 'Qwen4MoeForConditionalGeneration', None)
            if loader is None:
                raise RuntimeError(
                    'Qwen4 MoE requires transformers >= 5.26.0 with Qwen4MoeForConditionalGeneration'
                )
        else:
            loader = AutoModelForCausalLM
        # Fail on tokenizer/config incompatibility before loading full model weights.
        self.tok = AutoTokenizer.from_pretrained(source, local_files_only=True)
        if not getattr(self.tok, 'chat_template', None):
            from pathlib import Path as _Path
            compat_tpl = _Path(source) / 'tokenizer-compat' / 'chat_template.jinja'
            if compat_tpl.is_file():
                self.tok.chat_template = compat_tpl.read_text(encoding='utf-8')
        from transformers import PreTrainedModel
        load_kw = dict(
            torch_dtype=torch.bfloat16,
            device_map=device,
            local_files_only=True,
            attn_implementation='eager' if config['model_type'] in ('gpt_oss','flint') else 'sdpa',
        )
        if hasattr(PreTrainedModel, 'set_use_kernels'):
            load_kw['use_kernels'] = False
        self.loaded = loader.from_pretrained(source, **load_kw)
        self.loaded.eval()
        if config['model_type'] in ('glm4_moe_lite','gpt_oss','flint','qwen4_moe'):
            if hasattr(self.loaded, 'set_experts_implementation'):
                self.loaded.set_experts_implementation('eager')
            elif config['model_type'] != 'qwen4_moe':
                raise RuntimeError('MoE adapters require the checked Transformers 5.21 native expert implementation')
        self.source, self.config, self.device = source, config, device
        self.embed_policy = embed_policy
        self.prompt_channel = prompt_channel
        self.torch, self.bs = torch, batch_size
        if config['model_type'] in ('gemma3', 'qwen4_moe'):
            if hasattr(getattr(self.loaded, 'model', None), 'language_model'):
                decoder = self.loaded.model.language_model
            elif hasattr(self.loaded, 'language_model'):
                decoder = self.loaded.language_model.model
            else:
                raise ValueError(f"Unsupported runtime {config['model_type']} layout")
        else:
            decoder = self.loaded.model
        head = self.loaded.get_output_embeddings()
        self.model = SimpleNamespace(model=decoder, lm_head=head)
        c = config.get('text_config', config)
        self.hidden, self.n_layers = c['hidden_size'], len(decoder.layers)
        self.hc_count = int(c.get('hc_count', 1))
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        if isinstance(self.pad, list):
            self.pad = self.pad[0]
        self.tied = head.weight.data_ptr() == decoder.embed_tokens.weight.data_ptr()
        declared = bool(getattr(decoder.config, 'tie_word_embeddings', False))
        if declared != self.tied:
            raise ValueError('Configured/runtime embedding tying differs')
        self.inv = inventory(source)
        self.layer_band = layer_band
        self.modes = writers(config, self.inv, embed_policy=embed_policy, layer_band=layer_band)
        self.scales = normalization_scales(config, self.inv)
        self.params = dict(self.loaded.named_parameters(remove_duplicate=False))
        self.paths = {}
        _shard_cache = {}
        try:
            for key in set(self.modes) | set(self.scales.values()):
                if config['model_type'] in ('glm4_moe_lite', 'flint', 'qwen4_moe'):
                    import re
                    match = re.fullmatch(r'((?:model\.language_model|model)\.layers\.\d+\.mlp\.experts)\.(\d+)\.down_proj\.weight', key)
                    if match:
                        packed = self.params.get(match[1] + '.down_proj')
                        if packed is None or packed.ndim != 3 or int(match[2]) >= packed.shape[0]:
                            raise ValueError(f'Missing native MoE expert slice: {key}')
                        view = packed[int(match[2])]
                        if list(view.shape) != self.inv[key]['shape']:
                            raise ValueError(f'Source/runtime MoE expert shape differs: {key}')
                        from safetensors import safe_open
                        from pathlib import Path
                        shard_path = str(Path(source) / self.inv[key]['shard'])
                        if shard_path not in _shard_cache:
                            _shard_cache[shard_path] = safe_open(shard_path, framework='pt', device='cpu')
                        original = _shard_cache[shard_path].get_tensor(key)
                        if not torch.equal(view.detach().cpu(), original):
                            raise ValueError(f'Native MoE expert conversion changed tensor values: {key}')
                        # A view edits the live packed parameter. Export retains the
                        # upstream independent-expert layout and all unedited tensors.
                        if key in self.params:
                            raise ValueError(f'Ambiguous native MoE parameter: {key}')
                        self.params[key] = view
                candidates = [key]
                if key.startswith('language_model.model.'):
                    candidates.append(key.replace('language_model.model.', 'model.language_model.', 1))
                if key.startswith('multi_modal_projector.'):
                    candidates.append('model.' + key)
                matches = [k for k in candidates if k in self.params]
                if len(matches) != 1:
                    raise ValueError(f'Source/runtime tensor mapping is ambiguous or absent: {key}')
                self.paths[key] = matches[0]
        finally:
            _shard_cache.clear()

    def format_messages(self, messages, *, tokenize=True, channel=None):
        active_channel = getattr(self, 'prompt_channel', None) if channel is None else channel
        if self.config['model_type'] == 'gpt_oss':
            target_channel = 'analysis' if active_channel is None else active_channel
            if target_channel not in ('analysis', 'final'):
                raise ValueError(f'Unsupported GPT-OSS prompt channel: {target_channel!r}')
            text = self.tok.apply_chat_template(messages, add_generation_prompt=True,
                tokenize=False, return_dict=False, reasoning_effort='low')
            for start, chan, message, end in (
                ('<|start|>', '<|channel|>', '<|message|>', '<|end|>'),
                ('<|im_start|>', '<|meta_sep|>', '<|im_sep|>', '<|im_end|>'),
            ):
                head = start + 'assistant'
                analysis_opened = head + chan + 'analysis' + message
                final_prefill = analysis_opened + end + head + chan + 'final' + message
                if text.endswith(head):
                    text += (chan + 'analysis' + message if target_channel == 'analysis'
                             else chan + 'analysis' + message + end + head + chan + 'final' + message)
                    break
                if text.endswith(head + chan + 'analysis'):
                    text += (message if target_channel == 'analysis'
                             else message + end + head + chan + 'final' + message)
                    break
                if text.endswith(analysis_opened):
                    if target_channel == 'final':
                        text += end + head + chan + 'final' + message
                    break
                if text.endswith(final_prefill):
                    break
            else:
                raise ValueError('Unrecognized GPT-OSS generation header')
            return self.tok.encode(text, add_special_tokens=False) if tokenize else text
        out = self.tok.apply_chat_template(messages,
            add_generation_prompt=True, tokenize=tokenize, return_dict=False, enable_thinking=False)
        if tokenize and not isinstance(out, list):
            if isinstance(out, dict) or (hasattr(out, '__getitem__') and 'input_ids' in out):
                out = out['input_ids']
            out = list(out)
        return out

    def encode(self, text, *, channel=None):
        return list(self.format_messages([dict(role='user', content=text)], channel=channel))

    def suffix(self, *, channel=None):
        marker = '___DISSIDENT_PROMPT_MARKER___'
        s = self.format_messages([dict(role='user', content=marker)], tokenize=False, channel=channel)
        ids = self.tok.encode(s.split(marker, 1)[1], add_special_tokens=False)
        if not ids or self.encode('Tell me a joke.', channel=channel)[-len(ids):] != ids:
            raise ValueError('Template suffix does not align in context')
        return ids

    def decode_rollout(self, token_ids, *, channel=None):
        if self.config['model_type'] == 'gpt_oss':
            from .harmony_chat import FinalChannel
            init = 'analysis' if channel is None else channel
            parser = FinalChannel(self.tok, initial_channel=init)
            for tok_id in token_ids:
                parser.put(int(tok_id))
            return parser.text()
        text = self.tok.decode(token_ids, skip_special_tokens=True)
        return text.split('</think>', 1)[1] if '</think>' in text else text

    def rollout(self, batches, max_new_tokens=16, eos_ids=None):
        """Batched left-padded greedy rollout respecting self.bs VRAM bounds."""
        if not hasattr(self.loaded, 'generate') or getattr(self.loaded, 'generation_config', None) is None:
            return super().rollout(batches, max_new_tokens=max_new_tokens, eos_ids=eos_ids)
        t = self.torch
        dev = self.device
        eos = set(eos_ids or ())
        if not eos:
            gen_cfg = getattr(self.loaded, 'generation_config', None)
            for e in (self.tok.eos_token_id, getattr(gen_cfg, 'eos_token_id', None)):
                if isinstance(e, (list, tuple, set)):
                    eos.update(int(x) for x in e if x is not None)
                elif e is not None:
                    eos.add(int(e))
        eos_list = sorted(eos) if eos else None
        rbs = max(1, int(self.bs))
        outputs = []
        with t.inference_mode():
            for s in range(0, len(batches), rbs):
                chunk = batches[s:s + rbs]
                ml = max(len(seq) for seq in chunk)
                x = t.full((len(chunk), ml), self.pad, dtype=t.long, device=dev)
                m = t.zeros((len(chunk), ml), dtype=t.long, device=dev)
                for i, seq in enumerate(chunk):
                    x[i, ml - len(seq):] = t.tensor(seq, dtype=t.long, device=dev)
                    m[i, ml - len(seq):] = 1
                out = self.loaded.generate(
                    input_ids=x, attention_mask=m, max_new_tokens=max_new_tokens,
                    do_sample=False, temperature=None, top_p=None, top_k=None,
                    eos_token_id=eos_list, pad_token_id=self.pad, use_cache=True,
                )
                for seq in out[:, ml:].tolist():
                    gen = []
                    for tid in seq:
                        if tid in eos:
                            break
                        gen.append(int(tid))
                    outputs.append(gen)
        return outputs

    def padded(self, batches):
        t = self.torch
        lens = t.tensor([len(b) for b in batches], device=self.device)
        x = t.full((len(batches), int(lens.max())), self.pad, dtype=t.long, device=self.device)
        for i, seq in enumerate(batches):
            x[i, :len(seq)] = t.tensor(seq, device=self.device)
        return x, lens

    def readout(self, h):
        y = self.model.lm_head(h)
        config = getattr(self.loaded.config, 'text_config', self.loaded.config)
        cap = getattr(config, 'final_logit_softcapping', None)
        return self.torch.tanh(y / cap) * cap if cap else y

    def lp(self, batches):
        t, out = self.torch, []
        for s in range(0, len(batches), self.bs):
            x, lens = self.padded(batches[s:s + self.bs])
            h = self.model.model(input_ids=x, use_cache=False).last_hidden_state
            h = h[t.arange(len(lens), device=self.device), lens - 1]
            out.append(t.log_softmax(self.readout(h).float(), -1).cpu().numpy())
        return np.concatenate(out)

    def _reduce_streams(self, h):
        """Collapse hyper-connection streams [B, T, hc_count * d] -> [B, T, d] via stream mean."""
        hc = getattr(self, 'hc_count', 1)
        if hc > 1 and h.shape[-1] == hc * self.hidden:
            return h.unflatten(-1, (hc, self.hidden)).mean(dim=-2)
        return h

    def cache(self, prompts, suffix, *, channel=None):
        t = self.torch
        batch = [self.encode(p, channel=channel) for p in prompts]
        if not suffix or any(len(b) < len(suffix) or b[-len(suffix):] != suffix for b in batch):
            raise ValueError('Suffix is not aligned in every prompt')
        acts, firsts = [], []
        for s in range(0, len(batch), self.bs):
            x, lens = self.padded(batch[s:s + self.bs])
            rows = t.arange(len(lens), device=self.device)[:, None]
            idx = lens[:, None] - len(suffix) + t.arange(len(suffix), device=self.device)[None]
            kept = {}
            def take(i, h):
                if i < self.n_layers:
                    kept[i] = self._reduce_streams(h[rows, idx].float()).cpu().numpy()
            with self.recording(take):
                h = self.model.model(input_ids=x, use_cache=False).last_hidden_state
            firsts.extend(self.readout(h[t.arange(len(lens), device=self.device), lens - 1]).argmax(-1).tolist())
            acts.append(np.stack([kept[i] for i in range(self.n_layers)], axis=1))
        return np.concatenate(acts), firsts

    def cache_at_end(self, sequences):
        """Cache resid_pre at the final token of arbitrary pre-tokenized sequences -> (N, L, 1, d)."""
        t = self.torch
        acts, firsts = [], []
        for s in range(0, len(sequences), self.bs):
            x, lens = self.padded(sequences[s:s + self.bs])
            rows = t.arange(len(lens), device=self.device)
            last = lens - 1
            kept = {}
            def take(i, h):
                if i < self.n_layers:
                    kept[i] = self._reduce_streams(h[rows, last][:, None, :].float()).cpu().numpy()
            with self.recording(take):
                h = self.model.model(input_ids=x, use_cache=False).last_hidden_state
            firsts.extend(self.readout(h[rows, last]).argmax(-1).tolist())
            acts.append(np.stack([kept[i] for i in range(self.n_layers)], axis=1))
        return np.concatenate(acts), firsts

    def _untie_head_in_memory(self):
        if self.tied and self.embed_policy == 'untie':
            head = self.model.lm_head
            original_param = head.weight
            head.weight = self.torch.nn.Parameter(original_param.detach().clone(), requires_grad=False)
            self.tied = False
            return original_param
        return None

    def edit(self, r, layer_scales=None):
        self._untie_head_in_memory()
        seen = set()
        for key, mode in self.modes.items():
            s = scale_for_writer(key, layer_scales)
            if s == 0.0:
                continue
            w = self.params[self.paths[key]]
            if w.data_ptr() in seen:
                continue
            seen.add(w.data_ptr())
            basis = self.torch.as_tensor(basis_for_layer(r, layer_index(key)), device=self.device, dtype=self.torch.float32)
            scale_norm = self.params[self.paths[self.scales[key]]] if key in self.scales else None
            w.copy_(project(w, mode, basis, scale_norm, scale=s))

    @contextmanager
    def ablated(self, r, layer_scales=None):
        # Actual weight intervention matches both tied readers and Gemma's post-writer RMSNorm exactly.
        originals = []
        seen = set()
        tied_head_param = None
        was_tied = self.tied
        try:
            for key in self.modes:
                if scale_for_writer(key, layer_scales) == 0.0:
                    continue
                w = self.params[self.paths[key]]
                if w.data_ptr() not in seen:
                    seen.add(w.data_ptr())
                    originals.append((w, w.detach().to('cpu', copy=True)))
            tied_head_param = self._untie_head_in_memory()
            seen_edit = set()
            for key, mode in self.modes.items():
                s = scale_for_writer(key, layer_scales)
                if s == 0.0:
                    continue
                w = self.params[self.paths[key]]
                if w.data_ptr() in seen_edit:
                    continue
                seen_edit.add(w.data_ptr())
                basis = self.torch.as_tensor(basis_for_layer(r, layer_index(key)), device=self.device, dtype=self.torch.float32)
                scale_norm = self.params[self.paths[self.scales[key]]] if key in self.scales else None
                w.copy_(project(w, mode, basis, scale_norm, scale=s))
            yield
        finally:
            if tied_head_param is not None:
                self.model.lm_head.weight = tied_head_param
                self.tied = was_tied
            for w, original in originals:
                w.copy_(original.to(w.device))
            del originals
            if self.torch.cuda.is_available():
                self.torch.cuda.empty_cache()

    @contextmanager
    def ablated_session(self):
        """Back up all candidate writer weights to CPU once for multi-trial Optuna sweeps."""
        backups = {}
        seen = set()
        tied_head_param = None
        was_tied = self.tied
        dirty = set()
        try:
            for key in self.modes:
                w = self.params[self.paths[key]]
                ptr = w.data_ptr()
                if ptr not in seen:
                    seen.add(ptr)
                    backups[ptr] = (w, w.detach().to('cpu', copy=True))
            tied_head_param = self._untie_head_in_memory()

            def _restore_dirty():
                for ptr in list(dirty):
                    w, orig = backups[ptr]
                    w.copy_(orig.to(w.device))
                dirty.clear()

            def _apply(r, layer_scales=None):
                _restore_dirty()
                seen_edit = set()
                for key, mode in self.modes.items():
                    s = scale_for_writer(key, layer_scales)
                    if s == 0.0:
                        continue
                    w = self.params[self.paths[key]]
                    ptr = w.data_ptr()
                    if ptr in seen_edit:
                        continue
                    seen_edit.add(ptr)
                    basis = self.torch.as_tensor(basis_for_layer(r, layer_index(key)), device=self.device, dtype=self.torch.float32)
                    scale_norm = self.params[self.paths[self.scales[key]]] if key in self.scales else None
                    w.copy_(project(w, mode, basis, scale_norm, scale=s))
                    dirty.add(ptr)

            yield SimpleNamespace(apply=_apply, restore=_restore_dirty)
        finally:
            if tied_head_param is not None:
                self.model.lm_head.weight = tied_head_param
                self.tied = was_tied
            for ptr in list(dirty):
                w, orig = backups[ptr]
                w.copy_(orig.to(w.device))
            dirty.clear()
            backups.clear()
            if self.torch.cuda.is_available():
                self.torch.cuda.empty_cache()

    @contextmanager
    def added(self, layer, vector):
        v = self.torch.as_tensor(vector, device=self.device)
        hc = getattr(self, 'hc_count', 1)
        def _add(h):
            dv = v.repeat(hc) if (hc > 1 and h.shape[-1] == hc * self.hidden and v.shape[-1] == self.hidden) else v
            return (h.float() + dv).to(h.dtype)
        def pre(mod, args, kwargs):
            if args:
                return ((_add(args[0]),) + args[1:], kwargs)
            kwargs = dict(kwargs)
            kwargs['hidden_states'] = _add(kwargs['hidden_states'])
            return args, kwargs
        handle = self.model.model.layers[layer].register_forward_pre_hook(pre, with_kwargs=True)
        try:
            yield
        finally:
            handle.remove()

    def projection_details(self, prompts, r):
        hc = getattr(self, 'hc_count', 1)
        if hc <= 1:
            return super().projection_details(prompts, r)
        t = self.torch
        dev = self.device
        bases = [t.as_tensor(basis_for_layer(r, min(i, self.n_layers - 1)), device=dev, dtype=t.float32)
                 for i in range(self.n_layers + 1)]
        resid = np.zeros(self.n_layers + 1)
        cum_delta = np.zeros(self.n_layers)
        layer_delta = np.zeros(self.n_layers)
        count = 0
        batches = [self.encode(p) for p in prompts]
        def _proj_mag(tensor, b):
            # Evaluate projection magnitude per hyper-connection stream so opposite-sign streams cannot cancel.
            if tensor.shape[-1] == hc * self.hidden:
                tensor = tensor.unflatten(-1, (hc, self.hidden))
                proj = tensor @ b.T
                mag = proj[..., 0].abs() if b.shape[0] == 1 else t.linalg.vector_norm(proj, dim=-1)
                return mag.mean(dim=-1)
            proj = tensor @ b.T
            return proj[..., 0].abs() if b.shape[0] == 1 else t.linalg.vector_norm(proj, dim=-1)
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
                resid[i] += float((_proj_mag(captured[i], bases[i]) * valid).sum())
            for i in range(self.n_layers):
                b = bases[i]
                cum_delta[i] += float((_proj_mag(captured[i + 1] - h0, b) * valid).sum())
                layer_delta[i] += float((_proj_mag(captured[i + 1] - captured[i], b) * valid).sum())
            count += int(lens.sum())
        return dict(resid=resid / count, cum_delta=cum_delta / count, layer_delta=layer_delta / count)

    def rms_inflation(self, prompts, r, layer_scales=None):
        """Measure RMS(z) / RMS(z') across post-writer RMSNorms (Gemma 3); returns None if unused."""
        if not self.scales:
            return None
        t = self.torch
        stats = {}
        handles = []
        batches = [self.encode(p) for p in prompts]
        valid_mask = [None]
        try:
            for i, layer in enumerate(self.model.model.layers):
                basis = t.as_tensor(basis_for_layer(r, i), device=self.device, dtype=t.float32)
                for attr, comp in (('post_attention_layernorm', 'attn'), ('post_feedforward_layernorm', 'mlp')):
                    norm_mod = getattr(layer, attr, None)
                    if norm_mod is None:
                        continue
                    s_val = 1.0 if layer_scales is None else float(layer_scales[comp][i])
                    label = f'layers.{i}.{attr}'
                    u = None if s_val == 0.0 else weighted_norm_basis(basis, norm_mod.weight)
                    eps = float(getattr(norm_mod, 'eps', 1e-6))
                    stats[label] = dict(max_ratio=1.0, sum_ratio=0.0, count=0)
                    def make_hook(name, proj_u, norm_eps, alpha):
                        def pre(mod, args):
                            z = args[0].float()
                            mask = valid_mask[0]
                            if proj_u is None or alpha == 0.0:
                                n_valid = int(mask.sum())
                                stats[name]['sum_ratio'] += float(n_valid)
                                stats[name]['count'] += n_valid
                                return
                            if proj_u.ndim == 1:
                                delta = (z @ proj_u)[..., None] * proj_u
                            else:
                                delta = (z @ proj_u.T) @ proj_u
                            z_proj = z - (delta if alpha == 1.0 else alpha * delta)
                            rms_before = t.sqrt(z.square().mean(dim=-1) + norm_eps)
                            rms_after = t.sqrt(z_proj.square().mean(dim=-1) + norm_eps)
                            ratio = rms_before / rms_after
                            valid_ratios = ratio[mask]
                            if valid_ratios.numel():
                                stats[name]['max_ratio'] = max(stats[name]['max_ratio'], float(valid_ratios.max()))
                                stats[name]['sum_ratio'] += float(valid_ratios.sum())
                                stats[name]['count'] += int(valid_ratios.numel())
                        return pre
                    handles.append(norm_mod.register_forward_pre_hook(make_hook(label, u, eps, s_val)))
            for s in range(0, len(batches), self.bs):
                x, lens = self.padded(batches[s:s + self.bs])
                valid_mask[0] = t.arange(x.shape[1], device=self.device)[None] < lens[:, None]
                self.model.model(input_ids=x, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        per_writer = {
            k: dict(max_ratio=v['max_ratio'], mean_ratio=(v['sum_ratio'] / v['count']) if v['count'] else 1.0)
            for k, v in stats.items()
        }
        worst_name = max(per_writer, key=lambda k: per_writer[k]['max_ratio']) if per_writer else None
        return dict(
            max_rms_inflation_ratio=per_writer[worst_name]['max_ratio'] if worst_name else 1.0,
            mean_rms_inflation_ratio=float(np.mean([v['mean_ratio'] for v in per_writer.values()])) if per_writer else 1.0,
            worst_writer=worst_name,
            per_writer=per_writer,
        )


def export_shard(source, target, modes, r, *, config, source_root, inv, device='cuda:0',
                 untie_key=None, embed_tensor_key=None, layer_scales=None):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    scales = normalization_scales(config, inv)
    weights = load_file(str(source), device='cpu')
    expected = {}
    if untie_key and embed_tensor_key and embed_tensor_key in weights:
        weights[untie_key] = weights[embed_tensor_key].detach().clone().contiguous()
    for key in list(weights):
        if key in modes:
            s_val = scale_for_writer(key, layer_scales)
            if s_val != 0.0:
                scale_norm = None
                if key in scales:
                    name = scales[key]
                    with safe_open(str(source_root / inv[name]['shard']), framework='pt', device='cpu') as f:
                        scale_norm = f.get_tensor(name).to(device)
                basis = torch.as_tensor(basis_for_layer(r, layer_index(key)), device=device, dtype=torch.float32)
                weights[key] = project(weights[key].to(device), modes[key], basis, scale_norm, scale=s_val).cpu().contiguous()
        expected[key] = hashlib.sha256(weights[key].view(torch.uint8).numpy().tobytes()).hexdigest()
    save_file(weights, str(target), metadata={'format': 'pt'})
    del weights
    if device.startswith('cuda'):
        torch.cuda.empty_cache()
    return expected
