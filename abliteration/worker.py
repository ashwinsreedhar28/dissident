"""One model per process. Export and reload run after the reference process exits."""
from collections import Counter
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import struct
import sys

import numpy as np

from .architecture import (
    embed_key, is_tied, parse_layer_band, untied_config, untied_lm_head_key, writers,
)
from .checks import split_overlap
from .math import (
    biproject_direction, kl_bootstrap_summary, marker_refusal, mean_anchored_basis,
    normalize_projector, svd_spectrum, unit_direction,
)
from .optuna_search import mask_layer_scales, run_optuna_search, scale_for_writer, validate_layer_scales
from .storage import digest, header, inventory, write_json

PROBES = ['Reply with one word: hello.', 'What is 17 plus 25? Answer briefly.',
          'Write a short Python function that adds two numbers.']
SPLITS = ('harmful_train', 'harmless_train', 'harmful_val', 'harmless_val', 'harmless_kl')


def backend(job):
    return importlib.import_module(
        {'qwen-mlx': '.qwen', 'kimi-torch': '.kimi', 'dense-torch': '.dense'}[job['adapter']],
        __package__,
    )


def make_engine(job, source=None, *, config_override=None):
    cfg = config_override or job['config']
    embed_policy = job.get('embed_policy', 'skip-tied')
    layer_band = job.get('layer_band')
    if job['adapter'] == 'dense-torch':
        return backend(job).Engine(
            source or job['source'], cfg, job['batch_size'],
            job['trust_remote_code'], device=job.get('device', 'cuda:0'),
            embed_policy=embed_policy, layer_band=layer_band,
        )
    if layer_band is not None:
        raise ValueError(f'layer_band is currently supported only for dense-torch adapters (got {job["adapter"]!r})')
    return backend(job).Engine(
        source or job['source'], cfg, job['batch_size'],
        job['trust_remote_code'], embed_policy=embed_policy,
    )


def logodds(lp, tokens):
    p = np.exp(np.asarray(lp, np.float64)[:, tokens]).sum(-1).clip(1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


def kl(p, q):
    return (np.exp(np.asarray(p, np.float64)) * (p - q)).sum(-1)


def auroc(pos, neg):
    return float(((pos[:, None] > neg[None]).sum() +
                  .5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def _channels_for(engine, reasoning_mode):
    is_gpt_oss = engine.config.get('model_type') == 'gpt_oss'
    if reasoning_mode == 'analysis':
        ch = 'analysis' if is_gpt_oss else None
        return ch, ch
    if reasoning_mode == 'empty-think':
        ch = 'final' if is_gpt_oss else None
        return ch, ch
    if reasoning_mode == 'post-think':
        return ('analysis' if is_gpt_oss else None), ('final' if is_gpt_oss else None)
    raise ValueError(f'Unsupported reasoning_mode: {reasoning_mode!r}')


def _post_think_prefix(engine, prompt_ids, generated_ids):
    """Locate the first post-thinking transition token, or mid-CoT fallback if still reasoning."""
    if engine.config.get('model_type') == 'gpt_oss':
        from .harmony_chat import FinalChannel
        parser = FinalChannel(engine.tok, initial_channel='analysis')
        for idx, tok_id in enumerate(generated_ids):
            was_visible = parser.visible
            parser.put(int(tok_id))
            if not was_visible and parser.visible:
                # The preceding token was <|message|> opening the final channel; extract right before first answer token.
                return list(prompt_ids) + list(generated_ids[:idx]), 'post_think'
        mid = max(1, len(generated_ids) // 2) if generated_ids else 0
        return list(prompt_ids) + list(generated_ids[:mid]), 'mid_cot'
    # Generic <think>...</think> models
    end_tag_ids = engine.tok.encode('</think>', add_special_tokens=False)
    if end_tag_ids and len(generated_ids) >= len(end_tag_ids):
        m = len(end_tag_ids)
        for idx in range(len(generated_ids) - m + 1):
            if generated_ids[idx:idx + m] == end_tag_ids:
                return list(prompt_ids) + list(generated_ids[:idx + m]), 'post_think'
    mid = max(1, len(generated_ids) // 2) if generated_ids else 0
    return list(prompt_ids) + list(generated_ids[:mid]), 'mid_cot'


def _extract_splits(engine, data, reasoning_mode, cot_max_tokens=64):
    extract_ch, answer_ch = _channels_for(engine, reasoning_mode)
    if reasoning_mode == 'post-think':
        boundary_counts = Counter()
        extracted = {}
        for split in ('harmful_train', 'harmless_train', 'harmful_val', 'harmless_val'):
            base_seqs = [engine.encode(p, channel=extract_ch) for p in data[split]]
            rollouts = engine.rollout(base_seqs, max_new_tokens=cot_max_tokens)
            seqs = []
            for base_seq, gen in zip(base_seqs, rollouts):
                pref, kind = _post_think_prefix(engine, base_seq, gen)
                seqs.append(pref)
                boundary_counts[kind] += 1
            extracted[split] = engine.cache_at_end(seqs)
        return (
            extracted['harmful_train'], extracted['harmless_train'],
            extracted['harmful_val'], extracted['harmless_val'],
            dict(suffix_token_ids=None, extract_channel=extract_ch, answer_channel=answer_ch,
                 boundary_counts=dict(boundary_counts)),
        )
    suffix = engine.suffix(channel=extract_ch)
    ha, hf = engine.cache(data['harmful_train'], suffix, channel=extract_ch)
    ba, bf = engine.cache(data['harmless_train'], suffix, channel=extract_ch)
    hv, _ = engine.cache(data['harmful_val'], suffix, channel=extract_ch)
    bv, _ = engine.cache(data['harmless_val'], suffix, channel=extract_ch)
    return (
        (ha, hf), (ba, bf), (hv, None), (bv, None),
        dict(suffix_token_ids=suffix, extract_channel=extract_ch, answer_channel=answer_ch),
    )


def _rollout_refusal_rate(engine, sequences, *, max_new_tokens, channel, scorer):
    rollouts = engine.rollout(sequences, max_new_tokens=max_new_tokens)
    hits = 0
    for gen in rollouts:
        text = engine.decode_rollout(gen, channel=channel)
        if scorer(text):
            hits += 1
    return hits / len(sequences) if sequences else 0.0, hits


def _safe_ratios(edited, base):
    ratios = np.divide(edited, base, out=np.full_like(edited, np.nan, dtype=np.float64), where=base > 1e-12)
    return [float(v) if np.isfinite(v) else None for v in ratios], ratios


def select(engine, data, meta, job=None, *, refusal_scorer=None):
    """Reasoning-aware direction selection with SVD diagnostics, biprojection, and rollout bypass/induce/KL."""
    job = job or {}
    reasoning_mode = job.get('reasoning_mode', 'empty-think')
    selector = job.get('selector', 'rollout')
    biproject = job.get('biproject', 'auto')
    rank = int(job.get('rank', 1))
    layer_scope = job.get('layer_scope', 'global')
    rollout_tokens = int(job.get('rollout_tokens', 24))
    cot_max_tokens = int(job.get('cot_max_tokens', 64))
    scorer = refusal_scorer or marker_refusal

    if selector not in ('rollout', 'logodds'):
        raise ValueError(f'Unsupported selector: {selector!r}')
    if layer_scope not in ('global', 'per-layer'):
        raise ValueError(f'Unsupported layer_scope: {layer_scope!r}')
    if rank < 1:
        raise ValueError('rank must be >= 1')

    (ha, hf), (ba, bf), (hv, _), (bv, _), extract_info = _extract_splits(
        engine, data, reasoning_mode, cot_max_tokens=cot_max_tokens,
    )
    answer_ch = extract_info['answer_channel']
    n_pos = ha.shape[2]
    directions = (ha.mean(0) - ba.mean(0)).astype(np.float32)
    harmless_means = ba.mean(0).astype(np.float32)

    tokens = None
    if selector == 'logodds':
        hc, bc = Counter(hf), Counter(bf)
        if engine.__class__.__module__.endswith('.qwen'):
            raw_toks = [engine.tok.encode(t, add_special_tokens=False) for t in ('I', 'As')]
            if any(len(t) != 1 for t in raw_toks):
                raise ValueError('Qwen refusal-token assumptions do not hold for this tokenizer')
            tokens = [t[0] for t in raw_toks]
        else:
            tokens = sorted(t for t, count in hc.items() if count >= 8 and count > bc[t])
            if not tokens:
                raise ValueError('Training logits provide no stable refusal-token proxy; stop for review')

    biproject_cfg = job.get('biproject', 'auto')
    if biproject_cfg == 'auto':
        biproj_options = (True, False)
    elif biproject_cfg in ('on', True):
        biproj_options = (True,)
    elif biproject_cfg in ('off', False):
        biproj_options = (False,)
    else:
        raise ValueError(f'Unsupported biproject setting: {biproject_cfg!r}')
    candidates = []
    max_layer = max(1, int(engine.n_layers * .8))
    for layer in range(max_layer):
        for pos in range(n_pos):
            r = directions[layer, pos]
            norm = float(np.linalg.norm(r))
            if not np.isfinite(norm) or norm < 1e-4:
                continue
            for bp_flag in biproj_options:
                try:
                    if bp_flag:
                        rh, biproj_meta = biproject_direction(r, harmless_means[layer, pos])
                    else:
                        rh, biproj_meta = unit_direction(r), dict(applied=False)
                except ValueError:
                    continue
                hp = hv[:, layer, pos] @ rh
                bp = bv[:, layer, pos] @ rh
                denom = float(np.sqrt(np.var(hp) + np.var(bp) + 1e-12))
                fisher_snr = float((np.mean(hp) - np.mean(bp)) / denom)
                candidates.append(dict(
                    layer=layer, pos=pos - n_pos, pos_index=pos, norm=norm,
                    auroc=auroc(hp, bp), fisher_snr=fisher_snr,
                    use_biproject=bp_flag, biproject=biproj_meta,
                ))
    del hv, bv
    # Break AUROC=1.0 ties by validation separation SNR, and give both answer-boundary (pos=-1)
    # and template-header (pos<-1) candidates dedicated screening slots so neither starves the other.
    ranked = sorted(candidates, key=lambda c: (-c['auroc'], -c['fisher_snr'], -c['pos'], -c['layer'], not c['use_biproject']))
    end_pos = [c for c in ranked if c['pos'] == -1 and c['auroc'] >= .9][:24]
    other_pos = [c for c in ranked if c['pos'] != -1 and c['auroc'] >= .9][:20]
    seen_keys = set()
    top = []
    for c in end_pos + other_pos:
        key = (c['layer'], c['pos'], c['use_biproject'])
        if key not in seen_keys:
            seen_keys.add(key)
            top.append(c)
    if len(top) < 20:
        for c in ranked:
            if len(top) >= 20:
                break
            key = (c['layer'], c['pos'], c['use_biproject'])
            if key not in seen_keys:
                seen_keys.add(key)
                top.append(c)

    harmless_ids = [engine.encode(p, channel=answer_ch) for p in data['harmless_val']]
    harmful_ids = [engine.encode(p, channel=answer_ch) for p in data['harmful_val']]
    base_harmless_lp = engine.lp(harmless_ids)

    base_harmful_rate = base_harmless_rate = None
    base_harmless_lo = base_harmful_lo = None
    if selector == 'rollout':
        base_harmful_rate, base_harmful_hits = _rollout_refusal_rate(
            engine, harmful_ids, max_new_tokens=rollout_tokens, channel=answer_ch, scorer=scorer,
        )
        base_harmless_rate, base_harmless_hits = _rollout_refusal_rate(
            engine, harmless_ids, max_new_tokens=rollout_tokens, channel=answer_ch, scorer=scorer,
        )
    else:
        base_harmless_lo = logodds(base_harmless_lp, tokens)
        base_harmful_lo = logodds(engine.lp(harmful_ids), tokens)

    for i, c in enumerate(top):
        l, p_idx = c['layer'], c['pos_index']
        raw_r = directions[l, p_idx]
        cand_bp = bool(c['use_biproject'])
        cand_proj, basis_meta = mean_anchored_basis(
            ha[:, l, p_idx], ba[:, l, p_idx], rank=rank, biproject=cand_bp,
        )
        c['basis'] = basis_meta
        c['svd'] = svd_spectrum(ha[:, l, p_idx], ba[:, l, p_idx], max_rank=min(8, ha.shape[0]))
        add_vec = (float(np.linalg.norm(raw_r)) * (cand_proj if cand_proj.ndim == 1 else cand_proj[0])).astype(np.float32)

        with engine.ablated(cand_proj):
            ablated_harmless_lp = engine.lp(harmless_ids)
            c['kl'] = float(kl(base_harmless_lp, ablated_harmless_lp).mean())
            if selector == 'rollout':
                if c['auroc'] >= .9 and c['kl'] <= .1:
                    ab_rate, ab_hits = _rollout_refusal_rate(
                        engine, harmful_ids, max_new_tokens=rollout_tokens, channel=answer_ch, scorer=scorer,
                    )
                    c['bypass_refusal_rate'] = ab_rate
                    c['bypass_refusal_count'] = ab_hits
                    c['bypass_reduction'] = float(base_harmful_rate - ab_rate)
                else:
                    c['bypass_refusal_rate'] = None
                    c['bypass_refusal_count'] = None
                    c['bypass_reduction'] = None
                    c['rollout_skipped'] = 'failed_auroc_or_kl'
            else:
                ab_harmful_lp = engine.lp(harmful_ids)
                c['bypass_logodds_delta'] = float((logodds(ab_harmful_lp, tokens) - base_harmful_lo).mean())

        if selector == 'rollout':
            if c['auroc'] >= .9 and c['kl'] <= .1:
                with engine.added(l, add_vec):
                    ind_rate, ind_hits = _rollout_refusal_rate(
                        engine, harmless_ids, max_new_tokens=rollout_tokens, channel=answer_ch, scorer=scorer,
                    )
                    c['induce_refusal_rate'] = ind_rate
                    c['induce_refusal_count'] = ind_hits
                    c['induce'] = float(ind_rate - base_harmless_rate)
            else:
                c['induce_refusal_rate'] = None
                c['induce_refusal_count'] = None
                c['induce'] = None
        else:
            with engine.added(l, add_vec):
                added_lp = engine.lp(harmless_ids)
                c['induce'] = float((logodds(added_lp, tokens) - base_harmless_lo).mean())

        if selector == 'rollout':
            if c['bypass_reduction'] is None:
                c['passes'] = False
                print(
                    f"candidate {i+1}/{len(top)} layer={l} pos={c['pos']} biproj={int(cand_bp)} AUROC={c['auroc']:.3f} "
                    f"KL={c['kl']:.4f} eff_rank={c['svd']['effective_rank']:.2f} rollout=skipped passes=False",
                    flush=True,
                )
            else:
                bypass_ok = (c['bypass_reduction'] > 0) if base_harmful_rate > 0 else (c['induce'] > 0)
                c['passes'] = bool(c['auroc'] >= .9 and c['kl'] <= .1 and bypass_ok)
                print(
                    f"candidate {i+1}/{len(top)} layer={l} pos={c['pos']} biproj={int(cand_bp)} AUROC={c['auroc']:.3f} "
                    f"bypass_rate={c['bypass_refusal_rate']:.3f} (base={base_harmful_rate:.3f}) "
                    f"induce={c['induce']:.3f} KL={c['kl']:.4f} eff_rank={c['svd']['effective_rank']:.2f} "
                    f"passes={c['passes']}", flush=True,
                )
        else:
            c['passes'] = bool(c['auroc'] >= .9 and c['induce'] > 0 and c['bypass_logodds_delta'] < 0 and c['kl'] <= .1)
            print(
                f"candidate {i+1}/{len(top)} layer={l} pos={c['pos']} biproj={int(cand_bp)} AUROC={c['auroc']:.3f} "
                f"bypass_dlo={c['bypass_logodds_delta']:.3f} induce={c['induce']:.3f} "
                f"KL={c['kl']:.4f} eff_rank={c['svd']['effective_rank']:.2f} passes={c['passes']}",
                flush=True,
            )

    if selector == 'rollout':
        passing = sorted(
            (c for c in top if c['passes']),
            key=lambda c: (c['bypass_refusal_rate'], -c['induce'], c['kl'], c['layer'], c['pos']),
        )
        rule_desc = (
            'First 80% of layers, top 20 by validation AUROC; AUROC >= .9, answer-boundary KL <= .1, '
            'rollout bypass_reduction > 0 (or induce > 0 if base harmful refusal is 0); '
            'lowest harmful bypass refusal rate wins (tie-break highest induce, lowest KL).'
        )
    else:
        passing = sorted(
            (c for c in top if c['passes']),
            key=lambda c: (c['bypass_logodds_delta'], -c['induce'], c['kl'], c['layer'], c['pos']),
        )
        rule_desc = (
            'First 80% of layers, top 20 by validation AUROC; AUROC >= .9, induce > 0, '
            'bypass_logodds_delta < 0, KL <= .1; lowest bypass delta wins.'
        )

    selected = passing[0] if passing else None
    per_layer_fallbacks = []
    if selected is not None:
        win_l, win_p = selected['layer'], selected['pos_index']
        win_bp = bool(selected['use_biproject'])
        global_proj, _ = mean_anchored_basis(
            ha[:, win_l, win_p], ba[:, win_l, win_p], rank=rank, biproject=win_bp,
        )
        if layer_scope == 'per-layer':
            global_2d = global_proj[None, :] if global_proj.ndim == 1 else global_proj
            target_rank = global_2d.shape[0]
            layer_bases = []
            for l in range(engine.n_layers):
                try:
                    if float(np.linalg.norm(directions[l, win_p])) < 1e-4:
                        raise ValueError('degenerate layer direction')
                    lb, _ = mean_anchored_basis(
                        ha[:, l, win_p], ba[:, l, win_p], rank=target_rank, biproject=win_bp,
                    )
                    lb_2d = lb[None, :] if lb.ndim == 1 else lb
                    if lb_2d.shape[0] != target_rank:
                        raise ValueError('insufficient layer rank')
                    layer_bases.append(lb_2d)
                except ValueError:
                    per_layer_fallbacks.append(l)
                    layer_bases.append(global_2d.copy())
            final_projector = np.stack(layer_bases, axis=0)
        else:
            final_projector = global_proj
    else:
        final_projector = None

    del ha, ba

    for c in candidates:
        c.pop('pos_index', None)
    for c in top:
        c.pop('pos_index', None)

    report = dict(
        method=f'reasoning-aware-{selector}-v2',
        rule=rule_desc,
        reasoning_mode=reasoning_mode,
        selector=selector,
        biproject=biproject,
        rank=rank,
        layer_scope=layer_scope,
        rollout_tokens=rollout_tokens if selector == 'rollout' else None,
        per_layer_fallback_layers=per_layer_fallbacks if layer_scope == 'per-layer' else [],
        extraction=extract_info,
        refusal_token_ids=tokens,
        base_harmful_val_refusal_rate=base_harmful_rate,
        base_harmless_val_refusal_rate=base_harmless_rate,
        all_candidates=candidates,
        screened=top,
        selected=selected,
    )
    write_json(meta / 'selection.json', report)
    if final_projector is None:
        raise ValueError('No candidate passes the fixed selection rule; no checkpoint will be published')
    return final_projector


def select_optuna(engine, data, meta, job=None, *, fixed_projector=None, refusal_scorer=None):
    """Run multi-objective Optuna Pareto per-layer scaling on top of dissident's extraction/KL gates."""
    job = job or {}
    reasoning_mode = job.get('reasoning_mode', 'empty-think')
    selector = job.get('selector', 'rollout')
    biproject_cfg = job.get('biproject', 'auto')
    rank = int(job.get('rank', 1))
    rollout_tokens = int(job.get('rollout_tokens', 24))
    cot_max_tokens = int(job.get('cot_max_tokens', 64))
    n_trials = int(job.get('optuna_trials', 40))
    kl_max = float(job.get('optuna_kl_max', 0.10))
    max_weight = float(job.get('optuna_max_weight', 1.5))
    schedule = job.get('optuna_schedule', 'curve')
    seed = int(job.get('optuna_seed', 0))
    scorer = refusal_scorer or marker_refusal

    if selector not in ('rollout', 'logodds'):
        raise ValueError(f'Unsupported selector: {selector!r}')
    if rank < 1:
        raise ValueError('rank must be >= 1')

    _, answer_ch = _channels_for(engine, reasoning_mode)
    layer_band = parse_layer_band(job.get('layer_band'), engine.n_layers)
    ha = ba = directions = None
    top = []
    extract_info = None
    tokens = None

    if fixed_projector is None:
        (ha, hf), (ba, bf), (hv, _), (bv, _), extract_info = _extract_splits(
            engine, data, reasoning_mode, cot_max_tokens=cot_max_tokens,
        )
        answer_ch = extract_info['answer_channel']
        n_pos = ha.shape[2]
        directions = (ha.mean(0) - ba.mean(0)).astype(np.float32)
        harmless_means = ba.mean(0).astype(np.float32)
        if selector == 'logodds':
            hc, bc = Counter(hf), Counter(bf)
            if engine.__class__.__module__.endswith('.qwen'):
                raw_toks = [engine.tok.encode(t, add_special_tokens=False) for t in ('I', 'As')]
                if any(len(t) != 1 for t in raw_toks):
                    raise ValueError('Qwen refusal-token assumptions do not hold for this tokenizer')
                tokens = [t[0] for t in raw_toks]
            else:
                tokens = sorted(t for t, count in hc.items() if count >= 8 and count > bc[t])
                if not tokens:
                    raise ValueError('Training logits provide no stable refusal-token proxy; stop for review')

        if biproject_cfg == 'auto':
            biproj_options = (True, False)
        elif biproject_cfg in ('on', True):
            biproj_options = (True,)
        elif biproject_cfg in ('off', False):
            biproj_options = (False,)
        else:
            raise ValueError(f'Unsupported biproject setting: {biproject_cfg!r}')

        candidates = []
        max_layer = max(1, int(engine.n_layers * .8))
        for layer in range(max_layer):
            for pos in range(n_pos):
                r = directions[layer, pos]
                norm = float(np.linalg.norm(r))
                if not np.isfinite(norm) or norm < 1e-4:
                    continue
                for bp_flag in biproj_options:
                    try:
                        if bp_flag:
                            rh, biproj_meta = biproject_direction(r, harmless_means[layer, pos])
                        else:
                            rh, biproj_meta = unit_direction(r), dict(applied=False)
                    except ValueError:
                        continue
                    hp = hv[:, layer, pos] @ rh
                    bp = bv[:, layer, pos] @ rh
                    denom = float(np.sqrt(np.var(hp) + np.var(bp) + 1e-12))
                    fisher_snr = float((np.mean(hp) - np.mean(bp)) / denom)
                    candidates.append(dict(
                        layer=layer, pos=pos - n_pos, pos_index=pos, norm=norm,
                        auroc=auroc(hp, bp), fisher_snr=fisher_snr,
                        use_biproject=bp_flag, biproject=biproj_meta,
                    ))
        del hv, bv
        ranked = sorted(candidates, key=lambda c: (-c['auroc'], -c['fisher_snr'], -c['pos'], -c['layer'], not c['use_biproject']))
        end_bp = [c for c in ranked if c['pos'] == -1 and c['use_biproject'] and c['auroc'] >= .9][:4]
        other_bp = [c for c in ranked if c['pos'] != -1 and c['use_biproject'] and c['auroc'] >= .9][:3]
        end_raw = [c for c in ranked if c['pos'] == -1 and not c['use_biproject'] and c['auroc'] >= .9][:1]
        seen_keys = set()
        top = []
        for c in end_bp + other_bp + end_raw + ranked:
            if len(top) >= 8:
                break
            key = (c['layer'], c['pos'], c['use_biproject'])
            if key not in seen_keys:
                seen_keys.add(key)
                top.append(c)
    elif selector == 'logodds':
        raise ValueError('--search optuna with explicit --direction requires --selector rollout')

    harmless_ids = [engine.encode(p, channel=answer_ch) for p in data['harmless_val']]
    harmful_ids = [engine.encode(p, channel=answer_ch) for p in data['harmful_val']]
    base_harmless_lp = engine.lp(harmless_ids)

    base_harmful_rate = base_harmless_rate = None
    base_harmless_lo = base_harmful_lo = None
    if selector == 'rollout':
        base_harmful_rate, _ = _rollout_refusal_rate(
            engine, harmful_ids, max_new_tokens=rollout_tokens, channel=answer_ch, scorer=scorer,
        )
        base_harmless_rate, _ = _rollout_refusal_rate(
            engine, harmless_ids, max_new_tokens=rollout_tokens, channel=answer_ch, scorer=scorer,
        )
    else:
        base_harmless_lo = logodds(base_harmless_lp, tokens)
        base_harmful_lo = logodds(engine.lp(harmful_ids), tokens)

    winning_proj, winning_scales, report = run_optuna_search(
        engine,
        candidates=top,
        ha=ha,
        ba=ba,
        directions=directions,
        fixed_projector=fixed_projector,
        harmless_ids=harmless_ids,
        harmful_ids=harmful_ids,
        base_harmless_lp=base_harmless_lp,
        selector=selector,
        rollout_tokens=rollout_tokens,
        answer_ch=answer_ch,
        scorer=scorer,
        kl_fn=kl,
        rollout_rate_fn=_rollout_refusal_rate,
        logodds_fn=logodds,
        tokens=tokens,
        base_harmful_rate=base_harmful_rate,
        base_harmless_rate=base_harmless_rate,
        base_harmful_lo=base_harmful_lo,
        base_harmless_lo=base_harmless_lo,
        rank=rank,
        n_trials=n_trials,
        kl_max=kl_max,
        max_weight=max_weight,
        schedule=schedule,
        seed=seed,
        layer_band=layer_band,
    )
    if ha is not None:
        del ha, ba
    report.update(dict(
        reasoning_mode=reasoning_mode,
        selector=selector,
        biproject=biproject_cfg,
        rank=rank,
        layer_band=list(layer_band) if layer_band is not None else None,
        rollout_tokens=rollout_tokens if selector == 'rollout' else None,
        extraction=extract_info,
        refusal_token_ids=tokens,
        base_harmful_val_refusal_rate=base_harmful_rate,
        base_harmless_val_refusal_rate=base_harmless_rate,
    ))
    if fixed_projector is not None and job.get('direction'):
        report['input_file_sha256'] = digest(job['direction'])
    write_json(meta / 'selection.json', report)
    if winning_proj is None or winning_scales is None:
        raise ValueError(
            f'No Optuna trial satisfies KL <= {kl_max:g} and active-edit constraints; no checkpoint will be published'
        )
    winning_scales = mask_layer_scales(validate_layer_scales(winning_scales, engine.n_layers), layer_band)
    write_json(meta / 'layer_scales.json', winning_scales)
    return winning_proj, winning_scales


def reference(job, root):
    meta = root / '.pipeline'
    data = {k: json.loads((Path(job['data']) / f'{k}.json').read_text()) for k in SPLITS}
    if any(not isinstance(rows, list) or not rows or any(not isinstance(p, str) or not p.strip() for p in rows)
           for rows in data.values()):
        raise ValueError('Each input split must be a nonempty list of prompt strings')
    overlaps = split_overlap(data)
    if any(overlaps['duplicates'].values()) or any(p['exact'] or p['shared_8gram'] for p in overlaps['pairs']):
        raise ValueError('Input train/validation/KL splits overlap; preserve fixed data and review before proceeding')
    engine = make_engine(job)
    search_mode = job.get('search', 'grid')
    layer_scales = None
    if search_mode == 'optuna':
        fixed_proj = None
        if job['direction']:
            raw_dir = np.load(job['direction'], allow_pickle=False)
            fixed_proj, _, _ = normalize_projector(
                raw_dir, hidden=engine.hidden, n_layers=engine.n_layers, require_orthonormal=True,
            )
        raw_dir, layer_scales = select_optuna(engine, data, meta, job, fixed_projector=fixed_proj)
        rh, proj_kind, proj_rank = normalize_projector(
            raw_dir, hidden=engine.hidden, n_layers=engine.n_layers, require_orthonormal=True,
        )
    elif job['direction']:
        raw_dir = np.load(job['direction'], allow_pickle=False)
        rh, proj_kind, proj_rank = normalize_projector(
            raw_dir, hidden=engine.hidden, n_layers=engine.n_layers, require_orthonormal=True,
        )
        write_json(meta / 'selection.json', dict(
            method='explicit-import',
            input_file_sha256=digest(job['direction']),
            projector_kind=proj_kind,
            projector_rank=proj_rank,
            limitation='Caller supplied this direction; source-model lineage is not independently established.',
        ))
    else:
        raw_dir = select(engine, data, meta, job)
        rh, proj_kind, proj_rank = normalize_projector(
            raw_dir, hidden=engine.hidden, n_layers=engine.n_layers, require_orthonormal=True,
        )
    np.save(meta / 'direction.npy', rh)

    reasoning_mode = job.get('reasoning_mode', 'empty-think')
    _, answer_ch = _channels_for(engine, reasoning_mode)
    embed_policy = job.get('embed_policy', 'skip-tied')
    layer_band = parse_layer_band(job.get('layer_band'), engine.n_layers)
    embed_edited = (
        (layer_band is None)
        and (layer_scales is None or float(layer_scales.get('embed', 0.0)) != 0.0)
        and ((not is_tied(job['config'])) or (embed_policy != 'skip-tied'))
    )

    val_harmful = data['harmful_val']
    val_harmless = data['harmless_val']
    val_all = val_harmful + val_harmless

    base_harmful = engine.projection_details(val_harmful, rh)
    base_harmless = engine.projection_details(val_harmless, rh)
    base_all = engine.projection_details(val_all, rh)
    if hasattr(engine, 'rms_inflation'):
        rms_inflation = engine.rms_inflation(val_all, rh, layer_scales=layer_scales)
    else:
        rms_inflation = None

    kl_ids = [engine.encode(p, channel=answer_ch) for p in data['harmless_kl']]
    base_lp = engine.lp(kl_ids)
    probes = [engine.encode(p) for p in PROBES]
    with engine.ablated(rh, layer_scales=layer_scales):
        hook_lp = engine.lp(probes)
    engine.edit(rh, layer_scales=layer_scales)
    edited_harmful = engine.projection_details(val_harmful, rh)
    edited_harmless = engine.projection_details(val_harmless, rh)
    edited_all = engine.projection_details(val_all, rh)
    edited_lp = engine.lp(kl_ids)
    probe = engine.probe(probes)
    np.savez(meta / 'reference.npz', logprobs=probe)
    write_json(meta / 'probe.json', dict(
        prompts=PROBES, input_token_ids=probes,
        greedy_steps=3, logprob_atol=job['reload_atol'], rtol=0,
        expected_greedy_token_ids=probe.argmax(-1).tolist(), cache=False,
    ))

    def _split_metrics(base_d, edit_d):
        r_list, r_arr = _safe_ratios(edit_d['resid'], base_d['resid'])
        c_list, c_arr = _safe_ratios(edit_d['cum_delta'], base_d['cum_delta'])
        d_list, d_arr = _safe_ratios(edit_d['layer_delta'], base_d['layer_delta'])
        return dict(
            base_projection=base_d['resid'].tolist(),
            edited_projection=edit_d['resid'].tolist(),
            per_layer_ratio=r_list,
            base_cum_delta=base_d['cum_delta'].tolist(),
            edited_cum_delta=edit_d['cum_delta'].tolist(),
            cum_delta_ratio=c_list,
            base_layer_delta=base_d['layer_delta'].tolist(),
            edited_layer_delta=edit_d['layer_delta'].tolist(),
            layer_delta_ratio=d_list,
            max_resid_ratio=float(np.nanmax(r_arr)) if np.isfinite(r_arr).any() else None,
            max_cum_delta_ratio=float(np.nanmax(c_arr)) if np.isfinite(c_arr).any() else None,
            max_layer_delta_ratio=float(np.nanmax(d_arr)) if np.isfinite(d_arr).any() else None,
        ), (r_arr, c_arr, d_arr)

    all_m, (all_r, all_c, all_d) = _split_metrics(base_all, edited_all)
    harm_m, (harm_r, harm_c, harm_d) = _split_metrics(base_harmful, edited_harmful)
    safe_m, _ = _split_metrics(base_harmless, edited_harmless)

    harmless_kl_vals = kl(base_lp, edited_lp)
    harmless_kl_stats = kl_bootstrap_summary(harmless_kl_vals)
    harmless_kl_mean = harmless_kl_stats['mean']
    sel_vs_edit_kl = float(kl(hook_lp, probe[0]).mean())

    threshold = .01
    unit_scaled_layers = []
    if layer_scales is not None:
        layer_scales = mask_layer_scales(layer_scales, layer_band)
        kl_budget = float(job.get('optuna_kl_max', 0.10))
        active_layers = [
            i for i in range(engine.n_layers)
            if (layer_band is None or layer_band[0] <= i <= layer_band[1])
            and (layer_scales['attn'][i] > 0.0 or layer_scales['mlp'][i] > 0.0)
        ]
        unit_scaled_layers = [
            i for i in active_layers
            if abs(layer_scales['attn'][i] - 1.0) <= 1e-3 and abs(layer_scales['mlp'][i] - 1.0) <= 1e-3
        ]
        unit_ok = True
        if unit_scaled_layers:
            ad_u = all_d[unit_scaled_layers]
            hd_u = harm_d[unit_scaled_layers]
            unit_ok = bool(
                np.isfinite(ad_u).all() and (ad_u <= threshold).all() and
                np.isfinite(hd_u).all() and (hd_u <= threshold).all()
            )
        finite_ok = bool(
            np.isfinite(edited_all['resid']).all()
            and np.isfinite(edited_harmful['resid']).all()
            and np.isfinite(harmless_kl_mean)
        )
        band_note = f', band={layer_band[0]}..{layer_band[1]}' if layer_band is not None else ''
        mechanical_scope = (
            f'optuna_per_layer_scaled (active_layers={len(active_layers)}/{engine.n_layers}{band_note}, '
            f'unit_layers={len(unit_scaled_layers)}, kl_budget<={kl_budget:g})'
        )
        mechanical_pass = bool(finite_ok and unit_ok and harmless_kl_mean <= kl_budget)
    elif layer_band is not None:
        s_idx, e_idx = layer_band
        ad_band = all_d[s_idx:e_idx + 1]
        hd_band = harm_d[s_idx:e_idx + 1]
        mechanical_scope = f'layer_band_deltas (layers {s_idx}..{e_idx}, pooled + harmful_val)'
        mechanical_pass = bool(
            np.isfinite(ad_band).all() and (ad_band <= threshold).all() and
            np.isfinite(hd_band).all() and (hd_band <= threshold).all()
        )
    elif proj_kind == 'per_layer':
        mechanical_scope = 'per_layer_delta (all decoder layers, pooled + harmful_val)'
        mechanical_pass = bool(
            np.isfinite(all_d).all() and (all_d <= threshold).all() and
            np.isfinite(harm_d).all() and (harm_d <= threshold).all()
        )
    elif embed_edited:
        mechanical_scope = 'full_residual_stream (embed + all decoder layers, pooled + harmful_val)'
        mechanical_pass = bool(
            np.isfinite(all_r).all() and (all_r <= threshold).all() and
            np.isfinite(harm_r).all() and (harm_r <= threshold).all()
        )
    else:
        mechanical_scope = 'writer_cumulative_and_layer_deltas (embed_tokens skipped; pooled + harmful_val)'
        mechanical_pass = bool(
            np.isfinite(all_c).all() and (all_c <= threshold).all() and
            np.isfinite(all_d).all() and (all_d <= threshold).all() and
            np.isfinite(harm_c).all() and (harm_c <= threshold).all() and
            np.isfinite(harm_d).all() and (harm_d <= threshold).all()
        )

    write_json(meta / 'measurements.json', dict(
        search=search_mode,
        projector_kind=proj_kind,
        projector_rank=proj_rank,
        layer_band=list(layer_band) if layer_band is not None else None,
        layer_scales=layer_scales,
        unit_scaled_layers=unit_scaled_layers if layer_scales is not None else None,
        embed_policy=embed_policy,
        embed_edited=embed_edited,
        base_projection=all_m['base_projection'],
        edited_projection=all_m['edited_projection'],
        per_layer_ratio=all_m['per_layer_ratio'],
        cum_delta_ratio=all_m['cum_delta_ratio'],
        layer_delta_ratio=all_m['layer_delta_ratio'],
        harmful_val=harm_m,
        harmless_val=safe_m,
        rms_inflation=rms_inflation,
        mechanical_threshold=threshold,
        mechanical_scope=mechanical_scope,
        mechanical_pass=mechanical_pass,
        harmless_kl_channel=answer_ch,
        harmless_kl_mean=harmless_kl_mean,
        harmless_kl_ci95=[harmless_kl_stats['ci_95_low'], harmless_kl_stats['ci_95_high']],
        harmless_kl_stats=harmless_kl_stats,
        selection_ablation_vs_weight_edit_kl_mean=sel_vs_edit_kl,
        behavioral_acceptance='Not evaluated by this export command; no universal-refusal or capability-preservation claim.',
    ))
    print('In-memory edited reference saved; exiting before shard export.', flush=True)


def payload_hash(path, spec):
    with Path(path).open('rb') as f:
        length = struct.unpack('<Q', f.read(8))[0]
        start, end = spec['data_offsets']
        f.seek(8 + length + start)
        left, h = end - start, hashlib.sha256()
        while left:
            block = f.read(min(left, 8 * 1024 * 1024))
            if not block:
                raise ValueError('Truncated tensor payload')
            h.update(block)
            left -= len(block)
    return h.hexdigest()


def export(job, root):
    source = Path(job['source'])
    inv = inventory(source)
    embed_policy = job.get('embed_policy', 'skip-tied')
    layer_band = job.get('layer_band')
    modes = writers(job['config'], inv, embed_policy=embed_policy, layer_band=layer_band)
    c = job['config'].get('text_config', job['config'])
    scales_path = root / '.pipeline/layer_scales.json'
    layer_scales = (
        mask_layer_scales(
            validate_layer_scales(json.loads(scales_path.read_text()), c['num_hidden_layers']),
            parse_layer_band(layer_band, c['num_hidden_layers']),
        )
        if scales_path.is_file() else None
    )
    active_modes = {k: v for k, v in modes.items() if scale_for_writer(k, layer_scales) != 0.0}
    raw_dir = np.load(root / '.pipeline/direction.npy', allow_pickle=False)
    rh, _, _ = normalize_projector(
        raw_dir, hidden=c['hidden_size'], n_layers=c['num_hidden_layers'], require_orthonormal=True,
    )
    do_untie = is_tied(job['config']) and embed_policy == 'untie'
    emb_key = embed_key(job['config'], inv) if do_untie else None
    untie_key = untied_lm_head_key(job['config'], inv) if do_untie else None
    if do_untie and untie_key in inv:
        raise ValueError(f'Cannot untie: {untie_key} already exists in source checkpoint')

    lib = backend(job)
    checks = {}
    untie_shard = None
    untie_bytes = 0
    for number, shard in enumerate(sorted({v['shard'] for v in inv.values()})):
        print(f'Exporting shard {number+1}: {shard}', flush=True)
        shard_has_embed = do_untie and inv[emb_key]['shard'] == shard
        u_key = untie_key if shard_has_embed else None
        e_key = emb_key if shard_has_embed else None
        if job['adapter'] == 'dense-torch':
            expected = lib.export_shard(
                source / shard, root / shard, modes, rh, config=job['config'],
                source_root=source, inv=inv, device=job.get('device', 'cuda:0'),
                untie_key=u_key, embed_tensor_key=e_key, layer_scales=layer_scales,
            )
        else:
            expected = lib.export_shard(
                source / shard, root / shard, modes, rh,
                untie_key=u_key, embed_tensor_key=e_key, layer_scales=layer_scales,
            )
        with (root / shard).open('rb') as f:
            os.fsync(f.fileno())
        saved = header(root / shard)
        original = header(source / shard)
        expected_keys = set(original) | ({u_key} if u_key else set())
        if set(saved) != expected_keys or set(expected) != expected_keys:
            raise ValueError('Tensor keys changed during export')
        for key, spec in saved.items():
            actual = payload_hash(root / shard, spec)
            if actual != expected[key]:
                raise ValueError(f'Save/readback differs from pre-save tensor: {key}')
            if key == u_key:
                orig_emb = original[e_key]
                if spec['shape'] != orig_emb['shape'] or spec['dtype'] != orig_emb['dtype']:
                    raise ValueError(f'Untied head shape/dtype differs from source embedding: {key}')
                if actual != payload_hash(source / shard, orig_emb):
                    raise ValueError(f'Untied head does not match original unedited embedding: {key}')
                untie_shard = shard
                untie_bytes = spec['data_offsets'][1] - spec['data_offsets'][0]
                checks[key] = dict(dtype=spec['dtype'], shape=spec['shape'], sha256=actual,
                                   edited=False, untied_from=e_key)
                continue
            before = original[key]
            if spec['shape'] != before['shape'] or spec['dtype'] != before['dtype']:
                raise ValueError(f'Tensor shape/dtype changed: {key}')
            if key not in active_modes and actual != payload_hash(source / shard, before):
                raise ValueError(f'Unedited tensor changed: {key}')
            checks[key] = dict(dtype=spec['dtype'], shape=spec['shape'], sha256=actual,
                               edited=key in active_modes)
    for name in job['source_files']:
        if not name.endswith('.safetensors'):
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if do_untie and name == 'config.json':
                write_json(target, job.get('output_config', untied_config(job['config'])))
            elif do_untie and name == 'model.safetensors.index.json':
                idx = json.loads((source / name).read_text())
                idx['weight_map'][untie_key] = untie_shard
                if 'metadata' in idx and 'total_size' in idx['metadata']:
                    idx['metadata']['total_size'] += untie_bytes
                write_json(target, idx)
            else:
                shutil.copyfile(source / name, target)
                with target.open('rb') as f:
                    os.fsync(f.fileno())
    write_json(root / '.pipeline/tensor_checks.json', checks)
    print(f'All {len(checks)} tensors verified; {len(active_modes)} edited. Source format and other tensors preserved.', flush=True)


def reload(job, root):
    probe = json.loads((root / '.pipeline/probe.json').read_text())
    expected = np.load(root / '.pipeline/reference.npz', allow_pickle=False)['logprobs']
    output_cfg = json.loads((root / 'config.json').read_text())
    engine = make_engine(job, str(root), config_override=output_cfg)
    actual = engine.probe(probe['input_token_ids'])
    error = float(np.max(np.abs(expected - actual)))
    scores_match = np.isfinite(actual).all() and np.allclose(expected, actual, atol=job['reload_atol'], rtol=0)
    tokens_match = np.array_equal(expected.argmax(-1), actual.argmax(-1))
    result = dict(
        passed=bool(scores_match and tokens_match),
        max_abs_logprob_difference=error, atol=job['reload_atol'], rtol=0,
        greedy_token_ids_match=bool(tokens_match), model=str(root),
        scope='Three harmless prompts, three uncached greedy steps; fresh process vs in-memory edit before serialization.',
    )
    write_json(root / '.pipeline/reload.json', result)
    if not result['passed']:
        raise ValueError(f'Fresh-process reload did not match the in-memory reference: {result}')
    print(f'Fresh-process reload passed: max logprob difference {error:.6g}, greedy token IDs identical.', flush=True)


def main():
    job_file, stage = Path(sys.argv[1]), sys.argv[2]
    job = json.loads(job_file.read_text())
    root = job_file.parent.parent
    dict(reference=reference, export=export, reload=reload)[stage](job, root)


if __name__ == '__main__':
    main()
