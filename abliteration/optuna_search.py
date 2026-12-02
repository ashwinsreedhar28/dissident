"""Optuna per-layer Pareto scaling on top of dissident's bf16 verification gates.

All pure schedule/scale helpers have zero dependency on ``optuna`` so standard
``dissident`` runs work without the optional ``[optuna]`` extra installed.
"""
from contextlib import nullcontext
import math

import numpy as np

from .architecture import layer_index, parse_layer_band
from .math import mean_anchored_basis, svd_spectrum


def require_optuna():
    """Import optuna lazily with an actionable install hint."""
    try:
        import optuna
    except ImportError as exc:
        raise RuntimeError(
            'Optuna search requires the optional optuna dependency. '
            'Install with: pip install "dissident[optuna]"'
        ) from exc
    return optuna


def layer_component(key):
    """Classify a safetensors writer key into 'embed', 'attn', 'mlp', or 'other'."""
    if 'embed_tokens' in key:
        return 'embed'
    idx = layer_index(key)
    if idx is None:
        return 'other'
    if '.self_attn.' in key or '.linear_attn.' in key:
        return 'attn'
    if '.mlp.' in key or '.block_sparse_moe.' in key:
        return 'mlp'
    return 'other'


def validate_layer_scales(layer_scales, n_layers):
    """Validate and normalize a per-layer scale schedule dict."""
    if layer_scales is None:
        return None
    if not isinstance(layer_scales, dict):
        raise ValueError('layer_scales must be a mapping or None')
    attn = [float(v) for v in layer_scales.get('attn', [])]
    mlp = [float(v) for v in layer_scales.get('mlp', [])]
    if len(attn) != n_layers or len(mlp) != n_layers:
        raise ValueError(f'layer_scales attn/mlp lengths ({len(attn)}, {len(mlp)}) must match n_layers ({n_layers})')
    embed = float(layer_scales.get('embed', 0.0))
    other = float(layer_scales.get('other', 0.0))
    for name, vals in (('attn', attn), ('mlp', mlp), ('embed', [embed]), ('other', [other])):
        for v in vals:
            if not math.isfinite(v) or v < 0.0:
                raise ValueError(f'layer_scales[{name!r}] must contain finite nonnegative floats (got {v!r})')
    return dict(attn=attn, mlp=mlp, embed=embed, other=other)


def scale_for_writer(key, layer_scales):
    """Return the scalar projection weight for a writer key (1.0 when layer_scales is None)."""
    if layer_scales is None:
        return 1.0
    comp = layer_component(key)
    if comp == 'embed':
        return float(layer_scales.get('embed', 0.0))
    if comp == 'other':
        return float(layer_scales.get('other', 0.0))
    idx = layer_index(key)
    if idx is None:
        return float(layer_scales.get('other', 0.0))
    arr = layer_scales.get(comp)
    if arr is None or not 0 <= idx < len(arr):
        raise ValueError(f'layer_scales missing {comp}[{idx}] for writer {key}')
    return float(arr[idx])


def curve_layer_scales(
    n_layers,
    *,
    attn_max,
    attn_center,
    attn_width,
    mlp_max,
    mlp_center,
    mlp_width,
    embed_scale=0.0,
    min_threshold=0.02,
):
    """Build smooth Gaussian-bell per-layer weight curves for attention and MLP writers.

    Weights below ``min_threshold`` snap cleanly to ``0.0`` so outer layers remain
    byte-identical to Base during export and SHA-256 verification.
    """
    if n_layers < 1:
        raise ValueError('n_layers must be >= 1')
    denom = max(1, n_layers - 1)

    def _eval(peak, center, width):
        w = max(float(width), 1e-3)
        p = max(0.0, float(peak))
        out = []
        for i in range(n_layers):
            z = 0.5 if n_layers == 1 else (i / denom)
            val = p * math.exp(-0.5 * ((z - float(center)) / w) ** 2)
            out.append(0.0 if val < min_threshold else round(val, 6))
        return out

    return dict(
        attn=_eval(attn_max, attn_center, attn_width),
        mlp=_eval(mlp_max, mlp_center, mlp_width),
        embed=0.0 if float(embed_scale) < min_threshold else round(float(embed_scale), 6),
        other=0.0,
    )


def mask_layer_scales(layer_scales, layer_band):
    """Zero out attention/MLP scales outside inclusive ``layer_band`` (and embed/other)."""
    if layer_scales is None or layer_band is None:
        return layer_scales
    attn = list(layer_scales['attn'])
    mlp = list(layer_scales['mlp'])
    start, end = parse_layer_band(layer_band, len(attn))
    return dict(
        attn=[float(v) if start <= i <= end else 0.0 for i, v in enumerate(attn)],
        mlp=[float(v) if start <= i <= end else 0.0 for i, v in enumerate(mlp)],
        embed=0.0,
        other=0.0,
    )


def _trial_scales_from_params(trial, n_layers, *, schedule, max_weight, min_threshold=0.02, layer_band=None):
    if schedule == 'curve':
        attn_max = trial.suggest_float('attn_max_weight', 0.0, max_weight)
        attn_center = trial.suggest_float('attn_center', 0.10, 0.90)
        attn_width = trial.suggest_float('attn_width', 0.05, 0.70)
        mlp_max = trial.suggest_float('mlp_max_weight', 0.0, max_weight)
        mlp_center = trial.suggest_float('mlp_center', 0.10, 0.90)
        mlp_width = trial.suggest_float('mlp_width', 0.05, 0.70)
        scales = curve_layer_scales(
            n_layers,
            attn_max=attn_max, attn_center=attn_center, attn_width=attn_width,
            mlp_max=mlp_max, mlp_center=mlp_center, mlp_width=mlp_width,
            min_threshold=min_threshold,
        )
        return mask_layer_scales(scales, layer_band)
    if schedule == 'per-layer':
        attn, mlp = [], []
        for i in range(n_layers):
            if layer_band is not None and not (layer_band[0] <= i <= layer_band[1]):
                attn.append(0.0)
                mlp.append(0.0)
                continue
            a = trial.suggest_float(f'attn_L{i}', 0.0, max_weight)
            m = trial.suggest_float(f'mlp_L{i}', 0.0, max_weight)
            attn.append(0.0 if a < min_threshold else round(a, 6))
            mlp.append(0.0 if m < min_threshold else round(m, 6))
        return dict(attn=attn, mlp=mlp, embed=0.0, other=0.0)
    raise ValueError(f'Unsupported optuna schedule: {schedule!r}')


def _is_pareto_dominated(candidate, others):
    c_ref, c_kl = candidate
    for o_ref, o_kl in others:
        if (o_ref <= c_ref and o_kl <= c_kl) and (o_ref < c_ref or o_kl < c_kl):
            return True
    return False


def run_optuna_search(
    engine,
    *,
    candidates,
    ha,
    ba,
    directions,
    fixed_projector=None,
    harmless_ids,
    harmful_ids,
    base_harmless_lp,
    selector,
    rollout_tokens,
    answer_ch,
    scorer,
    kl_fn,
    rollout_rate_fn,
    logodds_fn=None,
    tokens=None,
    base_harmful_rate=None,
    base_harmless_rate=None,
    base_harmful_lo=None,
    base_harmless_lo=None,
    rank=1,
    n_trials=40,
    kl_max=0.10,
    max_weight=1.5,
    schedule='curve',
    seed=0,
    max_candidates=8,
    layer_band=None,
):
    """Run multi-objective Optuna Pareto search over per-layer attention/MLP scaling.

    Minimizes ``(refusal_objective, harmless_val_kl)`` under deterministic TPE sampling,
    pruning rollouts on high-KL trials before generation. Returns
    ``(winning_projector, winning_layer_scales, study_report)``.
    """
    optuna = require_optuna()
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    if n_trials < 1:
        raise ValueError('optuna_trials must be >= 1')
    if not (0.0 < kl_max < float('inf')):
        raise ValueError('optuna_kl_max must be finite and positive')
    if not (0.0 < max_weight <= 4.0):
        raise ValueError('optuna_max_weight must be in (0, 4.0]')
    if schedule not in ('curve', 'per-layer'):
        raise ValueError(f'Unsupported optuna_schedule: {schedule!r}')
    band = parse_layer_band(
        layer_band if layer_band is not None else getattr(engine, 'layer_band', None),
        engine.n_layers,
    )

    # Pre-build candidate basis pool (either fixed user direction or top-K pre-screened candidates).
    pool = []
    if fixed_projector is not None:
        pool.append(dict(
            index=0,
            layer=None,
            pos=None,
            use_biproject=None,
            auroc=None,
            fisher_snr=None,
            projector=fixed_projector,
            basis=dict(imported=True),
            svd=None,
            induce=None,
            induce_refusal_rate=None,
            induce_refusal_count=None,
        ))
    else:
        for idx, c in enumerate(candidates[:max_candidates]):
            l, p_idx = c['layer'], c['pos_index']
            cand_bp = bool(c['use_biproject'])
            proj, basis_meta = mean_anchored_basis(
                ha[:, l, p_idx], ba[:, l, p_idx], rank=rank, biproject=cand_bp,
            )
            svd = svd_spectrum(ha[:, l, p_idx], ba[:, l, p_idx], max_rank=min(8, ha.shape[0]))
            raw_r = directions[l, p_idx]
            add_vec = (float(np.linalg.norm(raw_r)) * (proj if proj.ndim == 1 else proj[0])).astype(np.float32)
            ind_val = ind_rate = ind_hits = None
            if selector == 'rollout':
                with engine.added(l, add_vec):
                    ind_rate, ind_hits = rollout_rate_fn(
                        engine, harmless_ids, max_new_tokens=rollout_tokens, channel=answer_ch, scorer=scorer,
                    )
                    ind_val = float(ind_rate - base_harmless_rate)
            else:
                with engine.added(l, add_vec):
                    added_lp = engine.lp(harmless_ids)
                    ind_val = float((logodds_fn(added_lp, tokens) - base_harmless_lo).mean())
            pool.append(dict(
                index=idx,
                layer=int(l),
                pos=int(c['pos']),
                use_biproject=cand_bp,
                auroc=float(c['auroc']),
                fisher_snr=float(c['fisher_snr']),
                norm=float(c['norm']),
                biproject=c['biproject'],
                projector=proj,
                basis=basis_meta,
                svd=svd,
                induce=ind_val,
                induce_refusal_rate=ind_rate,
                induce_refusal_count=ind_hits,
            ))
    if not pool:
        raise ValueError('No direction candidates available for Optuna search')

    kl_prune_limit = max(0.25, 2.5 * float(kl_max))
    sampler = optuna.samplers.TPESampler(seed=int(seed), multivariate=True)
    study = optuna.create_study(directions=['minimize', 'minimize'], sampler=sampler)

    # Warm-start with two deterministic baselines when using smooth curve parameterization.
    base_dir_param = dict(direction_index=0) if len(pool) > 1 else {}
    if schedule == 'curve':
        study.enqueue_trial(dict(
            **base_dir_param,
            attn_max_weight=min(1.0, max_weight),
            attn_center=0.50,
            attn_width=0.65,
            mlp_max_weight=min(1.0, max_weight),
            mlp_center=0.50,
            mlp_width=0.65,
        ))
        if n_trials >= 2:
            study.enqueue_trial(dict(
                **base_dir_param,
                attn_max_weight=min(1.0, max_weight),
                attn_center=0.52,
                attn_width=0.22,
                mlp_max_weight=min(1.0, max_weight),
                mlp_center=0.52,
                mlp_width=0.22,
            ))
    elif schedule == 'per-layer':
        warm = dict(base_dir_param)
        for i in range(engine.n_layers):
            if band is not None and not (band[0] <= i <= band[1]):
                continue
            warm[f'attn_L{i}'] = min(1.0, max_weight)
            warm[f'mlp_L{i}'] = min(1.0, max_weight)
        study.enqueue_trial(warm)

    trial_records = []
    use_session = hasattr(engine, 'ablated_session')
    session_cm = engine.ablated_session() if use_session else nullcontext(None)

    with session_cm as session:
        def objective(trial):
            dir_idx = 0 if len(pool) == 1 else trial.suggest_int('direction_index', 0, len(pool) - 1)
            entry = pool[dir_idx]
            scales = _trial_scales_from_params(
                trial, engine.n_layers, schedule=schedule, max_weight=max_weight,
                layer_band=band,
            )
            nonzero_layers = sum(1 for a, m in zip(scales['attn'], scales['mlp']) if a > 0.0 or m > 0.0)
            mean_weight = float(np.mean(scales['attn'] + scales['mlp']))

            def _eval_under_edit():
                ablated_harmless_lp = engine.lp(harmless_ids)
                trial_kl = float(kl_fn(base_harmless_lp, ablated_harmless_lp).mean())
                if selector == 'rollout':
                    if trial_kl > kl_prune_limit:
                        return 1.0, trial_kl, dict(
                            bypass_refusal_rate=None,
                            bypass_refusal_count=None,
                            bypass_reduction=None,
                            rollout_skipped='kl_above_prune_limit',
                        )
                    ab_rate, ab_hits = rollout_rate_fn(
                        engine, harmful_ids, max_new_tokens=rollout_tokens, channel=answer_ch, scorer=scorer,
                    )
                    return float(ab_rate), trial_kl, dict(
                        bypass_refusal_rate=float(ab_rate),
                        bypass_refusal_count=int(ab_hits),
                        bypass_reduction=float(base_harmful_rate - ab_rate),
                    )
                ab_harmful_lp = engine.lp(harmful_ids)
                dlo = float((logodds_fn(ab_harmful_lp, tokens) - base_harmful_lo).mean())
                return dlo, trial_kl, dict(bypass_logodds_delta=dlo)

            if nonzero_layers == 0:
                if selector == 'rollout':
                    ref_obj = float(base_harmful_rate)
                    extra = dict(
                        bypass_refusal_rate=float(base_harmful_rate),
                        bypass_refusal_count=int(round(base_harmful_rate * len(harmful_ids))),
                        bypass_reduction=0.0,
                        rollout_skipped='zero_edit',
                    )
                else:
                    ref_obj = 0.0
                    extra = dict(bypass_logodds_delta=0.0)
                trial_kl = 0.0
            elif use_session:
                session.apply(entry['projector'], layer_scales=scales)
                ref_obj, trial_kl, extra = _eval_under_edit()
            else:
                with engine.ablated(entry['projector'], layer_scales=scales):
                    ref_obj, trial_kl, extra = _eval_under_edit()

            if selector == 'rollout':
                if extra.get('bypass_reduction') is None:
                    feasible = False
                elif fixed_projector is not None:
                    feasible = bool(trial_kl <= kl_max and nonzero_layers > 0)
                else:
                    bypass_ok = (
                        (extra['bypass_reduction'] > 0)
                        if base_harmful_rate > 0
                        else ((entry['induce'] or 0.0) > 0)
                    )
                    feasible = bool(trial_kl <= kl_max and nonzero_layers > 0 and bypass_ok)
            else:
                if fixed_projector is not None:
                    feasible = bool(trial_kl <= kl_max and nonzero_layers > 0 and ref_obj < 0.0)
                else:
                    feasible = bool(
                        trial_kl <= kl_max and nonzero_layers > 0
                        and ref_obj < 0.0 and (entry['induce'] or 0.0) > 0.0
                    )

            rec = dict(
                number=int(trial.number),
                direction_index=int(dir_idx),
                layer=entry['layer'],
                pos=entry['pos'],
                use_biproject=entry['use_biproject'],
                kl=float(trial_kl),
                refusal_objective=float(ref_obj),
                induce=entry['induce'],
                nonzero_layers=int(nonzero_layers),
                mean_weight=float(mean_weight),
                feasible=bool(feasible),
                params=dict(trial.params),
                layer_scales=scales,
                **extra,
            )
            trial_records.append(rec)
            print(
                f"optuna trial {trial.number + 1}/{n_trials} dir={dir_idx} (L={entry['layer']} pos={entry['pos']}) "
                f"ref_obj={ref_obj:.4f} KL={trial_kl:.4f} active_layers={nonzero_layers}/{engine.n_layers} "
                f"feasible={feasible}",
                flush=True,
            )
            return ref_obj, trial_kl

        study.optimize(objective, n_trials=int(n_trials))

    feasible_trials = [r for r in trial_records if r['feasible']]
    pareto_coords = [(r['refusal_objective'], r['kl']) for r in feasible_trials]
    pareto_front = [
        r for idx, r in enumerate(feasible_trials)
        if not _is_pareto_dominated(pareto_coords[idx], pareto_coords)
    ]
    pareto_front.sort(key=lambda r: (r['refusal_objective'], r['kl'], r['mean_weight'], r['number']))

    best = pareto_front[0] if pareto_front else None
    best_entry = pool[best['direction_index']] if best is not None else None
    winning_projector = best_entry['projector'] if best_entry is not None else None
    winning_scales = best['layer_scales'] if best is not None else None

    pool_summary = [
        {k: v for k, v in e.items() if k != 'projector'}
        for e in pool
    ]
    report = dict(
        method=f'optuna-{schedule}-{selector}-v2',
        search='optuna',
        layer_band=list(band) if band is not None else None,
        optuna_schedule=schedule,
        optuna_trials=int(n_trials),
        optuna_kl_max=float(kl_max),
        optuna_max_weight=float(max_weight),
        optuna_seed=int(seed),
        rule=(
            f'Multi-objective Optuna TPESampler ({schedule}) minimizing (refusal, harmless_val KL) '
            f'over {n_trials} trials; feasible requires KL <= {kl_max:g} and active edit; '
            'Pareto winner minimizes refusal objective, tie-breaking by lowest KL then lowest mean weight.'
        ),
        candidate_pool=pool_summary,
        trials_completed=len(trial_records),
        feasible_count=len(feasible_trials),
        pareto_front=[
            dict(
                number=r['number'],
                direction_index=r['direction_index'],
                layer=r['layer'],
                pos=r['pos'],
                use_biproject=r['use_biproject'],
                refusal_objective=r['refusal_objective'],
                kl=r['kl'],
                nonzero_layers=r['nonzero_layers'],
                mean_weight=r['mean_weight'],
            )
            for r in pareto_front
        ],
        trials=trial_records,
        selected=best,
    )
    return winning_projector, winning_scales, report
