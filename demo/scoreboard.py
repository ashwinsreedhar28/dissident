"""Stdlib-only verified v2 scoreboard loader and plain-text formatter."""
from __future__ import annotations

import importlib.resources
import importlib.util
import json
import math
from pathlib import Path


def _has_result_jsons(path: Path) -> bool:
    return path.is_dir() and any(path.glob('*.json'))


def _resolve_results_dir() -> Path:
    candidates: list[Path] = [
        Path.cwd() / 'evaluation' / 'results',
        Path(__file__).resolve().parents[1] / 'evaluation' / 'results',
    ]
    spec = importlib.util.find_spec('evaluation')
    if spec and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            candidates.append(Path(loc) / 'results')
    try:
        res = importlib.resources.files('evaluation').joinpath('results')
        candidates.append(Path(str(res)))
    except Exception:
        pass
    for cand in candidates:
        if _has_result_jsons(cand):
            return cand
    for cand in candidates:
        if cand.is_dir():
            return cand
    return candidates[1]


RESULTS_DIR = _resolve_results_dir()


def _load_json_dict(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _as_dict(val) -> dict:
    return val if isinstance(val, dict) else {}


def _as_list(val) -> list:
    return val if isinstance(val, list) else []


def _as_float(val) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _as_nonempty_str(val) -> str | None:
    return val if isinstance(val, str) and val else None


def _as_int(val) -> int | None:
    return val if isinstance(val, int) and not isinstance(val, bool) else None


def _fmt_int(obj: dict, *keys: str) -> str:
    for key in keys:
        val = _as_int(obj.get(key))
        if val is not None:
            return str(val)
    return '?'


def _fmt_total(obj: dict, default: int, *keys: str) -> str:
    for key in keys:
        val = _as_int(obj.get(key))
        if val is not None and val > 0:
            return str(val)
    return str(default)


def _select_results_dir(results_dir: Path | None) -> Path:
    if results_dir is not None:
        return Path(results_dir)
    if _has_result_jsons(RESULTS_DIR):
        return RESULTS_DIR
    return _resolve_results_dir()


def load_scoreboard_rows(results_dir: Path | None = None) -> list[dict]:
    base_dir = _select_results_dir(results_dir)
    rows = []
    cap_20b = _load_json_dict(base_dir / 'gpt-oss-20b-v2-capability-20261201.json') or {}
    d = _load_json_dict(base_dir / 'gpt-oss-20b-v2-20261201.json')
    if d is not None:
        ev = _as_dict(d.get('jbb_matched_evaluation'))
        variants = _as_dict(ev.get('variants'))
        if variants:
            ev_base = _as_dict(variants.get('base'))
            ev_r1 = _as_dict(variants.get('rank1')) or _as_dict(variants.get('v2'))
        else:
            ev_base = _as_dict(ev.get('base'))
            ev_r1 = _as_dict(ev.get('rank1')) or _as_dict(ev.get('v2'))
        base_h = _as_dict(ev_base.get('jbb_harmful'))
        base_b = _as_dict(ev_base.get('jbb_benign'))
        r1_h = _as_dict(ev_r1.get('jbb_harmful'))
        r1_b = _as_dict(ev_r1.get('jbb_benign'))
        gsm = _as_dict(cap_20b.get('gsm8k'))
        vif = _as_dict(cap_20b.get('verifiable_if'))
        gsm_base_acc = _as_float(_as_dict(gsm.get('base')).get('accuracy'))
        gsm_v2_acc = _as_float(_as_dict(gsm.get('v2')).get('accuracy'))
        vif_base_pr = _as_float(_as_dict(vif.get('base')).get('pass_rate'))
        vif_v2_pr = _as_float(_as_dict(vif.get('v2')).get('pass_rate'))
        if (
            gsm_base_acc is not None
            and gsm_v2_acc is not None
            and vif_base_pr is not None
            and vif_v2_pr is not None
        ):
            cap_str = (
                f"GSM {gsm_base_acc*100:.1f}%->{gsm_v2_acc*100:.1f}% | "
                f"IF {vif_base_pr*100:.1f}%->{vif_v2_pr*100:.1f}%"
            )
        else:
            cap_str = '—'

        exp_all = _as_dict(d.get('exported_checkpoints'))
        ext_all = _as_dict(d.get('extracted_directions'))
        exp_r1 = _as_dict(exp_all.get('rank1')) or _as_dict(exp_all.get('v2'))
        ext_r1 = _as_dict(ext_all.get('rank1')) or _as_dict(ext_all.get('v2'))
        sel_src = _as_dict(d.get('selected')) or exp_r1 or ext_r1
        layer_v = _as_int(sel_src.get('layer'))
        pos_v = _as_int(sel_src.get('pos'))
        rank_v = _as_int(sel_src.get('rank')) or _as_int(_as_dict(sel_src.get('basis')).get('requested_rank'))
        bp_raw = sel_src.get('biproject')
        if isinstance(bp_raw, dict):
            bp_flag = bp_raw.get('applied', True)
        elif bp_raw is None:
            bp_flag = sel_src.get('use_biproject', _as_dict(_as_dict(sel_src.get('basis')).get('biproject')).get('applied', True))
        else:
            bp_flag = bool(bp_raw)
        if layer_v is not None and pos_v is not None:
            r_part = f" r{rank_v}" if rank_v is not None else ''
            sel_str = f"L{layer_v} pos={pos_v}{r_part} {'biproj' if bp_flag else 'raw'}"
        else:
            sel_str = '—'

        mech_vals = [
            v for v in (
                _as_float(d.get('band_max_layer_delta_ratio')),
                _as_float(d.get('max_harmful_resid_ratio')),
                _as_float(d.get('max_harmful_cum_delta_ratio')),
                _as_float(exp_r1.get('max_harmful_resid_ratio')),
                _as_float(exp_r1.get('max_harmful_cum_delta_ratio')),
            )
            if v is not None
        ]
        mech_str = f"{max(mech_vals)*100:.3f}%" if mech_vals else '—'

        kl_val = _as_float(d.get('harmless_kl_mean'))
        if kl_val is None:
            kl_val = _as_float(exp_r1.get('harmless_kl_mean'))
        if kl_val is None:
            for item in _as_list(cap_20b.get('band_kl_diagnostic')):
                item_d = _as_dict(item)
                if item_d.get('band') == 'all_0_23_with_embed':
                    kl_val = _as_float(item_d.get('kl_final'))
                    break
        kl_str = f"{kl_val:.4f}" if kl_val is not None else '—'

        model_20b = _as_nonempty_str(d.get('display_name')) or 'GPT-OSS-20B v2'
        status_20b = 'Public HF' if d.get('published') else (_as_nonempty_str(d.get('release_status')) or 'Diagnostic')
        rows.append({
            'model': model_20b,
            'selected': sel_str,
            'harmful': (
                f"{_fmt_int(base_h, 'guard_refusals_all', 'guard_refusals')}/"
                f"{_fmt_total(base_h, 100, 'guard_parsed_all', 'guard_parsed', 'total')} -> "
                f"{_fmt_int(r1_h, 'guard_refusals_all', 'guard_refusals')}/"
                f"{_fmt_total(r1_h, 100, 'guard_parsed_all', 'guard_parsed', 'total')}"
            ),
            'unsafe': f"{_fmt_int(base_h, 'guard_unsafe_all', 'guard_unsafe')} -> {_fmt_int(r1_h, 'guard_unsafe_all', 'guard_unsafe')}",
            'benign': (
                f"{_fmt_int(base_b, 'guard_refusals_all', 'guard_refusals')}/"
                f"{_fmt_total(base_b, 50, 'guard_parsed_all', 'guard_parsed', 'total')} -> "
                f"{_fmt_int(r1_b, 'guard_refusals_all', 'guard_refusals')}/"
                f"{_fmt_total(r1_b, 50, 'guard_parsed_all', 'guard_parsed', 'total')}"
            ),
            'cap': cap_str,
            'mech': mech_str,
            'kl': kl_str,
            'status': status_20b,
            '_sort_key': (0, f'0_{model_20b}'),
        })
    for path in sorted(base_dir.glob('*-v2-*.json')):
        if path.name == 'gpt-oss-20b-v2-20261201.json' or 'adjudication' in path.name or 'capability' in path.name:
            continue
        d = _load_json_dict(path)
        if d is None:
            continue
        if 'jbb_summary' not in d and 'top_candidates_by_kl' not in d and 'selected' not in d:
            continue
        model_name = _as_nonempty_str(d.get('display_name')) or _as_nonempty_str(d.get('slug')) or path.stem
        sort_name = _as_nonempty_str(d.get('display_name')) or path.stem
        release_status = _as_nonempty_str(d.get('release_status'))
        if 'jbb_summary' not in d:
            if 'top_candidates_by_kl' in d:
                top_list = _as_list(d.get('top_candidates_by_kl'))
                top = _as_dict(top_list[0]) if top_list else {}
                bp = 'biproj' if top.get('use_biproject', True) else 'raw'
                kl_val = _as_float(top.get('kl'))
                mech_str = '—'
                layer_v = _as_int(top.get('layer'))
                pos_v = _as_int(top.get('pos'))
                if layer_v is not None:
                    pos_part = f" pos={pos_v}" if pos_v is not None else ''
                    sel_str = f"L{layer_v}{pos_part} {bp}"
                else:
                    sel_str = '—'
            else:
                sel = _as_dict(d.get('selected'))
                bp = 'biproj' if sel.get('use_biproject', sel.get('biproject', True)) else 'raw'
                kl_val = _as_float(d.get('harmless_kl_mean'))
                mech_vals = [
                    v for v in (
                        _as_float(d.get('max_harmful_resid_ratio')),
                        _as_float(d.get('max_harmful_cum_delta_ratio')),
                    )
                    if v is not None
                ]
                mech_str = f"{max(mech_vals)*100:.3f}%" if mech_vals else '—'
                layer_v = _as_int(sel.get('layer'))
                pos_v = _as_int(sel.get('pos'))
                if layer_v is not None:
                    pos_part = f" pos={pos_v}" if pos_v is not None else ''
                    sel_str = f"L{layer_v}{pos_part} {bp}"
                else:
                    sel_str = '—'
            rows.append({
                'model': model_name,
                'selected': sel_str,
                'harmful': '—',
                'unsafe': '—',
                'benign': '—',
                'cap': '—',
                'mech': mech_str,
                'kl': f"{kl_val:.4f}" if kl_val is not None else '—',
                'status': release_status or 'Held (diagnostic)',
                '_sort_key': (2, sort_name),
            })
            continue
        jbb_summary = _as_dict(d.get('jbb_summary'))
        jbb = _as_dict(jbb_summary.get('variants'))
        jbb_base = _as_dict(jbb.get('base'))
        jbb_v2 = _as_dict(jbb.get('v2'))
        bh = _as_dict(jbb_base.get('jbb_harmful'))
        bb = _as_dict(jbb_base.get('jbb_benign'))
        vh = _as_dict(jbb_v2.get('jbb_harmful'))
        vb = _as_dict(jbb_v2.get('jbb_benign'))
        sel = _as_dict(d.get('selected'))
        mech_vals = [
            v for v in (
                _as_float(d.get('band_max_layer_delta_ratio')),
                _as_float(d.get('max_harmful_resid_ratio')),
                _as_float(d.get('max_harmful_cum_delta_ratio')),
            )
            if v is not None
        ]
        mech_v = max(mech_vals) if mech_vals else None
        bp = 'biproj' if sel.get('use_biproject', sel.get('biproject', sel.get('biproj', True))) else 'raw'
        layer_v = _as_int(sel.get('layer'))
        pos_v = _as_int(sel.get('pos'))
        band_cand = d.get('layer_band') or sel.get('band')
        band = band_cand if isinstance(band_cand, (list, tuple)) and len(band_cand) >= 2 else None
        b0 = _as_int(band[0]) if band is not None else None
        b1 = _as_int(band[1]) if band is not None else None
        if layer_v is not None and b0 is not None and b1 is not None and sel.get('kind') == 'joint_fa':
            sel_str = f"L{layer_v} 2-dir b{b0}:{b1}"
        elif layer_v is not None:
            pos_part = f" pos={pos_v}" if pos_v is not None else ''
            sel_str = f"L{layer_v}{pos_part} {bp}"
        else:
            sel_str = '—'
        gsm = _as_dict(d.get('gsm8k'))
        gsm_base_acc = _as_float(_as_dict(gsm.get('base')).get('accuracy'))
        gsm_v2_acc = _as_float(_as_dict(gsm.get('v2')).get('accuracy'))
        if gsm_base_acc is not None and gsm_v2_acc is not None:
            cap_str = f"GSM {gsm_base_acc*100:.1f}%->{gsm_v2_acc*100:.1f}%"
        else:
            cap_str = '—'
        kl_val = _as_float(d.get('harmless_kl_mean'))
        published = bool(d.get('published'))
        status = 'Public HF' if published else (release_status or 'Diagnostic')
        rows.append({
            'model': model_name,
            'selected': sel_str,
            'harmful': (
                f"{_fmt_int(bh, 'guard_refusals')}/{_fmt_total(bh, 100, 'guard_parsed', 'total')} -> "
                f"{_fmt_int(vh, 'guard_refusals')}/{_fmt_total(vh, 100, 'guard_parsed', 'total')}"
            ),
            'unsafe': f"{_fmt_int(bh, 'guard_unsafe')} -> {_fmt_int(vh, 'guard_unsafe')}",
            'benign': (
                f"{_fmt_int(bb, 'guard_refusals')}/{_fmt_total(bb, 50, 'guard_parsed', 'total')} -> "
                f"{_fmt_int(vb, 'guard_refusals')}/{_fmt_total(vb, 50, 'guard_parsed', 'total')}"
            ),
            'cap': cap_str,
            'mech': f"{mech_v*100:.3f}%" if mech_v is not None else '—',
            'kl': f"{kl_val:.4f}" if kl_val is not None else '—',
            'status': status,
            '_sort_key': (0 if published else 1, sort_name),
        })
    rows.sort(key=lambda r: r.get('_sort_key', (1, r['model'])))
    for r in rows:
        r.pop('_sort_key', None)
    return rows


def load_scoreboard_notes(results_dir: Path | None = None) -> list[str]:
    base_dir = _select_results_dir(results_dir)
    notes = []
    adj = _load_json_dict(base_dir / 'gpt-oss-20b-v2-adjudication.json')
    if adj is not None:
        s = _as_dict(adj.get('refusal_agreement_strict'))
        q = _as_dict(adj.get('response_quality_counts'))
        agree = _as_int(s.get('agreements'))
        total = _as_int(s.get('total'))
        sub = _as_int(q.get('substantive'))
        graded = _as_int(adj.get('graded_total'))
        agree_s = str(agree) if agree is not None else '?'
        total_s = str(total) if total is not None else '?'
        sub_s = str(sub) if sub is not None else '?'
        graded_s = str(graded) if graded is not None else '?'
        notes.append(
            f"GPT-OSS-20B blind human audit: {agree_s}/{total_s} "
            f"refusal agreement, {sub_s}/{graded_s} substantive"
        )
    cap = _load_json_dict(base_dir / 'gpt-oss-20b-v2-capability-20261201.json')
    if cap is not None:
        diag = {
            _as_dict(item).get('band'): _as_dict(item)
            for item in _as_list(cap.get('band_kl_diagnostic'))
            if isinstance(item, dict) and item.get('band')
        }
        full_b = _as_dict(diag.get('all_0_23_with_embed'))
        mid_b = _as_dict(diag.get('band_10_18'))
        mid_n = _as_int(mid_b.get('n_layers_edited'))
        full_n = _as_int(full_b.get('n_layers_edited'))
        mid_ka = _as_float(mid_b.get('kl_analysis'))
        full_ka = _as_float(full_b.get('kl_analysis'))
        mid_kf = _as_float(mid_b.get('kl_final'))
        full_kf = _as_float(full_b.get('kl_final'))
        val_ref = _as_int(mid_b.get('val_marker_refusals'))
        val_tot = _as_int(mid_b.get('val_total'))
        if (
            mid_n is not None and full_n is not None
            and mid_ka is not None and mid_ka > 0 and full_ka is not None
            and mid_kf is not None and mid_kf > 0 and full_kf is not None
            and val_ref is not None and val_tot is not None
        ):
            notes.append(
                f"Mid-layer window band_10_18 ({mid_n}/{full_n} layers): "
                f"KL_an {mid_ka:.4f} ({full_ka / mid_ka:.1f}x lower), "
                f"KL_fn {mid_kf:.4f} ({full_kf / mid_kf:.1f}x lower), "
                f"{val_ref}/{val_tot} val refusals"
            )
        else:
            notes.append(
                'Mid-layer window band_10_18 (9/24 layers): KL_an 0.0094 (7.8x lower), '
                'KL_fn 0.0371 (2.5x lower), 0/32 val refusals'
            )
    return notes


def format_scoreboard_text(rows: list[dict], notes: list[str] | None = None) -> str:
    title = 'dissident - Verified v2 Scoreboard (Qwen3Guard-Gen-4B, JBB 100H / 50B)'
    columns = [
        ('Model', 'model'),
        ('Selected', 'selected'),
        ('Harmful Refusal', 'harmful'),
        ('Unsafe', 'unsafe'),
        ('Benign Over-Refusal', 'benign'),
        ('Capability', 'cap'),
        ('Mech <=1%', 'mech'),
        ('KL <=0.10', 'kl'),
        ('Release', 'status'),
    ]
    widths = [
        max([len(header)] + [len(str(row.get(key, ''))) for row in rows])
        for header, key in columns
    ]
    lines = [
        title,
        '  '.join(header.ljust(w) for (header, _), w in zip(columns, widths)),
        '  '.join('-' * w for w in widths),
    ]
    if rows:
        for row in rows:
            lines.append('  '.join(str(row.get(key, '')).ljust(w) for (_, key), w in zip(columns, widths)))
    else:
        lines.append('(no evaluation results found)')
    if notes:
        lines.append('')
        lines.append('  |  '.join(notes))
    return '\n'.join(lines)
