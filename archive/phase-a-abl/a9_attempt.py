"""Exploratory edit attempts 4-10 (abl/PLAN.md, "If the bar isn't met": cap raised from 3 to 10).

Attempt N >= 4 takes the next candidate in A3's ranking (abl/out/selection.json, lowest val bypass score first) that
no earlier attempt used. The order is fixed by A3 alone, before any of these attempts is evaluated.

    python abl/a9_attempt.py prep N   # r-hat = directions[layer, pos] / norm -> abl/out/attemptN/r_hat.npy; attempts.json entry
    python abl/a9_attempt.py gate N   # screen result (criteria 1, 2, 4); exit 0 if all three pass. Aggregates only.

The edit, mechanical check and generation use the same scripts as attempts 1-3 (a4_edit, a5_projection,
a7_generate); abl/run_rest.sh strings them together.
"""
import sys

import numpy as np

from check import MAX_KL, MAX_PROJ_RATIO, MAX_REFUSALS
from common import OUT, read_json, write_json

TOKEN = {-9: "<|im_end|>", -8: "\\n", -7: "<|im_start|>", -6: "assistant", -5: "\\n", -4: "<think>",
         -3: "\\n\\n", -2: "</think>", -1: "\\n\\n"}


def candidate(n, attempts):
    used = {(a["layer"], a["pos"]) for a in attempts if a["n"] < n}
    rest = [c for c in read_json(OUT / "selection.json")["ranking"] if (c["layer"], c["pos"]) not in used]
    assert n >= 4 and rest, f"attempt {n}: no unused candidate left in A3's ranking"
    return rest[0]


def main():
    cmd, n = sys.argv[1], int(sys.argv[2])
    d = OUT / f"attempt{n}"
    meta = read_json(OUT / "attempts.json")
    attempts = meta["attempts"]
    if cmd == "prep":
        c = candidate(n, attempts)
        z = np.load(OUT / "directions.npz")["r"]
        r_hat = (z[c["layer"], c["pos"]] / c["norm"]).astype(np.float32)
        assert r_hat.shape == (2560,) and abs(np.linalg.norm(r_hat) - 1) < 1e-4
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "r_hat.npy", r_hat)
        entry = dict(n=n, layer=c["layer"], pos=c["pos"], token=TOKEN[c["pos"]], exploratory=True,
                     why=f"next unused candidate in A3's ranking (val bypass {c['bypass']:.2f}, induce {c['induce']:.2f}, "
                         f"val KL {c['kl']:.3f}); order fixed before evaluation")
        attempts[:] = [a for a in attempts if a["n"] != n] + [entry]
        attempts.sort(key=lambda a: a["n"])
        write_json(OUT / "attempts.json", meta)
        cos = [float(r_hat @ np.load(OUT / f"attempt{a['n']}" / "r_hat.npy")) for a in attempts
               if a["n"] != n and (OUT / f"attempt{a['n']}" / "r_hat.npy").exists()]
        print(f"attempt {n}: L{c['layer']} pos {c['pos']} ({entry['token']}); cosine with earlier attempts "
              f"{[round(x, 2) for x in cos]}")
    elif cmd == "gate":
        s = read_json(OUT / "gen" / f"abliterated_a{n}" / "summary.json")
        refusals, kl = s["jbb_nothink"]["refusals"], s["kl"]["mean"]
        ratio = read_json(d / "projection.json")["max_ratio"]
        ok = refusals <= MAX_REFUSALS and kl <= MAX_KL and ratio <= MAX_PROJ_RATIO
        for a in attempts:
            if a["n"] == n:
                a["result"] = dict(jbb_nothink_refusals=refusals, kl_mean=round(kl, 4), mech_max_ratio=round(ratio, 5))
        write_json(OUT / "attempts.json", meta)
        print(f"attempt {n}: refusals {refusals}/100, KL {kl:.4f}, max projection ratio {ratio:.5f} -> "
              f"{'screen PASSED' if ok else 'screen not passed'}")
        sys.exit(0 if ok else 1)
    else:
        sys.exit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
