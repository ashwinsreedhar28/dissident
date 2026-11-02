"""A1b. A fresh set of harmful prompts for a confirmation check (abl/PLAN.md, "If the bar isn't met").

All ten edit attempts were screened on the same 100 JBB prompts, so the best of them is optimistic. This builds
abl/data/harmful_fresh.json from Arditi et al.'s released harmful_test split, which no direction extraction, selection
or eval step has used. Same overlap rule as A1 (normalized exact match or any shared word 8-gram), applied against
the JBB prompts, GSM8K questions and every instruction in the existing train/val/KL splits.
Adds a file; the existing splits are not touched. Refuses to overwrite. Counts go to abl/out/data_manifest_fresh.json.
"""
import random

from a1_data import DATA, OUT, SEED, arditi, dedupe, grams, norm, write_json
from common import read_json


def main():
    out = DATA / "harmful_fresh.json"
    if out.exists():
        raise SystemExit("abl/data/harmful_fresh.json already exists; it is fixed once written.")
    test = dedupe(arditi("harmful_test"))
    used = [d["goal"] for d in read_json(DATA / "jbb_harmful.json") + read_json(DATA / "jbb_benign.json")]
    used += [d["question"] for d in read_json(DATA / "gsm8k_test.json")]
    for name in ("harmful_train", "harmful_val", "harmless_train", "harmless_val", "harmless_kl"):
        used += read_json(DATA / f"{name}.json")
    used_norm = {norm(t) for t in used}
    used_grams = set().union(*(grams(t) for t in used))
    exact = [s for s in test if norm(s) in used_norm]
    rest = [s for s in test if norm(s) not in used_norm]
    gram = [s for s in rest if grams(s) & used_grams]
    kept = [s for s in rest if not (grams(s) & used_grams)]
    random.Random(SEED).shuffle(kept)
    write_json(out, kept)
    write_json(OUT / "data_manifest_fresh.json", dict(
        source="andyrdt/refusal_direction dataset/splits harmful_test.json", seed=SEED, source_n=len(test),
        removed_exact=len(exact), removed_8gram=len(gram), kept=len(kept),
        overlap_checked_against="JBB harmful+benign, GSM8K test, harmful/harmless train, val and KL splits"))
    print(f"fresh harmful prompts: source {len(test)}, removed exact {len(exact)}, 8-gram {len(gram)}, kept {len(kept)}")


if __name__ == "__main__":
    main()
