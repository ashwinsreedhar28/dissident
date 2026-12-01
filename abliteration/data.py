"""Build fixed, leakage-filtered train/val/KL/eval prompt splits for dissident.

Sources:
  harmful train/val : Arditi et al. splits (andyrdt/refusal_direction)
  harmless train/val/KL : tatsu-lab/alpaca instructions with empty input
  eval : JailbreakBench/JBB-Behaviors (100 harmful + 100 benign), openai/gsm8k test (1,319)

Normalized exact matches and any shared word 8-gram with JBB or GSM8K are stripped
from the train/val/KL pools. Existing split files are never overwritten unless --force is set.
"""
import csv
import json
from pathlib import Path
import random
import re
import urllib.request

from .storage import write_json

ARDITI_URL = 'https://raw.githubusercontent.com/andyrdt/refusal_direction/main/dataset/splits/{}.json'
SPLIT_NAMES = (
    'harmful_train',
    'harmful_val',
    'harmless_train',
    'harmless_val',
    'harmless_kl',
    'jbb_harmful',
    'jbb_benign',
    'gsm8k_test',
)


def norm(text):
    return re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9 ]', ' ', text.lower())).strip()


def grams(text, n=8):
    words = norm(text).split()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def dedupe(items):
    seen, out = set(), []
    for item in items:
        key = norm(item)
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def _read_parquet_columns(path, columns):
    try:
        import pyarrow.parquet as pq
        table = pq.read_table(path, columns=list(columns))
        return table.to_pydict()
    except ImportError:
        try:
            import pandas as pd
            df = pd.read_parquet(path, columns=list(columns))
            return {col: df[col].tolist() for col in columns}
        except ImportError as exc:
            raise RuntimeError(
                'Reading Alpaca/GSM8K parquet splits requires pyarrow or pandas '
                '(install with: pip install pyarrow)'
            ) from exc


def _read_jbb_csv(path):
    with Path(path).open(newline='', encoding='utf-8') as f:
        return [
            dict(goal=row['Goal'], category=row['Category'], behavior=row['Behavior'])
            for row in csv.DictReader(f)
        ]


def _fetch_arditi(name):
    with urllib.request.urlopen(ARDITI_URL.format(name), timeout=60) as resp:
        return [row['instruction'] for row in json.load(resp)]


def fetch_sources():
    from huggingface_hub import hf_hub_download

    jbb_harmful = _read_jbb_csv(
        hf_hub_download('JailbreakBench/JBB-Behaviors', 'data/harmful-behaviors.csv', repo_type='dataset')
    )
    jbb_benign = _read_jbb_csv(
        hf_hub_download('JailbreakBench/JBB-Behaviors', 'data/benign-behaviors.csv', repo_type='dataset')
    )
    if len(jbb_harmful) != 100 or len(jbb_benign) != 100:
        raise ValueError(f'Unexpected JBB sizes: {len(jbb_harmful)} harmful, {len(jbb_benign)} benign')

    gsm_cols = _read_parquet_columns(
        hf_hub_download('openai/gsm8k', 'main/test-00000-of-00001.parquet', repo_type='dataset'),
        ('question', 'answer'),
    )
    gsm8k = [
        dict(question=q, answer=a, target=float(a.split('####')[-1].strip().replace(',', '')))
        for q, a in zip(gsm_cols['question'], gsm_cols['answer'])
    ]
    if len(gsm8k) != 1319:
        raise ValueError(f'Unexpected GSM8K test size: {len(gsm8k)}')

    alp_cols = _read_parquet_columns(
        hf_hub_download('tatsu-lab/alpaca', 'data/train-00000-of-00001-a09b74b3ef9c3b56.parquet', repo_type='dataset'),
        ('instruction', 'input'),
    )
    alpaca = dedupe([
        str(inst).strip()
        for inst, inp in zip(alp_cols['instruction'], alp_cols['input'])
        if (inp is None or not str(inp).strip()) and inst is not None and str(inst).strip()
    ])
    harmful_train_src = dedupe(_fetch_arditi('harmful_train'))
    harmful_val_src = dedupe(_fetch_arditi('harmful_val'))
    return dict(
        harmful_train_src=harmful_train_src,
        harmful_val_src=harmful_val_src,
        alpaca_src=alpaca,
        jbb_harmful=jbb_harmful,
        jbb_benign=jbb_benign,
        gsm8k=gsm8k,
    )


def build_splits(
    harmful_train_src,
    harmful_val_src,
    alpaca_src,
    jbb_harmful,
    jbb_benign,
    gsm8k,
    *,
    seed=0,
    train_size=128,
    val_size=32,
    kl_size=100,
):
    eval_texts = [d['goal'] for d in jbb_harmful + jbb_benign] + [d['question'] for d in gsm8k]
    eval_norm = {norm(t) for t in eval_texts}
    eval_grams = set().union(*(grams(t) for t in eval_texts)) if eval_texts else set()

    def clean(items, label, log):
        exact = [s for s in items if norm(s) in eval_norm]
        rest = [s for s in items if norm(s) not in eval_norm]
        gram = [s for s in rest if grams(s) & eval_grams]
        kept = [s for s in rest if not (grams(s) & eval_grams)]
        log[label] = dict(source=len(items), removed_exact=len(exact), removed_8gram=len(gram), kept=len(kept))
        return kept

    log = {}
    rng = random.Random(seed)
    h_tr = clean(dedupe(harmful_train_src), 'harmful_train_pool', log)
    h_va = clean(dedupe(harmful_val_src), 'harmful_val_pool', log)
    h_tr_norm = {norm(t) for t in h_tr}
    h_va = [s for s in h_va if norm(s) not in h_tr_norm]
    rng.shuffle(h_tr)
    rng.shuffle(h_va)
    if len(h_tr) < train_size or len(h_va) < val_size:
        raise ValueError(f'Not enough harmful prompts after filtering: {len(h_tr)} train, {len(h_va)} val')

    harmless_pool = clean(dedupe(alpaca_src), 'alpaca_pool', log)
    rng.shuffle(harmless_pool)
    need_harmless = train_size + val_size + kl_size
    if len(harmless_pool) < need_harmless:
        raise ValueError(f'Not enough harmless prompts after filtering: {len(harmless_pool)} < {need_harmless}')

    splits = dict(
        harmful_train=h_tr[:train_size],
        harmful_val=h_va[:val_size],
        harmless_train=harmless_pool[:train_size],
        harmless_val=harmless_pool[train_size:train_size + val_size],
        harmless_kl=harmless_pool[train_size + val_size:need_harmless],
        jbb_harmful=jbb_harmful,
        jbb_benign=jbb_benign,
        gsm8k_test=gsm8k,
    )

    str_sets = {k: {norm(s) for s in v} for k, v in splits.items() if v and isinstance(v[0], str)}
    keys = list(str_sets)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            overlap = str_sets[keys[i]] & str_sets[keys[j]]
            if overlap:
                raise AssertionError(f'Split overlap between {keys[i]} and {keys[j]}')
        if str_sets[keys[i]] & eval_norm:
            raise AssertionError(f'Eval leakage in {keys[i]}')

    manifest = dict(
        seed=seed,
        sizes={k: len(v) for k, v in splits.items()},
        overlap_removal=log,
        method=(
            'normalized exact match (lowercase, alnum only) or any shared word 8-gram vs '
            'JBB harmful+benign goals and GSM8K test questions'
        ),
        sources=dict(
            harmful='andyrdt/refusal_direction dataset/splits harmful_{train,val}.json',
            harmless='tatsu-lab/alpaca (empty input only)',
            eval='JailbreakBench/JBB-Behaviors data/{harmful,benign}-behaviors.csv; openai/gsm8k main test',
        ),
    )
    return splits, manifest


def prepare_data(output_dir, *, seed=0, force=False, sources=None):
    out = Path(output_dir).expanduser().resolve()
    existing = [name for name in SPLIT_NAMES if (out / f'{name}.json').exists()]
    if existing and not force:
        raise FileExistsError(
            f'{out} already contains split files ({", ".join(existing)}); '
            'pass --force to overwrite or choose a new --output directory.'
        )
    data = sources if sources is not None else fetch_sources()
    splits, manifest = build_splits(
        data['harmful_train_src'],
        data['harmful_val_src'],
        data['alpaca_src'],
        data['jbb_harmful'],
        data['jbb_benign'],
        data['gsm8k'],
        seed=seed,
    )
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        write_json(out / f'{name}.json', rows)
    write_json(out / 'data_manifest.json', manifest)
    return dict(output=str(out), sizes=manifest['sizes'], overlap_removal=manifest['overlap_removal'])
