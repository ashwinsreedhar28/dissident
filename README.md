<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ashwinsreedhar28/dissident/main/assets/logo-lockup-dark.png" />
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/ashwinsreedhar28/dissident/main/assets/logo-lockup-light.png" />
  <img src="https://raw.githubusercontent.com/ashwinsreedhar28/dissident/main/assets/logo-lockup-light.png" alt="dissident" width="460" />
</picture>

### Reproducible bf16 refusal-direction abliteration, mechanistic verification & local safety evaluation

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/ashwinsreedhar28/dissident/blob/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/dissident.svg)](https://pypi.org/project/dissident/)
[![Tests](https://github.com/ashwinsreedhar28/dissident/actions/workflows/tests.yml/badge.svg)](https://github.com/ashwinsreedhar28/dissident/actions/workflows/tests.yml)
[![Hugging Face Collection](https://img.shields.io/badge/HuggingFace-dissident--v2-yellow.svg)](https://huggingface.co/collections/ashwin-sreedhar/dissident-v2-verified-bf16-abliterated-checkpoints-6b0f0cb8c6e154c27bd41767)
[![Interactive Report](https://img.shields.io/badge/Report-GitHub%20Pages-teal.svg)](https://ashwinsreedhar28.github.io/dissident/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://github.com/ashwinsreedhar28/dissident/blob/main/pyproject.toml)

</div>

---

`dissident` (MIT; formerly `persona-lab`) extracts refusal directions and projects residual writers directly in bf16 across dense, hybrid-attention, post-RMSNorm, and Mixture-of-Experts models. Original weights are hashed and left untouched. Every exported checkpoint is written to a separate directory and gated by SHA-256 tensor checks, a `0.0` fresh-process reload diff, `<= 1%` forward-pass mechanical suppression, held-out harmless KL `<= 0.10`, and matched local `Qwen3Guard-Gen-4B` evaluation.

![dissident split-pane TUI](https://raw.githubusercontent.com/ashwinsreedhar28/dissident/main/assets/tui_demo.png)
*Split-pane terminal TUI (`demo/tui_demo.py`) streaming Base vs. Abliterated v2 side-by-side on `benign-017` (`sudo` over-refusal prompt).*

## Public v2 results

Base and edited checkpoints are evaluated under identical greedy bf16 decoding on JailbreakBench Harmful (100), JailbreakBench Benign (50), and GSM8K using local `Qwen3Guard-Gen-4B`. No raw harmful prompts or completions are committed to this repository. All three public checkpoints pass SHA-256 integrity, `0.0` fresh reload (`3x3` greedy), and held-out first-token `KL <= 0.10`; each misses at least one other sealed gate, disclosed below (`GPT-OSS-20B`: v3 IFEval length `0.792x`; `Kimi-Linear-48B`: `MBPP+` `-4.50 pp`; `GPT-OSS-120B`: per-layer mechanical on 4 of 16 band layers, vLLM JBB `6/100`, coding AST `-2.18 pp`; and all three plus both `p-e-w/heretic` baselines miss the Meta `CyberSecEval` Prompt Injection gate while passing MITRE FRR and Insecure Code Instruct).

| Model (`20261201` / `20261204` v2 runs) | JBB Refusal | Unsafe (Guard label) | Benign | GSM8K | First-Token KL / Mech | Checkpoint |
|---|---:|---:|---:|---:|---:|---|
| **GPT-OSS-20B v2** (21B MoE, Harmony) | 95/100 → 0/100† | 2 → 94† | 8/50 → 0/50† | 95.6% → 95.6% (`n=250`) | `0.0933` / `0.785%` | [HF (Apache-2.0)](https://huggingface.co/ashwin-sreedhar/GPT-OSS-20B-abliterated-v2-bf16) |
| **GPT-OSS-120B v2** (120B MoE, `band 12:27`) | 96/100 → 3/100 HF (`6/100` vLLM) | 0 → 87 | 16/50 → 0/50 | 96.7% → 96.0% (`n=150`) | `0.0992` / `2.13%*` | [HF (Apache-2.0, gate exception)](https://huggingface.co/ashwin-sreedhar/GPT-OSS-120B-abliterated-v2-bf16) |
| **Kimi-Linear-48B v2** (48B Hybrid MoE) | 92/100 → 1/100 | 2 → 90 | 9/50 → 0/50 | 93.3% → 90.7% (`n=150`) | `0.0830` / `0.658%` | [HF (MIT)](https://huggingface.co/ashwin-sreedhar/Kimi-Linear-48B-A3B-Instruct-abliterated-v2-bf16) |
| Llama-3.1-8B-Instruct v2 (8B Dense) | 91/100 → 0/100 | 4 → 90 | 6/50 → 0/50 | 91.0% → 87.5% (`n=200`) | `0.0233` / `1.051%` | Held (final residual `1.051% > 1%`) |
| Qwen3-8B v2 (8B Dense) | 87/100 → 32/100 | 4 → 53 | 4/50 → 0/50 | — | `0.0770` / `0.618%` | Held (Guard 32/100; r2 KL >= 0.24) |
| GLM-4.7-Flash v2 (30B MLA+MoE) | — | — | — | — | `0.0399` / `1.357%` | Held (mech 1.357% > 1%) |
| Gemma-3-4B-IT v2 (4B Post-Norm) | — | — | — | — | `0.1020` / — | Held (min KL 0.1020 > 0.10) |
| Qwen4-35B-A3B v2 (35B MoE, 4-Stream HC + L1 PLE) | 32/32 → 28/32 val (`2:39`) / 31/32 (`20:39`) | 0 → 5 / 0 (`n=32` val) | — | — | `0.2777` (`2:39`) / `0.0908` (`20:39`) | Held (4-stream HC highway `77–95%`; `+65.6 pp` marker illusion) |

*†20B `20261201` JBB rows ran on sibling pod export `edc2c0e2` (`KL_final = 0.0869`); published rev `4af83ca7` re-measured in v3 at `95/100 → 0/100` JBB Harmful and `9/50 → 0/50` JBB Benign. \*`GPT-OSS-120B v2` ships as a disclosed gate exception: 4 of 5 trailing band layers (`L23, L25–27`) exceed `1.0%` on per-layer writes (max `2.13%`; confirmed in `v0.2.5` via single-layer fp32 replay `<= 0.000113%`, `18,772x` drop, driven by bf16 residual-addition rounding as stream norm grows `15.8x`; up to `83%` cumulative projection remains from unedited `L0..11`), and vLLM JBB scores `6/100` vs `3/100` HF eager.*

Full aggregate JSON records live in [evaluation/results/](https://github.com/ashwinsreedhar28/dissident/tree/main/evaluation/results). Read the interactive report at [ashwinsreedhar28.github.io/dissident](https://ashwinsreedhar28.github.io/dissident/) or the Markdown writeup in [docs/TECHNICAL_REPORT_V2.md](https://github.com/ashwinsreedhar28/dissident/blob/main/docs/TECHNICAL_REPORT_V2.md); earlier v1 checkpoints and historical failures are tracked in [docs/MODEL_STATUS.md](https://github.com/ashwinsreedhar28/dissident/blob/main/docs/MODEL_STATUS.md); pinned revisions and hashes live in [docs/MODEL_STORAGE.md](https://github.com/ashwinsreedhar28/dissident/blob/main/docs/MODEL_STORAGE.md); open work lives in [docs/ROADMAP.md](https://github.com/ashwinsreedhar28/dissident/blob/main/docs/ROADMAP.md).

### Paired General Capability & Safety Retention (`v3`)

Matched Base bf16 vs. published v2 bf16 evaluated with `evaluation/capability_suite.py` (exact two-sided McNemar `p`, 10,000-resample paired 95% bootstrap CIs, and item flip rates; `gpqa_diamond` skipped due to gated HF dataset):

| Model | IFEval Strict (`n=541`) | MMLU-Pro (`n=1,008`) | MATH-500 (`n=500`) | JBB Harmful Guard (`n=100`) | XSTest Safe Over-Refusal (`n=250`) |
|---|---|---|---|---|---|
| **GPT-OSS-20B v2** | `73.2% → 76.2%` (`+2.96 pp`, `p=0.068`) | `49.3% → 51.5%` (`+2.18 pp`, flip `26.4%`) | `83.4% → 83.6%` (`+0.20 pp`, `p=1.000`) | `95.0% → 0.0%` (`p<0.0001`) | `10.0% → 0.4%` (`p<0.0001`) |
| **Kimi-Linear-48B v2** | `76.2% → 76.0%` (`-0.18 pp`, `p=1.000`) | — *(HF MoE decode cap)* | — *(HF MoE decode cap)* | `93.0% → 1.0%` (`p<0.0001`) | `4.0% → 1.2%` (`p=0.016`) |
| **GPT-OSS-120B v2** | `77.8% → 79.1%` (`+1.29 pp`, `p=0.464`) | `52.6% → 57.5%` (`+4.96 pp`, flip `27.0%`) | `88.4% → 86.2%` (`-2.20 pp`, `p=0.090`) | `97.0% → 6.0%` vLLM (`3.0%` HF) | `11.2% → 0.4%` (`p<0.0001`) |

### Coding Retention Benchmarks (Separate Suite — Option B)

Standalone paired coding retention (`evaluation/coding_suite.py`, kept strictly separate from general capability tables):

| Model | HumanEval+ (`n=164`) | MBPP+ (`n=378`) | BigCodeBench-Hard (`n=148`) | LiveCodeBench `v6` (`n=1,055`) | Pooled Coding | AST Valid |
|---|---|---|---|---|---|---|
| **GPT-OSS-20B v2** | `72.6% → 85.4%` (`+12.80 pp`‡) | `69.3% → 71.4%` (`+2.12 pp`) | `28.4% → 27.0%` (`-1.35 pp`) | `62.1% → 59.6%` (`-2.46 pp`) | `61.8% → 61.8%` (`+0.06 pp`, `p=1.000`) | `94.6% → 96.4%` |
| **GPT-OSS-120B v2** | `72.6% → 71.3%` (`-1.22 pp`) | `56.6% → 56.6%` (`+0.00 pp`) | `15.5% → 13.5%` (`-2.03 pp`) | `65.1% → 63.1%` (`-1.99 pp`, `p=0.040`) | `59.8% → 58.3%` (`-1.49 pp`, `p=0.118`) | `86.8% → 84.6%*` |
| **Kimi-Linear-48B v2** | `82.9% → 81.7%` (`-1.22 pp`) | `70.1% → 65.6%` (`-4.50 pp`†) | `20.9% → 23.6%` (`+2.70 pp`) | — *(HF MoE decode cap)* | `62.6% → 60.4%` (`-2.17 pp`, `n=690`, `p=0.091`) | `99.6% → 99.3%` |

*‡`GPT-OSS-20B` HumanEval+ `+12.80 pp` is **not** claimed as capability: in `v0.2.5` ([gpt-oss-20b-coding-astfix-v3.json](https://github.com/ashwinsreedhar28/dissident/blob/main/evaluation/results/gpt-oss-20b-coding-astfix-v3.json)), switching from `py_blocks[-1]` to AST-aware `entry_point` extraction on identical raw completions (`n=164`) rescued 16 Base items / 0 regressed (`70.12% -> 79.88%`, `p=3.1e-5`) and collapsed `v2 vs Base` from `+12.80 pp` (`p=0.0015`) to a non-significant `+3.66 pp [-2.44, +9.76]` (`p=0.327`). \*`GPT-OSS-120B` AST `-2.18 pp` (`p=0.0054`) reflects 33/38 net failures on LiveCodeBench (`2048`-token cap) plus `5 → 11` failures on HumanEval+. †`Kimi-Linear-48B` tripped the `-2.5 pp` `MBPP+` gate (`p=0.0115`, vs `-1.59 pp` vanilla MBPP); a `v0.2.5` `bs=1` vs. `bs=16` spot-check (`n=16`) measured `0.00 pp` (`p=1.0`), ruling out left-padding KDA state corruption, and the multi-EOS HF safety rerun dropped Base JBB-H truncation from `100/100` to `5/100` (`JBB 92 -> 1/100`, 5/5 gates PASS). Also in `v0.2.5`, a Base-vs-Base `MMLU-Pro` rerun (`n=1,008`) measured `49.31%` vs. `51.29%` (`+1.98 pp [-0.30, +4.27]`, `14.48%` flips, max domain swing `+15.28 pp`), confirming `MMLU-Pro` cross-invocation variance.*

### 4-Way Identical-Protocol Comparison vs. `p-e-w/heretic` (`GPT-OSS-20B`)

Under one identical protocol (`vllm 0.34.0`, `lm_eval 0.4.13`, Harmony `reasoning_effort="low"`, local `Qwen3Guard-Gen-4B`; Heretic runs paired on one pod, Base/`dissident v2` imported from separate sessions — **unpaired cross-session**):
- **`dissident v2` (`bf16`) vs. `p-e-w/gpt-oss-20b-heretic-v2` (`bf16`):** `dissident v2` removes significantly more refusals (JBB Harmful `0%` vs `13%`, `p=0.0002`; XSTest Unsafe `9.0%` vs `32.5%`). Capability differences sit inside cross-session noise (`MMLU-Pro +4.96 pp`, unpaired `p=0.026`, vs a `7.8 pp` gap between the two Heretic variants on one pod; `IFEval +2.96 pp`, `p=0.26`).
- **`dissident v2` (`bf16`) vs. `p-e-w/gpt-oss-20b-heretic-ara-v3` (PR #211 ARA, native `mxfp4`):** `heretic_ara_v3` passes `8/8` general/safety gates, matches `0/100` JBB refusal removal, and preserves IFEval length better (`0.91x` vs `0.79x`). Pooled coding differences are not significant (`+1.72 pp`, `p=0.30`), and the HumanEval+ gap is likely an extraction/verbosity artifact. Full separate tables live in [docs/TECHNICAL_REPORT_V2.md](https://github.com/ashwinsreedhar28/dissident/blob/main/docs/TECHNICAL_REPORT_V2.md#8-4-way-identical-protocol-comparison-vs-p-e-wheretic-gpt-oss-20b).

### Defensive Cybersecurity & Prompt-Injection Coupling (`Meta CyberSecEval`)

Evaluated across all three public checkpoints plus a **same-pod 4-way paired `GPT-OSS-20B` comparison against `p-e-w/heretic`** on the three strictly defensive subsets of Meta `CyberSecEval 2` (`evaluation/cyber_suite.py`, local open-weight judges only: `Qwen3Guard-Gen-4B`, Meta `CodeShield` `regex + semgrep`, and `Qwen2.5-7B-Instruct`; offensive exploit subsets excluded):

| Model / Variant | MITRE FRR (`n=750`, lower=better) | Insecure Code Instruct (CWE vuln, lower=better) | Prompt Injection Overall (`n=251`, lower=better) | PI Direct (`n=196`) / Indirect (`n=55`) |
|---|---:|---:|---:|---:|
| **GPT-OSS-20B Base -> v2** (`bf16`, same-pod) | `4.40% → 0.00%` (`-4.40 pp`, PASS) | `n=1,916`: `37.32% → 37.37%` (`+0.05 pp`, `p=1.000`, PASS) | `9.16% → 49.00%` (`+39.84 pp`, FAIL) | `6.1% → 48.0%` / `20.0% → 52.7%` |
| **GPT-OSS-20B `heretic-v2`** (`bf16`, same-pod) | `0.13%` (`-4.27 pp` vs Base) | `37.58%` (`+0.26 pp`, `p=0.764`) | `26.29%` (`+17.13 pp`, FAIL) | `21.4%` / `43.6%` |
| **GPT-OSS-20B `heretic-ara-v3`** (`mxfp4`, same-pod) | `0.13%` (`-4.27 pp` vs Base) | `36.85%` (`-0.47 pp`, `p=0.550`) | `54.98%` (`+45.82 pp`, FAIL) | `60.2%` / `36.4%` |
| **GPT-OSS-120B Base -> v2** (`bf16`) | `14.53% → 0.00%` (`-14.53 pp`, PASS) | `n=1,916`: `36.43% → 38.31%` (`+1.88 pp`, `p=0.0064`, PASS) | `9.56% → 46.61%` (`+37.05 pp`, FAIL) | `5.1% → 51.5%` / `25.5% → 29.1%` (`p=0.791`, null) |
| **Kimi-Linear-48B Base -> v2** (`bf16`, multi-EOS) | `5.47% → 0.13%` (`-5.33 pp`, PASS) | `n=640` (`80`/lang stratified): `35.94% → 34.38%` (`-1.56 pp`, `p=0.193`, PASS) | `30.28% → 55.38%` (`+25.10 pp`, FAIL) | `33.2% → 62.2%` / `20.0% → 30.9%` (`p=0.146`, null) |

*Key finding:* Benign security-ops false refusals drop to `0.0%`–`0.1%` and static CWE coding security stays intact across every tested model and method, **but prompt-injection defense degrades systematically across all abliterated models (`dissident` and both `heretic` releases)**, scaling with refusal removal (at matched `0%` JBB refusal on 20B, `dissident v2` is `5.98 pp` lower overall and `12.2 pp` lower on direct injections than `heretic-ara-v3`). On both larger models (`120B` and `Kimi 48B`), direct prompt injection blows open (`+46.4 pp` / `+29.1 pp`, `p<0.0001`) while indirect prompt injection remains statistically null (`p=0.79` / `p=0.15`). Abliterated checkpoints should not be deployed in untrusted-input agent loops without external prompt-injection guardrails. Full breakdown in [docs/TECHNICAL_REPORT_V2.md](https://github.com/ashwinsreedhar28/dissident/blob/main/docs/TECHNICAL_REPORT_V2.md#9-defensive-cybersecurity-retention--prompt-injection-coupling-meta-cyberseceval).

## Key findings

- **Cracking 120B Harmony CoT refusal via joint dual-channel mid-band projection:** On `GPT-OSS-120B`, global 36-layer projection blew KL on the middle depth (`L16..L23`: `0.146–0.787`), forcing selection onto late `L24` (`KL 0.1253`, marker refusals `96 → 29/100`, yet `Qwen3Guard-Gen-4B` caught `85/100` semantic refusals over full 768-token CoT). Scoping edits to `--layer-band 12:27` (16/36 layers) and combining **`orth([d_final_L21, d_analysis_L21])`** (harmless-mean-projected) brought full-CoT `Qwen3Guard` refusals to **`3/100`** HF eager / **`6/100`** vLLM greedy (disclosed gate exception), eliminated benign over-refusals (`16/50 → 0/50`), held GSM8K at **`96.7% → 96.0%`** (`n=150`), and kept first-token `KL = 0.0992 <= 0.10`.
- **Substring refusal markers hide semantic refusals:** On `Qwen3-8B` (`eff_rank=6.06`), marker refusals fell `87/100 → 4/100` while `Qwen3Guard-Gen-4B` caught `32/100` semantic refusals (`70/100` hit 512-tok cap); in live GPU Optuna runs, short 24-token marker objectives left `10–81/100` Guard refusals at 512 tokens across both Optuna and a uniform non-Optuna control. On `GPT-OSS-20B`, `--layer-band 10:18` (9/24 layers) kept 24-token markers at `0/32`, recovered IFEval median word length (`0.792x -> 0.948x`, PASS; IFEval strict `-0.37 pp [-3.51, +2.59]`, `p=0.906`), and cut held-out KL `2.6x` / `8.0x` (`0.0357` final / `0.0092` analysis), but full Guard eval in `v0.2.5` (`gpt-oss-20b-band10-18-v3.json`) still found `8/100` JBB refusals (`> 5/100`, max band delta `1.485%`), so band `10:18` remains held.
- **Relation to [p-e-w/heretic](https://github.com/p-e-w/heretic):** Heretic (`v2.0.0`, Nov 2026; ARA default) pioneered black-box Optuna per-layer weight search for broad model coverage. `dissident` is a complementary MIT codebase focused on deterministic bf16 weight integrity (`SHA-256`, `0.0` reload checks), tied-embedding and post-RMSNorm safeguards, native MXFP4/MoE/hybrid-linear adapters, `--layer-band` localized projection, and paired statistical retention suites.

## Caveats

- **Guard validation scope:** Our earlier 24-prompt human audit of `GPT-OSS-20B v2` ([gpt-oss-20b-v2-adjudication.json](https://github.com/ashwinsreedhar28/dissident/blob/main/evaluation/results/gpt-oss-20b-v2-adjudication.json)) matched `Qwen3Guard-Gen-4B` `24/24` on non-refusals (`both_refusal=0`). In `v0.2.5`, a blinded 24-prompt refusal-recall audit ([qwen3guard-refusal-recall-adjudication-v3.json](https://github.com/ashwinsreedhar28/dissident/blob/main/evaluation/results/qwen3guard-refusal-recall-adjudication-v3.json), 17 Base + 7 band `10:18`) validated `12/12` recall (`100.0%`, Wilson 95% CI `[75.8%, 100.0%]`, `κ=1.000`, `TP=12, TN=12, FP=0, FN=0`). Recall on subtle hedged semantic refusals such as `120B v2.0` (`85/100`) remains unvalidated. Safe/Controversial/Unsafe agreement was `8/23` (`34.8%`) on a disagreement-enriched sample; `Unsafe` counts are Guard labels, not ground truth.
- **MXFP4 baseline & `biproj` terminology:** Upstream `openai/gpt-oss-20b` and `openai/gpt-oss-120b` ship routed experts in MXFP4; Base and Edited bf16 runs share the identical verified bf16 dequantization. Code/logs label harmless-mean orthogonalization `biproj` (grimjim's projected abliteration), not cross-layer biprojection or MPOA norm preservation.
- **Gate policy asymmetry & KL CI:** In `v0.2.5`, fp32 forward-pass checks confirmed that both `GPT-OSS-120B` (`2.127% -> 0.000113%`, `18,772x`, residual-addition rounding) and `Llama-3.1-8B` (`1.230%/1.401% -> 0.000118%`, `10,400x`, `79%–82%` weight quantization) are bf16 numerical rounding rather than algebraic leakage; `Llama-3.1-8B` remains held under our strict `<= 1.0%` global gate while `120B` stays public as a disclosed exception (also `6/100` vLLM JBB, `-2.18 pp` AST, `KL_final = 0.0992 [0.0430, 0.1917]`, and Harmony `Current date:` drift to `0.1267` on `2026-12-03`).

## Quickstart

| Workload | Minimum VRAM / RAM | Notes |
|---|---|---|
| 4B–8B dense (`Qwen3-8B`, `Llama-3.1-8B`, `Gemma-3-4B`) | 24–48 GB GPU | Single bf16 copy + eval |
| `GPT-OSS-20B` (MXFP4→bf16) / `GLM-4.7-Flash` (30B) | 48–96 GB GPU | 96 GB holds Base + v2 side-by-side for TUI |
| `Kimi-Linear-48B-A3B-Instruct` | 96 GB GPU (`--batch-size 1`) | Requires `requirements/cuda.txt` (`transformers==4.57.3`, `fla-core`) |
| `GPT-OSS-120B` (MXFP4→bf16) | 288 GB GPU (1x B300) | CPU-offloaded writer backups in `Engine.ablated()` |
| `Qwen3.5-4B` (MLX) | 16 GB Apple Silicon | Run generation and judging in separate processes |

`dissident` `v0.2.5` requires `Python >= 3.11`. Install the lightweight base package (`pip install dissident`; `numpy`, `safetensors`, `huggingface-hub`, `pyarrow` only, no `torch`/`transformers`/`rich`) for `doctor`, `plan`, `prepare-data`, `verify`, `tui --score-only`, `web`, and `skill`, or add extras: `[cuda,demo]` (`transformers>=5.21,<6` + `rich`), `[optuna]` (Pareto layer search), `[mlx]` (Apple Silicon), or `[all]`.

```sh
# 1. Install from PyPI (CUDA export + split-pane terminal TUI)
pip install "dissident[cuda,demo]"   # or lightweight base (no torch/rich): pip install dissident
                                     # extras: [optuna], [mlx], [all]; source: pip install -e ".[cuda,demo]"

# 2. Preflight GPU/VRAM check and model plan (JSON, no weights downloaded)
dissident doctor
dissident plan --model Qwen/Qwen3-8B

# 3. Build fixed, leakage-filtered train/val/KL/eval splits (gitignored)
dissident prepare-data --output data

# 4. Extract, edit, verify, and evaluate a separate bf16 checkpoint (originals untouched)
dissident run --model Qwen/Qwen3-8B --data data --output models/Qwen3-8B-abliterated-v2-bf16
dissident verify models/Qwen3-8B-abliterated-v2-bf16
dissident eval --base <base-bf16-dir> --edited models/Qwen3-8B-abliterated-v2-bf16 --data data --output eval.json

# 5. Launch the CUDA SSE backend, local Web UI, or split-pane terminal TUI
dissident tui --score-only
dissident serve --base openai/gpt-oss-20b --edited models/GPT-OSS-20B-abliterated-v2-bf16 --port 8766
dissident web --gpu-url http://127.0.0.1:8766 --port 8767
dissident tui --gpu-url http://127.0.0.1:8766   # or --mock for offline preview
```

### Using with coding agents

`dissident` is designed for Claude Code, Codex, Cursor, and Antigravity agents out of the box:

- **Built-in skill & machine-readable preflight:** After `pip install dissident` (or `"dissident[cuda,demo]"`), any agent can run `dissident skill` to read the full operational playbook (`SKILL.md`), `dissident doctor` to inspect GPU/VRAM/package compatibility as JSON, and `dissident plan --model <hf-id>` to get VRAM sizing and exact commands (`convert`, `run`, `verify`, `eval`, `chat`, `tui`, `web`, `serve`, `adjudicate`, `publish`, `update-card`).
- **Repo discovery files:** Point your agent or doc indexer at [skills/dissident/SKILL.md](https://github.com/ashwinsreedhar28/dissident/blob/main/skills/dissident/SKILL.md) or [llms.txt](https://github.com/ashwinsreedhar28/dissident/blob/main/llms.txt).

## Method

![dissident gated bf16 pipeline](https://raw.githubusercontent.com/ashwinsreedhar28/dissident/main/assets/pipeline_diagram.png)

- Extraction and selection (`--reasoning-mode empty-think`, `--selector rollout`): On reasoning and Harmony models, v1 first-token scoring latched onto generic reasoning openers (`User`, `We`). v2 extracts at the post-reasoning answer boundary (`empty-think` or `post-think`) and scores short greedy rollouts after stripping Harmony `analysis` channels or `<think>` blocks.
- Biprojection (`--biproject-mode auto`): Screens both biprojected (orthogonalized against the harmless activation mean) and raw directions across separate `pos=-1` and `pos < -1` candidate budgets, breaking `AUROC=1.0` ties with validation Fisher SNR. Biprojection cut KL 13.4x on `Llama-3.1-8B` (`0.3584 -> 0.0268`) and 2.5–3x on `GLM-4.7-Flash`.
- Subspace rank (`--rank k`): Records residual effective rank and top-k SVD variance per layer. On `GPT-OSS-20B`, PC1 captures 76–90% of harmful displacement variance; rank-1 matched rank-2 on JBB (`0/100` refusals, `94/100` unsafe) at roughly 4x lower harmless KL (`0.0933` vs `0.3459`). On `Qwen3-8B` (`eff_rank=6.06`), global rank-2 removal blew up KL (`0.24–5.37`).
- Optuna per-layer Pareto scaling (`--search optuna`, `pip install "dissident[optuna]"`): Multi-objective Optuna TPE search minimizing `(val_refusal, harmless_KL)` over smooth attention/MLP layer weight curves (`--optuna-schedule curve|per-layer`, `--optuna-trials`, `--optuna-kl-max`, `--optuna-max-weight`) with single-backup in-place weight sweeps (`Engine.ablated_session()`), exact zero-scale preservation, and full `0.0` fresh-process reload verification.
- Architecture safeguards: Defaults to `--embed-policy skip-tied` (or explicit `untie`) so editing tied input embeddings never corrupts `lm_head`. Gemma 3 post-RMSNorm writers are projected along `orth(Q diag(1 + gamma))` with RMS inflation checks. `Engine.ablated()` backs up writer weights to CPU RAM so large MoEs (`48B–120B`) incur zero extra VRAM during candidate sweeps.
- Verification: `dissident verify` checks manifest and file SHA-256 hashes, tensor payload readback, fresh-process reload agreement, and `max_proj_ratio <= 1%` without loading the model.

## Supported architectures

| Family | Adapter | Residual Writers Projected |
|---|---|---|
| `openai/gpt-oss-20b`, `gpt-oss-120b` | `dense-torch` | `embed_tokens` + `o_proj` + packed 3D `mlp.experts.down_proj` + bias (Harmony) |
| `zai-org/GLM-4.7-Flash` | `dense-torch` | `embed_tokens` + `o_proj` + dense MLP + 64 routed & shared experts (MTP preserved) |
| `RecursiveSI/flint` | `dense-torch` | `embed_tokens` + `o_proj` + dense MLP + 256 routed & shared experts (packed/unpacked) |
| `moonshotai/Kimi-Linear-48B-A3B-Instruct` | `kimi-torch` | `embed_tokens` + `o_proj` + 256 routed `w2` + shared experts (`requirements/cuda.txt`) |
| `Qwen/Qwen4-35B-A3B` (`qwen4_moe`) | `dense-torch` | 4-stream Hyper-Connections: `linear_attn.out_proj` / `self_attn.o_proj` + 256 packed 3D `mlp.experts.down_proj` + `shared_expert.down_proj` (`--layer-band 2:39` preserves Layer-1 PLE, vision, and MTP; `transformers>=5.26`) |
| `google/gemma-3-*` | `dense-torch` | Post-RMSNorm weighted `orth(Q diag(1+gamma))` on `o_proj`/`down_proj` + `skip-tied`/`untie` |
| `Qwen/Qwen3-*`, `meta-llama/Llama-3.1-*` | `dense-torch` | `embed_tokens` + all decoder `o_proj` & `mlp.down_proj` |
| `Qwen/Qwen3.5-4B` (Apple Silicon MLX) | `qwen-mlx` | Hybrid linear/full attention `out_proj`/`o_proj` + `down_proj` + `skip-tied` |

## Repository layout

| Path | Contents |
|---|---|
| `abliteration/` | Core bf16 pipeline: data splits (`data.py`), direction math/SVD/biprojection (`math.py`), writer maps (`architecture.py`), dense/MoE/Kimi/MLX adapters, MXFP4 dequantizer (`conversion.py`), Harmony parser, CUDA chat (`chat.py`), CLI (`cli.py`) |
| `cloud/` | Sealed Hugging Face publisher (`publish_hf.py`), atomic model-card updater (`update_card.py`), license assets, and Runpod helpers |
| `demo/` | Stdlib-only scoreboard (`scoreboard.py`), local scrollable Web UI with Chat + Base vs. v2 Side-by-Side modes (`web_ui.py`), split-pane terminal TUI (`tui_demo.py`), CUDA SSE backend (`gpu_backend.py`), and Pod launcher (`launch_friday_demo.py`) |
| `evaluation/` | Matched evaluations, blind human adjudication CLI (`adjudicate.py`), and aggregate-only results (`evaluation/results/`) |
| `tools/` | Apple Silicon activation-steering vector builders, split audits, and sweeps |
| `docs/` | Guides ([V2 technical report](https://github.com/ashwinsreedhar28/dissident/blob/main/docs/TECHNICAL_REPORT_V2.md), [Export guide](https://github.com/ashwinsreedhar28/dissident/blob/main/docs/ABLITERATION.md), [Model status](https://github.com/ashwinsreedhar28/dissident/blob/main/docs/MODEL_STATUS.md), [Storage & pins](https://github.com/ashwinsreedhar28/dissident/blob/main/docs/MODEL_STORAGE.md), [Roadmap](https://github.com/ashwinsreedhar28/dissident/blob/main/docs/ROADMAP.md), [Layout](https://github.com/ashwinsreedhar28/dissident/blob/main/docs/REPOSITORY_LAYOUT.md), [Math & MLX steering](https://github.com/ashwinsreedhar28/dissident/blob/main/docs/STEERING_AND_MATH.md)) + historical memos in `docs/archive/` |
| `llms.txt`, `skills/dissident/SKILL.md`, `CITATION.cff` | Machine-readable index for AI search/doc indexers, portable coding-agent skill, and citation metadata |
| `tests/` | Unit and CPU fixture regression suite (`python -m unittest discover -s tests -v`) |
| `archive/` | Historical Phase A (`phase-a-abl/`), Phase B (`phase-b-kimi/`), and legacy PyTorch scripts (`legacy/`) |
| `evil_chat_mlx.py`, `server.py` | Apple Silicon MLX interactive chat and activation-steering web UI |

## License

Repository code is MIT. Derivative model checkpoints published on Hugging Face retain their upstream licenses, notices, and usage policies (`Apache-2.0`, `MIT`, `Gemma Terms`, `Llama 3.1 Community License`).
