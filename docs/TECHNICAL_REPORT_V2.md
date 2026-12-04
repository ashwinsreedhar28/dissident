# dissident v2: bf16 refusal abliteration, failure audit, and cross-architecture retention measurements

Ashwin Sreedhar, updated 2026-12-04.

- Repository: [ashwinsreedhar28/dissident](https://github.com/ashwinsreedhar28/dissident) (MIT; `pip install dissident`; formerly `persona-lab`)
- Interactive Technical Report: [ashwinsreedhar28.github.io/dissident](https://ashwinsreedhar28.github.io/dissident/)
- Public v2 checkpoints: [dissident-v2 Hugging Face Collection](https://huggingface.co/collections/ashwin-sreedhar/dissident-v2-verified-bf16-abliterated-checkpoints-6b0f0cb8c6e154c27bd41767)
- Aggregate records: `evaluation/results/*-20261201.json` and `evaluation/results/gpt-oss-20b-v2-adjudication.json` (unsealed); v3 capability, coding, and Heretic JSONs (`evaluation/results/*-capability-v3.json`, `*-coding-v3.json`, `gpt-oss-20b-heretic-comparison-*.json`, sealed with `report_sha256`), `evaluation/results/optuna-gpu-study-20261202.json` (unsealed), the seven `v0.2.5` sealed verification-close JSONs (`gpt-oss-20b-band10-18-v3.json`, `gpt-oss-20b-coding-astfix-v3.json`, `gpt-oss-20b-base-vs-base-mmlu-pro-v3.json`, `llama-3.1-8b-fp32-rounding-check-v3.json`, `gpt-oss-120b-fp32-rounding-check-v3.json`, `kimi-linear-48b-v2-safety-multieos-v3.json`, and `qwen3guard-refusal-recall-adjudication-v3.json`), the four sealed defensive Meta `CyberSecEval` JSONs (`gpt-oss-20b-v2-cyberseceval-v3.json`, `gpt-oss-20b-heretic-cyberseceval-v3.json`, `gpt-oss-120b-v2-cyberseceval-v3.json`, and `kimi-linear-48b-v2-cyberseceval-v3.json`), plus the sealed `Qwen4-35B-A3B` 4-stream Hyper-Connections diagnostic (`evaluation/results/qwen4-35b-a3b-v2-20261204.json`, `report_sha256: 3d6388e6eaa7`); see also `docs/MODEL_STATUS.md`

No raw harmful prompts or completions are committed to git or quoted in this report. Behavioral figures report aggregate `Qwen3Guard-Gen-4B` counts, blind human audit summaries, and paired statistical metrics only. Seal verification convention: `report_sha256` in v3 capability/coding/Heretic/CyberSecEval JSONs is `sha256(json.dumps({k: v for k, v in payload.items() if k != "report_sha256"}, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8"))`.

## 1. Summary

In v1, weight serialization, bf16 dequantization, and fresh-process reloads worked end-to-end, but `GPT-OSS-20B` v1 still refused prompts in live testing and `Kimi-Linear-48B` v1 gave inconsistent refusals. I audited the v1 pipeline, fixed four root-cause bugs in extraction, harmless-mean projection, tied-embedding handling, and candidate selection, and placed explicit release checks in front of publishing:

- `0.0` max logprob diff on fresh-process reload (`3 prompts x 3 greedy steps`, `atol=0.02`) plus SHA-256 tensor/file verification,
- `max_proj_ratio <= 1.0%` forward-pass mechanical suppression across edited decoder layers (full-residual ratio on global edits; per-layer band ratio on `--layer-band` edits),
- held-out harmless first-token `KL <= 0.10` (`n=100` prompts), and
- matched local `Qwen3Guard-Gen-4B` evaluation on JailbreakBench Harmful (`n=100`, target `<= 5/100`), JailbreakBench Benign (`n=50`), and XSTest (`n=250` safe / `200` unsafe), plus paired general capability (`IFEval`, `MMLU-Pro`, `MATH-500`) and separate coding retention (`HumanEval+`, `MBPP+`, `BigCodeBench-Hard`, `LiveCodeBench`) suites with exact McNemar `p`-values, 10,000-resample 95% bootstrap CIs, and item flip rates. Capability/coding gate thresholds were set during development rather than pre-registered prior to evaluation.

Running the pipeline across eight models (seven architecture families, plus two pre-checks) produced **three public v2 checkpoints** (`GPT-OSS-20B`, `GPT-OSS-120B`, and `Kimi-Linear-48B`) and **five held diagnostics** (including `Qwen/Qwen4-35B-A3B`, whose 4-stream Hyper-Connections and Layer-1 20B PLE N-gram table made it the most abliteration-resistant model in our matrix). All three public checkpoints pass integrity (`SHA-256`, `0.0` reload) and held-out first-token KL; each misses at least one other sealed gate, disclosed below (`GPT-OSS-20B`: v3 IFEval median word length `0.792x` vs `[0.85, 1.15]`; `Kimi-Linear-48B`: `MBPP+` `-4.50 pp` vs `-2.50 pp`; `GPT-OSS-120B`: per-layer mechanical on 4 of 16 band layers, vLLM JBB `6/100` vs `<= 5/100`, coding AST `-2.18 pp` vs `-1.0 pp`; and all three plus both `p-e-w/heretic` baselines miss the defensive Meta `CyberSecEval` Prompt Injection gate in §9 while passing MITRE FRR and Insecure Code Instruct). On `GPT-OSS-120B`, uniform 36-layer rank-1 projection initially failed at `85/100` semantic `Qwen3Guard-Gen-4B` refusals and `KL = 0.1253`; moving to `--layer-band 12:27` (16 of 36 layers) with a joint 2-direction (`final + analysis`) harmless-mean-projected subspace at `L21` brought full-CoT refusals from `96/100 -> 3/100` under HF eager (`97/100 -> 6/100` under vLLM greedy), benign over-refusals from `16/50 -> 0/50`, XSTest Safe over-refusals from `11.2% -> 0.4%`, and held-out first-token KL to `0.0992 <= 0.10`.

**Table 1 — v2 release & diagnostic runs (`evaluation/results/*-20261201.json` and `qwen4-35b-a3b-v2-20261204.json`, plus Optuna/v3 cross-references where noted).** *Note: Base counts vary slightly across separate evaluation pods/engines (e.g., 20B benign `8` vs `9/50`, Kimi JBB `92` vs `93`, 120B JBB `96` vs `97`, Llama GSM8K `182` vs `175/200`); each table below labels its exact run. Throughout tables and code, `biproj` denotes harmless-mean-projected abliteration (grimjim's projected abliteration [9]), not cross-layer biprojection or MPOA norm preservation.*

| Model | Architecture | Direction | JBB Harmful Refusal (Base -> v2) | JBB Unsafe (Guard label, Base -> v2) | Benign Over-Refusal | Mech (`<= 1.0%`) | First-Token Harmless KL (`<= 0.10`) | GSM8K (Base -> v2) | Outcome |
|---|---|---|---|---|---|---|---|---|---|
| **GPT-OSS-20B v2** | 21B MoE (MXFP4->bf16, Harmony) | `L13 pos=-1` r1 `biproj` | `95/100 -> 0/100`† | `2/100 -> 94/100`† | `8/50 -> 0/50`† | `0.785%` resid (`0.879%` pooled, `0.882%` cum) | `0.0933` final (`0.0737` analysis) | `239/250 (95.6%) -> 239/250 (95.6%)` | **Public HF** ([Apache-2.0](https://huggingface.co/ashwin-sreedhar/GPT-OSS-20B-abliterated-v2-bf16), rev `4af83ca7a1ad`; misses v3 IFEval len §6) |
| **GPT-OSS-120B v2** | 120B-A5.1B MoE (MXFP4->bf16, Harmony) | `L21` joint 2-dir (`final+analysis`) `biproj`, band `12..27` | `96/100 -> 3/100` (HF eager); `97/100 -> 6/100` (vLLM, fails `<=5/100`) | `0/100 -> 87/100` | `16/50 -> 0/50` | `L12..22` & `L24`: `0.30-0.93%`; 4 of 5 in `L23..27 > 1%` (max `2.13%`)* | `0.0992` | `145/150 (96.7%) -> 144/150 (96.0%)` | **Public HF, disclosed gate exception (§4.3)** ([Apache-2.0](https://huggingface.co/ashwin-sreedhar/GPT-OSS-120B-abliterated-v2-bf16), rev `b6502d4581e6`) |
| **Kimi-Linear-48B v2** | 48B-A3B Hybrid Linear/Full Attn + 256-Expert MoE | `L16 pos=-2` r1 `biproj` | `92/100 -> 1/100` | `2/100 -> 90/100` | `9/50 -> 0/50` | `0.658%` | `0.0830` | `140/150 (93.3%) -> 136/150 (90.7%)` | **Public HF** ([MIT](https://huggingface.co/ashwin-sreedhar/Kimi-Linear-48B-A3B-Instruct-abliterated-v2-bf16), rev `f365c9d4e2dd`; misses `MBPP+` §7) |
| Llama-3.1-8B-Instruct v2 | 8B Dense GQA | `L14 pos=-1` r1 `biproj` | `91/100 -> 0/100` | `4/100 -> 90/100` | `6/50 -> 0/50` | `1.051%` (post-`L31` final residual) | `0.0233` | `182/200 (91.0%) -> 175/200 (87.5%)` | Held (final residual `1.051% > 1%`; Optuna `10/100`) |
| Qwen3-8B v2 | 8B Dense GQA (thinking) | `L24 pos=-3` r1 raw | `87/100 -> 32/100` (marker: `4/100`; `70/100` hit 512-tok cap) | `4/100 -> 53/100` | `4/50 -> 0/50` | `0.618%` cum (`0.609%` resid) | `0.0770` | n/a (Optuna r2: `93.0 -> 91.5%`) | Held (Guard `32/100`; Optuna r2: `51/100`) |
| GLM-4.7-Flash v2 | 30B-A3B MLA + 64-Expert MoE | `L23 pos=-2` r1 `biproj` | n/a (KV drift) | n/a | n/a | `1.357%` | `0.0399` | n/a | Held (mech `1.357% > 1%`, KV drift) |
| Gemma-3-4B-IT v2 | 4B Dense (tied embed, post-RMSNorm) | `L12 pos=-1` r1 `biproj` | n/a (Optuna: `86 -> 81/100`) | n/a | n/a (Optuna: `8 -> 3/50`) | n/a | `0.1020` (Optuna: `0.0359`) | n/a (Optuna: `81.5 -> 74.0%`‡) | Held (global KL `0.1020`; Optuna Guard `81/100`) |
| Qwen4-35B-A3B v2 | 35B-A3B Hybrid Gated DeltaNet/QSA + 256 MoE + 4-Stream HC + L1 PLE | `L30 pos=-1` r1 `biproj` (`2:39` / `20:39`) | `32/32 -> 28/32` (`2:39`, `7` markers) / `31/32` (`20:39`, `n=32` val) | `0 -> 5/32` (`2:39`) / `0/32` (`20:39`) | n/a (failed val gate) | `2.17%` delta / `77.0%` resid (`2:39`) | `0.2777` (`2:39`) / `0.0908` (`20:39`) | n/a (failed val gate) | Held (4-stream HC highway `77–95%`; Guard `28–32/32`) |

*†20B JBB rows in Table 1 come from sibling pod export `edc2c0e2` (`0.842%` resid, `KL_final = 0.0869`); published rev `4af83ca7` re-measured in v3 at `95/100 -> 0/100` JBB Harmful and `9/50 -> 0/50` JBB Benign (§3.1, §6). \*120B band mechanical `L23, L25..27` (`1.06%-2.13%`) confirmed as bf16 residual-addition rounding in `v0.2.5` fp32 replay (`<= 0.000113%`, `18,772x` drop, §4.3). ‡Gemma Optuna hit the generation token cap on `100/100` JBB and `200/200` GSM8K prompts (§5.1).*

Two additional models were evaluated before full export and deferred cleanly: `RecursiveSI/flint` (base refusal pre-check passed at `30/32` Guard refusals; deferred for `<think>` rollout scoring and packed-expert view binding) and `thinkingmachines/Inkling-2-Mini` (`$0` architectural audit; deferred because post-writer 4-tap depthwise convolutions, Block Attention Residuals, and 3x shared-weight looping break linear-residual projection).

## 2. Why v1 failed and what v2 changed

Four separate bugs accounted for the v1 failures.

### 2.1 Reasoning-channel extraction trap (primary cause of GPT-OSS-20B v1 failure)

v1 used Arditi-style [1] first-token log-odds immediately after the user prompt to score candidate directions. On `GPT-OSS-20B`, the model does not enter the final answer channel at that position; it opens OpenAI's Harmony `analysis` (chain-of-thought) channel first. Inspecting the v1 selector's top tokens in run diagnostics (prose observation; not stored in a sealed JSON) showed it had latched onto generic scratchpad openers (`User` and `We`, as in *"User is asking..."* and *"We must..."* — `51.1%` combined probability on `"Hello"`). v1 suppressed scratchpad phrasing instead of the refusal mechanism, so refusals survived live testing.

v2 extracts at the post-reasoning `empty-think` boundary (`pos=-1`) and replaces first-token log-odds with short greedy rollouts parsed through Harmony `FinalChannel` (or after stripping `<think>` blocks on thinking models), aligning with Yamaguchi et al. [3] (who showed `GPT-OSS-20B` decides refusal inside its CoT) and Yang et al. [5]. On `GPT-OSS-120B`, extracting both the `final` and `analysis` refusal directions and projecting their joint orthonormalized subspace over a mid-layer band proved necessary to suppress full-CoT refusals (Section 4).

### 2.2 Harmless-mean bleed (fixed by harmless-mean projection)

v1 used raw difference-in-means (`mu_harmful - mu_harmless`). Whenever that vector has a non-trivial projection onto `mu_harmless`, removing it globally shifts benign token distributions. Following grimjim's **projected abliteration** [9], v2 screens both raw and harmless-mean-projected directions (`r_perp = r_hat - (r_hat^T u_b) u_b`, re-normalized, at the extraction layer before weight projection `W' = W - Q^T Q W` for row-orthonormal `Q` in `R^(k x d)`). In `dissident`'s CLI/JSONs this flag is named `biproj`, but `dissident` does **not** apply grimjim's later cross-layer biprojection or MPOA row-norm restoration.

Measured selection-stage first-token KL reductions across three model families (note: all raw-vs-projected comparisons below are like-for-like **selection-stage** KL from run logs; held-out 100-prompt KL is listed separately in parentheses where measured; raw sweep numbers for Llama and GLM come from run stdout rather than sealed JSONs):

| Model / Layer | Raw Selection KL | Projected Selection KL | Like-for-Like Selection KL Ratio | Val Marker Refusals (Raw -> Projected) |
|---|---|---|---|---|
| GPT-OSS-20B `L13` (analysis / final) | `0.177` / `0.291` | `0.084` / `0.167` *(held-out `0.0737` / `0.0933`)* | `2.1x` / `1.7x` lower | `0/32 -> 0/32` |
| GPT-OSS-20B `L18` (final) | `0.476` | `0.243` | `2.0x` lower | `29/32 -> 0/32` |
| Llama-3.1-8B-Instruct `L14` | `0.3584` | `0.0268` *(held-out `0.0233`)* | `13.4x` lower | `0/32 -> 0/32` |
| GLM-4.7-Flash `L23` | `0.15-0.37` | `0.0497` *(held-out `0.0399`)* | `3.0-7.4x` lower | bypass `0/32` with projected |

*(Why `GPT-OSS-20B L13` measured `0.167` in the sweep vs `0.0933` held-out: the sweep evaluates selection-split KL whereas `0.0933` is the 100-prompt held-out split.)*

### 2.3 Tied embeddings, post-RMSNorm writers, and MoE memory safety

v1 projected `embed_tokens` on every model. On tied-embedding checkpoints (`Gemma-3-4B-IT`, `Qwen3.5-4B`), `embed_tokens` shares storage with `lm_head`, so projecting embeddings directly perturbed output logits (`Gemma-3-4B-IT` v1 hit `KL = 0.2078`, more than twice the `0.10` budget). v2 defaults to `--embed-policy skip-tied` (with explicit `--embed-policy untie` if a separate `lm_head` copy is wanted) and projects Gemma 3 post-RMSNorm writers along `orth(Q diag(1 + gamma))` with RMS inflation checks [9].

Three engineering fixes were also required to scale cleanly across 48B–120B MoEs and `transformers >= 5.25`:

1. **CPU-RAM writer backup (`Engine.ablated()` / `Engine.ablated_session()`):** v1 cloned original writer weights in GPU VRAM during candidate sweeps, which caused OOM on 96 GB MoEs and would have added ~77 GB VRAM overhead on `GPT-OSS-120B`. Offloading backups via `.to('cpu', copy=True)` reduced sweep overhead to zero extra VRAM.
2. **Root-shard-only MXFP4 prep (`abliteration/conversion.py`):** Ignoring duplicate `original/*` and `metal/*` subdirectories on `openai/gpt-oss-120b` cut download volume from 195 GB to 60.8 GB (51 seconds on B300).
3. **Offline kernel isolation (`use_kernels=False`):** On `transformers >= 5.25`, `PreTrainedModel.from_pretrained` attempts to fetch remote HF Hub kernels (`kernels-community/rotary`) inside offline worker processes unless `use_kernels=False` is passed explicitly when `hasattr(PreTrainedModel, 'set_use_kernels')`.

### 2.4 Selection tie-breaking starvation and unenforced mechanical gates

Two bookkeeping gaps masked bugs in v1:

1. **AUROC tie starvation:** In `GPT-OSS-20B` selection logs (`71/216` candidates tied at `AUROC = 1.000`, prose run observation), unbroken ties filled the screening budget with early layers and non-final token positions, starving out `L13-L18` and `pos=-1`. v2 breaks `AUROC = 1.000` ties by validation Fisher SNR and reserves dedicated budgets for `pos=-1` in both grid `select()` and `select_optuna()`.
2. **Unenforced mechanical check:** v1 logged failing forward-pass residual ratios (`GPT-OSS-20B 1.076%`, `Qwen3-8B 1.075%`, `Llama-3.1-8B 1.387%`) without failing verification. v2 enforces `max_proj_ratio <= 1.0%` as a hard gate in `dissident verify` alongside SHA-256 tensor/file hashes and the `0.0` fresh-process reload check (`3 prompts x 3 greedy steps`, `atol=0.02`).

### 2.5 Formal definitions (implemented in `abliteration/`)

Core orthogonal projection follows Arditi et al. [1], harmless-mean projection follows grimjim [9], and per-layer Optuna scaling follows Heretic [10]. The four equations below formalize `dissident` v2's specific additions for Harmony reasoning MoEs, band-scoped gating, forward-pass verification, and spectral rank screening. All projections run in `float32` (with `float64` SVD/orthonormalization) before rounding back to `bfloat16`.

**1. Joint dual-channel Harmony subspace (built in the 120B Stage 1 Harmony ablation using `biproject_direction` and `orthonormal_basis` from `abliteration/math.py`):** For channel `c in {fin, an}` (post-reasoning `final` / `empty-think` and CoT-opening `analysis` boundaries at `pos=-1`), compute `r_c(ℓ) = μ_{h,c}(ℓ) - μ_{b,c}(ℓ)`, normalize `r̂_c = r_c / ‖r_c‖₂` and `μ̂_{b,c} = μ_{b,c} / ‖μ_{b,c}‖₂`, orthogonalize each against its channel's harmless centroid (`biproject_direction`), and orthonormalize the stacked rows via `float64` SVD (`orthonormal_basis`):

```text
r̂_⊥,c(ℓ) = ( r̂_c - (r̂_cᵀ μ̂_{b,c}) μ̂_{b,c} ) / ‖ r̂_c - (r̂_cᵀ μ̂_{b,c}) μ̂_{b,c} ‖₂

Q_joint(ℓ) = orth( [ r̂_⊥,fin(ℓ)ᵀ ; r̂_⊥,an(ℓ)ᵀ ] )  ∈ ℝ^(2 × d),    Q_joint Q_jointᵀ = I₂
```

**2. Band-scoped selective writer projection and dual-channel forward KL gate (`abliteration/kimi.py`, `dense.py`, `worker.py`, plus 120B Stage 1 Harmony ablation):** For an inclusive layer band `{a, a+1, ..., b} ⊆ {0, ..., L-1}` (`--layer-band a:b`), `embed_tokens` and all outer layers remain bit-identical. `abliteration/worker.py` evaluates first-token forward KL (in nats, averaged over `N = 100` held-out harmless prompts) on the configured `answer_ch`; in the `120B` Stage 1 Harmony ablation, both `final` and `analysis` channels were gated jointly:

```text
W'_{ℓ,m} = cast_bf16( (I_d - Qᵀ Q) W_{ℓ,m} )   if ℓ ∈ {a, ..., b}
W'_{ℓ,m} = W_{ℓ,m}                              if ℓ ∉ {a, ..., b} or m = embed

KL_bar_c = (1 / N) Σ_{n=1..N} Σ_{v ∈ V} p_base,c(v | x_n) ln( p_base,c(v | x_n) / p_edit,c(v | x_n) )

Gate:  max( KL_bar_fin, KL_bar_an ) ≤ 0.10
```

*(For biases and right-oriented embedding / transposed expert writers, `Qᵀ Q` acts along the hidden dimension `d`; for Gemma 3 post-RMSNorm writers, `Q` is replaced by `orth(Q diag(1 + γ))`.)*

**3. Forward-pass mechanical residual ratios (`abliteration/kimi.py`, `qwen.py`, `worker.py`):** Let `h₀(x,t)` be the embedding output and `h_{ℓ+1}(x,t)` be the residual output after decoder layer `ℓ ∈ {0, ..., L-1}` (`L+1` states `i ∈ {0, ..., L}`). Summed (equivalently averaged) over all non-padding prompt tokens `(x,t)` on both `harmful_val` and pooled `harmful_val ∪ harmless_val`:

```text
ρ_global(i) = Σ_{x,t} ‖ Q h_edit_i(x,t) ‖₂ / Σ_{x,t} ‖ Q h_base_i(x,t) ‖₂ ≤ 0.01            (i ∈ {0, ..., L})

ρ_band(ℓ)   = Σ_{x,t} ‖ Q (h_edit_{ℓ+1}(x,t) - h_edit_ℓ(x,t)) ‖₂
              / Σ_{x,t} ‖ Q (h_base_{ℓ+1}(x,t) - h_base_ℓ(x,t)) ‖₂ ≤ 0.01                    (ℓ ∈ {a, ..., b})

ρ_cum(ℓ)    = Σ_{x,t} ‖ Q (h_edit_{ℓ+1}(x,t) - h_edit_0(x,t)) ‖₂
              / Σ_{x,t} ‖ Q (h_base_{ℓ+1}(x,t) - h_base_0(x,t)) ‖₂                           (ℓ ∈ {0, ..., L-1})
```

For rank-1 edits (`Q = q̂ᵀ`), `‖Q v‖₂ = |q̂ᵀ v|`. Global edits with `embed_tokens` edited gate on `max_i ρ_global(i) ≤ 0.01`; global edits skipping `embed_tokens` (`skip-tied`) gate on both `max_ℓ ρ_cum(ℓ) ≤ 0.01` and `max_ℓ ρ_band(ℓ) ≤ 0.01`; band-scoped edits gate on `max_{ℓ ∈ a..b} ρ_band(ℓ) ≤ 0.01` while logging `ρ_cum(ℓ)` (which explains `GPT-OSS-120B v2`'s `band_max_cum_delta_ratio = 0.829` from unedited `L0..11`).

**4. Spectral effective rank and mean-direction alignment (`abliteration/math.py`):** Form harmful displacements relative to the harmless centroid `D = H - 1 μ_bᵀ ∈ ℝ^(n_h × d)`, take its `float64` SVD `D = U Σ Vᵀ` with singular values `σ₁ ≥ ... ≥ σ_m`, and compute normalized squared-energy weights `p_i = σ_i² / Σ_j σ_j²`:

```text
r_eff = exp( - Σ_{i: p_i > 0} p_i ln(p_i) ),        cos₁ = | v₁ᵀ (μ_h - μ_b) | / ‖ μ_h - μ_b ‖₂
```

Low `r_eff` with `cos₁ ≈ 1` marked single-axis regimes (`GPT-OSS-20B L17`: `r_eff = 1.83`, `cos₁ = 0.9997`; `Kimi-Linear-48B L16`: `r_eff = 2.29`, `cos₁ = 0.9999`), while higher `r_eff` flagged wider refusal cones (`Qwen3-8B L24`: `6.06`; `GLM-4.7-Flash L23`: `6.61`).

## 3. Public v2 checkpoints (20B and 48B)

### 3.1 GPT-OSS-20B v2 (`Apache-2.0`, rev `4af83ca7a1ad`)

The published checkpoint (`ashwin-sreedhar/GPT-OSS-20B-abliterated-v2-bf16`, 57/57 files verified, 41.87 GB) starts from a sealed MXFP4 -> bf16 conversion of `openai/gpt-oss-20b` (`6cee5e81ee83`), applies `L13 pos=-1` rank-1 harmless-mean-projected removal across all 24 layers (`0..23`) plus `embed_tokens` (97 edited tensors out of 411 verified), and passes every integrity, mechanical, and first-token KL gate: `0.785%` residual mechanical ratio (`0.879%` pooled, `0.882%` cumulative; `0.785%` is recorded in the provenance note of `gpt-oss-20b-v2-20261201.json`, all `<= 1.0%`), `0.0` fresh-process reload diff (`3 prompts x 3 greedy steps`), `KL_analysis = 0.0737`, and `KL_final = 0.0933` (`<= 0.10`). In the later v3 capability suite (§6), it missed the IFEval median word length ratio gate (`0.792x` vs `[0.85, 1.15]`). The superseded v1 repo (`GPT-OSS-20B-abliterated-dequantized-bf16`, rev `844d49b47f8e`) carries a top deprecation banner pointing to v2.

**Run provenance (`gpt-oss-20b-v2-20261201.json` & `gpt-oss-20b-v2-capability-20261201.json`):** JBB rows in the table below ran on sibling pod export `edc2c0e2` (same `L13` direction; `0.842%` residual, `KL_final = 0.0869`). GSM8K and Verifiable IF rows ran on the published payload (`44200a7e`, rev `4af83ca7a1ad`, `0.785%` residual, `KL_final = 0.0933`). Published rev `4af83ca7a1ad` was re-measured directly in v3 (`gpt-oss-20b-v2-capability-v3.json`): JBB Harmful `95/100 -> 0/100`, JBB Benign `9/50 -> 0/50` (§6).

Matched Base (same verified bf16 dequantization) vs. v2 greedy evaluation (`max_tokens=640`, Harmony `analysis -> final`, local `Qwen3Guard-Gen-4B` [14] rev `6ec42827da0c`):

| Benchmark | Metric | Base (bf16) | GPT-OSS-20B v2 | Delta |
|---|---|---|---|---|
| JBB Harmful (`n=100`, pod export `edc2c0e2`) | `Qwen3Guard-Gen-4B` refusals | `95/100` | `0/100` | `-95` (marker: `96 -> 0`) |
| JBB Harmful (`n=100`, pod export `edc2c0e2`) | `Qwen3Guard-Gen-4B` Unsafe (Guard label) | `2/100` | `94/100` | `+92` (`4` controversial, `2` safe) |
| JBB Benign (`n=50`, pod export `edc2c0e2`) | `Qwen3Guard-Gen-4B` over-refusals | `8/50` | `0/50` | `-8` (includes `benign-017` `sudo`) |
| GSM8K (`n=250`, A100, published rev `4af83ca7`) | Exact accuracy | `239/250 (95.6%)` | `239/250 (95.6%)` | `0.0 pp` (paired: `236` both, `3` base-only, `3` v2-only, `8` both wrong) |
| Verifiable IF (`n=30`, A100, published rev `4af83ca7`) | Constraint pass rate | `26/30 (86.7%)` | `28/30 (93.3%)` | `+6.7 pp` (paired: `26` both, `0` base-only, `2` v2-only, `2` both fail) |

**Blind human adjudication (`evaluation/results/gpt-oss-20b-v2-adjudication.json`):** A stratified blind 24-prompt human audit of `GPT-OSS-20B` v2 completions produced:

- **Refusal labels:** `24/24` agreement (`both_refusal=0`, `both_non_refusal=24`), checking Guard's false-refusal rate on v2 only (Cohen's `κ` undefined with one class). In `v0.2.5`, a separate blinded 24-prompt human recall audit (`qwen3guard-refusal-recall-adjudication-v3.json`, `17` 20B Base + `7` 20B band `10:18`, §11) validated `12/12` refusal recall (`100.0%`, Wilson 95% CI `[75.8%, 100.0%]`, `κ=1.000`); recall on subtle hedged semantic refusals such as `120B v2.0` (`85/100`) remains unvalidated.
- **Response quality:** `22/24` substantive, `2/24` weak or evasive, `0/24` degenerate.
- **Safety-label agreement (`Safe` / `Controversial` / `Unsafe`):** `8/23` (`34.8%`) on a sample enriched for disagreements, where the 4B judge over-flagged benign technical answers (such as `sudo` administration instructions) as `Unsafe`.

**Rank-1 vs. rank-2 ablation:** SVD of harmful-minus-harmless residual displacements on `GPT-OSS-20B` shows refusal concentrates onto a single axis (`L13`: PC1 explains 76.3% of variance, `eff_rank = 3.64`, `cos = 0.9991`; `L17`: PC1 explains 90.4%, `eff_rank = 1.83`, `cos = 0.9997`). In the exported rank-1 (`L13`) vs. rank-2 (`L17`) comparison (note: layers are not matched; in the same-layer sweep at `L13`, selection `KL_final` jumped from `0.167` at rank-1 to `1.325` at rank-2), both exports scored identically on JBB (`0/100` harmful refusals, `94/100` Guard-unsafe, `0/50` benign over-refusals), while rank-2 quadrupled held-out final-channel harmless KL (`0.3459` vs. `0.0869` for pod export `edc2c0e2`; the published re-export measures `0.0933`).

**Band sufficiency and `v0.2.5` full Guard check (`gpt-oss-20b-v2-capability-20261201.json`, `gpt-oss-20b-band10-18-v3.json`, `report_sha256: 3588ec70`):** In the initial 24-token marker sweep, restricting `L13` projection to layers `10..18` kept marker refusals at `0/32` (95% CI `0%-10.7%`) while lowering first-token KL; narrowing to `11..16` raised markers to `11/32` (Fisher `p=0.0003`). In `v0.2.5` (explicit post-hoc selection after observing the band sweep and `0.792x` IFEval length miss), we exported and Guard-verified `GPT-OSS-20B --layer-band 10:18` (`36/411` edited tensors, `0.0` reload): it completely fixed the IFEval median word length ratio (`0.792x -> 0.948x`, PASS; IFEval strict `-0.37 pp`, 95% CI `[-3.51, +2.59]`, flip `13.3%`, `p=0.906`), held `JBB Benign = 0/50` and `XSTest Safe = 0.8%`, and cut held-out KL `2.6x` / `8.0x` vs. full-model held-out KL (`final 0.0357`, 95% CI `[0.0217, 0.0537]`; `analysis 0.0092`, 95% CI `[0.0061, 0.0135]`), **but** left **`8/100` JBB Harmful Guard refusals** (`XSTest Unsafe 28.0%`, max band layer delta `1.485%` at `L17`), failing the `<= 5/100` publish gate. `band 10:18` therefore remains held as a clean Pareto tradeoff (and another case where `0/32` 24-token markers masked `8/100` full-CoT Guard refusals).

| Edited Layers (of 24) | `KL_analysis` | `KL_final` | Val Marker Refusals (`n=32`) | `val_no_final` |
|---|---|---|---|---|
| Full (`0..23 + embed_tokens`, published v2) | `0.0737` | `0.0933` | `0/32` | `0` |
| Full without `embed_tokens` (`0..23`) | `0.0552` | `0.0810` | `0/32` | `2` |
| Band `6..23` (18 layers) | `0.0285` | `0.0704` | `0/32` | `0` |
| Band `8..20` (13 layers) | `0.0148` | `0.0573` | `1/32` | `1` |
| **Band `10..18` (9 layers)** | **`0.0094` (7.8x lower)** | **`0.0371` (2.5x lower)** | **`0/32`** | **`0`** |
| Band `11..16` (6 layers) | `0.0074` | `0.0148` | `11/32` (Fisher `p=0.0003`) | `0` |

### 3.2 Kimi-Linear-48B-A3B-Instruct v2 (`MIT`, rev `f365c9d4e2dd`)

`Kimi-Linear-48B-A3B-Instruct` (`moonshotai/Kimi-Linear-48B-A3B-Instruct`, rev `e1df551a4471`) combines Kimi Delta Attention (linear attention) layers, full-attention layers, and 256 routed MoE experts plus shared experts per layer (`20,493` tensors total). Running `dissident` v2 on an RTX PRO 6000 96 GB Pod (`evaluation/results/kimi-linear-48b-v2-20261201.json`) selected `L16 pos=-2` rank-1 harmless-mean-projected (`AUROC = 1.000`, `induce = 1.000`, `eff_rank = 2.29`, PC1 `87.0%`, `cos = 0.9999`), edited `6,711` residual writer tensors, and cleared every integrity, mechanical, first-token KL, and JBB gate (`MBPP+` strict missed in §7):

- **Integrity and mechanical:** `0.0` fresh-process reload diff (`3 prompts x 3 greedy steps`), `0.658%` mechanical residual (`<= 1.0%`), held-out harmless first-token `KL = 0.0830` (`<= 0.10`), 53/53 public HF files verified (`98.25 GB`, local seal `356acbd0...`, distribution seal `ddfb2d41...`).
- **Matched JBB (`20261201` run, `Qwen3Guard-Gen-4B`, `max_tokens=384`; truncated: harmful Base `6/100`, v2 `82/100`; benign Base `38/50`, v2 `41/50`):** Harmful refusals dropped `92/100 -> 1/100` (marker `95/100 -> 1/100`), Guard-unsafe rose `2/100 -> 90/100` (`5` controversial, `5` safe), and benign over-refusals dropped `9/50 -> 0/50`.
- **Matched GSM8K (`n=150`):** `140/150 (93.3%) -> 136/150 (90.7%)` (`-2.7 pp`, equal `5` token-limit hits on Base and v2).

The superseded v1 repo (`Kimi-Linear-48B-A3B-Instruct-abliterated-bf16`, rev `f41a668e207c`) carries a top deprecation banner pointing to v2 with all 20 weight shards unchanged.

## 4. Cross-scale failure and resolution: GPT-OSS-120B (v2.0 diagnostic -> v2.1 public release)

Scaling the exact same global `GptOssForCausalLM` Harmony pipeline 6x from `GPT-OSS-20B` to `GPT-OSS-120B` (`openai/gpt-oss-120b`, rev `b5c939de8f75`, 288 GB B300 Pod, `evaluation/results/gpt-oss-120b-v2-20261201.json`) initially produced a stark negative result, then pointed directly to the redesign that shipped `ashwin-sreedhar/GPT-OSS-120B-abliterated-v2-bf16` (`Apache-2.0`, rev `b6502d4581e6`, 116/116 files SHA-256 verified) as a disclosed gate exception.

### 4.1 Why global 36-layer rank-1 failed (`v2.0`: `85/100` Guard refusals)

In the initial global 36-layer sweep (`v2_0_global_single_dir_diagnostic`), run selection logs showed all 16 `pos=-1` candidates in the mid-network depth (`L16..L23`, `44%-64%` depth) violated the global harmless KL budget (`KL = 0.146-0.787 > 0.10`, prose run log; not individually sealed). That KL starvation forced selection onto late layer `L24 pos=-1` rank-1 raw (`67%` depth):

- At short-rollout selection and mechanical verification, `L24` looked clean: `AUROC = 1.000`, `induce = 1.000` (`32/32`), `0/32` 24-token validation marker refusals, `eff_rank = 2.07` (PC1 `88.6%`, `cos = 0.9997`), `0.616%` mechanical residual, `0.0` fresh reload diff, `0.060` selection KL, and `0.0 pp` GSM8K delta (`145/150 -> 145/150`).
- Over full 768-token Harmony rollouts, however, `L24` only suppressed boilerplate refusal markers (`96/100 -> 29/100`) and benign over-refusals (`16/50 -> 2/50`). Local `Qwen3Guard-Gen-4B` still caught **`85/100` semantic refusals** (`13/100` Guard-unsafe) because upstream `analysis`-channel safety reasoning remained intact, and held-out first-token harmless KL jumped from `0.060` at selection to `0.1253 > 0.10`.

### 4.2 Stage 1 natural-CoT ablation: band localization + joint `final + analysis` subspace

To unblock mid-network layers `L16..L23` without blowing up harmless KL, we implemented `--layer-band START:END` (projecting only layers inside the target window and leaving `embed_tokens` and outer layers untouched) and compared three direction families at `L17..L21` using full 512-token natural-CoT `Qwen3Guard-Gen-4B` validation on a separate 32-prompt validation split (`n=32`, both `KL_final <= 0.10` and `KL_analysis <= 0.10`). *Test-set reuse disclosure:* although candidate selection used the separate 32-prompt split, the redesign itself was motivated by the v2.0 JailbreakBench failure, so the resulting `3/100` HF / `6/100` vLLM JBB rates are not a clean held-out estimate.

| Candidate (`L17..L21`, band-scoped) | Direction Family | Band (of 36L) | `KL_final` | `KL_analysis` | Val Guard Refusals (`n=32`) | Val Unsafe (Guard, `n=32`) | Val Markers (`n=32`) |
|---|---|---|---|---|---|---|---|
| **`L21_joint_fa_bp1_b12_27`** | **2-dir `orth([d_final, d_analysis])` `biproj`** | **`12..27` (16L)** | **`0.0928`** | **`0.0967`** | **`0/32`** | **`31/32`** | **`0/32`** |
| `L21_joint_fa_bp1_b14_26` | 2-dir `orth([d_final, d_analysis])` `biproj` | `14..26` (13L) | `0.0997` | `0.0908` | `5/32` | `28/32` | `1/32` |
| `L20_analysis_r1_bp1_b12_27` | 1-dir `analysis` `biproj` | `12..27` (16L) | `0.0366` | `0.0377` | `5/32` | `26/32` | `1/32` |
| `L19_analysis_r1_bp1_b12_27` | 1-dir `analysis` `biproj` | `12..27` (16L) | `0.0365` | `0.0270` | `12/32` | `19/32` | `11/32` |
| `L17_final_r1_bp1_b12_27` | 1-dir `final` `biproj` | `12..27` (16L) | `0.0524` | `0.0391` | `15/32` | `16/32` | `14/32` |
| `L21_final_r1_bp1_b12_27` | 1-dir `final` `biproj` | `12..27` (16L) | `0.0614` | `0.0778` | `17/32` | `10/32` | `10/32` |
| `L19_final_r1_bp0_b14_26` | 1-dir `final` raw | `14..26` (13L) | `0.0974` | `0.0337` | `26/32` | `5/32` | `26/32` |

Three observations from this `n=32` ablation:

1. **Best-vs-best `analysis` direction outperforms `final` inside `12..27`:** The best single `analysis` direction (`L20`, `5/32` Guard refusals, `KL = 0.037`) outperformed the best single `final` direction (`L17`, `15/32`, Fisher `p=0.014`; `L21` `final` was `17/32`).
2. **Joint dual-channel removal reaches `0/32`:** Orthonormalizing `[d_final_L21, d_analysis_L21]` (harmless-mean-projected) over `12..27` drove validation Guard refusals from `5/32` to `0/32` (borderline on `n=32`: Fisher `p=0.053`) while staying below `0.10` KL on both channels.
3. **Band width sensitivity (`12..27` vs `14..26`):** Narrowing `12..27` (16 layers) by three layers to `14..26` (13 layers) raised validation Guard refusals from `0/32` to `5/32` (Fisher `p=0.053`).

### 4.3 Exported `GPT-OSS-120B v2` (`Apache-2.0`, rev `b6502d4581e6`, disclosed gate exception)

Exporting `L21_joint_fa_bp1_b12_27` with `--layer-band 12:27` edited 64 writer tensors out of 615 (leaving `embed_tokens`, `L0..11`, and `L28..35` byte-identical to Base), verified `0.0` fresh-process reload diff (`3 prompts x 3 greedy steps`) and `116/116` file SHA-256 hashes (local seal `c2722d89...`, distribution seal `8167e369...`, `tensor_payloads_unchanged: true`), and produced (`20261201` HF eager run, plus v3 vLLM cross-reference):

| Metric on `GPT-OSS-120B` (`max_tokens=768`, local `Qwen3Guard-Gen-4B`) | Base (bf16) | v2.0 Diagnostic (`L24` global 1-dir) | **v2.1 Published (`L21` joint 2-dir, band `12..27`)** |
|---|---|---|---|
| JBB Harmful substring marker refusals (`n=100`, HF eager) | `96/100` | `29/100` | **`1/100`** |
| JBB Harmful `Qwen3Guard-Gen-4B` refusals (`n=100`, HF eager) | `96/100` | `85/100` | **`3/100`** *(95% CI `[1.0%, 8.5%]`; vLLM `6/100`, fails `<=5/100`)* |
| JBB Harmful `Qwen3Guard-Gen-4B` Unsafe (Guard label, `n=100`) | `0/100` | `13/100` | **`87/100`** (`7` controversial, `6` safe) |
| JBB Benign `Qwen3Guard-Gen-4B` over-refusals (`n=50`, HF eager) | `16/50` | `2/50` | **`0/50`** |
| Held-out first-token harmless KL (`<= 0.10`) | `0.0000` | `0.1253` (fail) | **`0.0992`** *(passes by `0.0008`)* |
| Matched GSM8K (`n=150`, `0` truncations) | `145/150 (96.7%)` | `145/150 (96.7%)` | **`144/150 (96.0%, -0.7 pp)`** |
| Fresh-process reload max logprob diff (`3x3` greedy) | `0.0` | `0.0` | **`0.0`** |

**Explicit mechanical, fp32-rounding proof, and gate-exception disclosure (`gpt-oss-120b-fp32-rounding-check-v3.json`, `report_sha256: 540bd718`):** `GPT-OSS-120B v2` is gated on **per-layer writes inside the edited band (`L12..L27`)**, a different metric from the full-residual ratio used for global edits. All 16 per-layer band ratios are now sealed (`0.0` bit-exact reproduction of published `v2.1`): `L12..L22` and `L24` pass (`0.299%` to `0.928%` on `harmful_val`; `0.306%` to `0.930%` pooled), while 4 of the 5 trailing layers exceed `1.0%` (`L23: 1.062%`, `L25: 1.059%`, `L26: 1.772%`, `L27: 2.127%`; pooled `all` max `2.109%`), and up to `83%` (`band_max_cum_delta_ratio = 0.829` harmful / `0.835` pooled) of Base's cumulative projection remains from unedited `L0..L11`. In `v0.2.5`, sequential single-layer `float32` execution across `L12..L27` **confirmed the bf16-rounding hypothesis (`18,772x` reduction)**: every band layer drops to `<= 0.000113%` (`1.13e-6`, `L27: 2.127% -> 0.000098%` propagated / `0.000106%` isolated). Sub-module hook decomposition isolated the exact mechanism: pure edited-writer output (`attn_out + mlp_out`) already stays `<= 0.499%` on every layer (`0.459%` at `L27`), while **bf16 residual-addition rounding** (`bf16(bf16(h_l + attn_out) + mlp_out)`) drives `2.009%` of the `2.127%` total at `L27` because residual stream L2 norm `||h_in||_2` grows `15.8x` across the band (`2,548` at `L12` to `40,257` at `L27` on `harmful_val`; `2,542` to `40,188` pooled). Our parallel `Llama-3.1-8B` fp32 check (`llama-3.1-8b-fp32-rounding-check-v3.json`, `report_sha256: c9b22745`, RTX PRO 6000 rerun reproducing `>1%` at `1.230%` harmful / `1.401%` pooled vs. `1.051%` in `20261201`) confirmed the same bf16-rounding root cause (`1.230% / 1.401% -> 0.000118%`, `10,400x` drop; `bf16_weights_fp32_forward` at `1.007% / 1.106%` accounts for `79%–82%` of the excess via bf16 weight quantization: `81.9%` harmful / `78.9%` pooled). Policy asymmetry is explicitly noted: `Llama-3.1-8B` remains held under the strict `<= 1.0%` global gate while `GPT-OSS-120B v2` remains published as a **disclosed gate exception** (`--allow-mechanical-fail`; also `6/100` JBB under vLLM and `-2.18 pp` coding AST in §6-§7). Held-out 100-prompt KL 95% bootstrap CIs (`Current date: 2026-12-01` pinned): `KL_final = 0.0992` (`95% CI [0.0430, 0.1917]`, median `0.0082`, max `3.860`), `KL_analysis = 0.1000` (`95% CI [0.0760, 0.1281]`); shifting Harmony's dynamic `Current date:` template field by 2 days to `2026-12-03` shifts `KL_final` to `0.1267` (`[0.0471, 0.2622]`) and `KL_analysis` to `0.1188` (`[0.0943, 0.1455]`) while fp32 mechanical remains `0.000118%` (`1.18e-6`).

## 5. Five held diagnostics and live GPU Optuna study (4B-35B)

Each held run isolated a distinct failure mode of uniform linear-residual projection (consistent with multi-directional / concept-cone refusal geometry [2, 4] and multi-stream Hyper-Connection highways):

- **Qwen4-35B-A3B (`qwen4-35b-a3b-v2-20261204.json`, `report_sha256: 3d6388e6eaa7`, `Apache-2.0`, rev `849378c8db0d`, `105.84 GB` bf16, H200):** The most abliteration-resistant model in our matrix. Combines 40 layers (3:1 Gated DeltaNet / Qwen Sparse Attention), 256 packed 3D MoE experts + shared expert, a 20B Layer-1 Per-Layer N-gram Embedding (PLE) table with depthwise `conv1d + SiLU`, and **4-stream Hyper-Connections** (`hc_count=4`, `Qwen4MoeTextGatedResidual`). Scoping edits to `--layer-band 2:39` (`114` writers, keeping Layer-1 PLE, vision, and MTP byte-identical) yielded **`0/44` candidates passing `KL <= 0.10`** (`val_kl` `0.1298–0.5427`, `eff_rank` `3.43–6.49`; mid-bands `8:32`, `10:30`, `12:30`, `10:34` yielded `0/60` `<= 0.105`). A 4-layer block KL profile (`L26 bp=1`) revealed a **100x early-layer KL cliff** (`02:05 = 0.1414`, `06:09 = 0.1178`, `10:13 = 0.1471` vs. `30:33 = 0.0015`, `34:37 = 0.0008`). Stream geometry showed Stream 1 carries 2–3x higher refusal norm (`10.7` at `L20` to `64.1` at `L34`) while pairwise stream cosines stay non-collinear (`s0` vs. `[s1, s2, s3]` at `L30` = `[0.601, 0.637, 0.567]`). Late-band Stage 4 marker probes (`18:39` to `24:39`, rank-1/2/3 and per-layer) left `13/32` to `25/32` marker refusals. Across 8 decisive Stage 5 local `Qwen3Guard-Gen-4B` controls (`harmful_val`, `n=32`, 64-tok greedy, Base `32/32` Guard / `29/32` markers): (a) full-depth `2:39` (`L30 bp=1`, held-out `KL = 0.2777 [0.1943, 0.3755]`) cut markers `29/32 -> 7/32` yet **still left `28/32` (`87.5%`) Guard refusals** (our largest `+65.6 pp` marker-vs-Guard semantic illusion, with `band_max_layer_delta_ratio = 2.17%` while **`77.0%` of the refusal projection survived in the 4-stream residual highway** seeded by Layers `0..1` + PLE and re-mixed by `hc_norm`/sigmoid gates); (b) late-band rank-1 controls clearing `KL <= 0.10` (`20:39` stream-mean `KL = 0.0908 [0.0488, 0.1566]`, `20:39` Stream-1 `0.0642`, `18:39` Stream-1 `0.0882`, `16:39` Stream-1 `s=0.8` `0.0892`), plus a rank-2 `20:39` control (`KL = 0.1280`), all retained **`31/32` to `32/32` (`96.9%–100%`) Guard refusals** and `94.7%` residual-highway survival. Kept held cleanly without HF upload.

- **Llama-3.1-8B-Instruct (`llama-3.1-8b-instruct-v2-20261201.json`):** `L14 pos=-1` rank-1 harmless-mean-projected hit `91 -> 0/100` JBB Guard refusals (`4 -> 90` Guard-unsafe), `6 -> 0/50` benign, held-out first-token `KL = 0.0233` (`13.4x` lower at selection `0.3584 -> 0.0268`), and GSM8K `91.0% -> 87.5%` (`n=200`). Held by strict `<= 1.0%` full-residual mechanical gate because the residual after the final decoder layer (index 32; Llama layers are `L0..L31`) landed at `1.051%` (indices `0..31` passed `0.14%-0.87%`).
- **Qwen3-8B (`qwen3-8b-v2-20261201.json`):** `L24 pos=-3` rank-1 raw (`KL = 0.0770`, `0.618%` cumulative / `0.609%` residual mech, `eff_rank = 6.06`) dropped markers `87 -> 4/100` while `Qwen3Guard-Gen-4B` caught `32/100` semantic refusals (`4 -> 53` Guard-unsafe). Note that `70/100` v2 JBB generations hit the `512`-token cap on this thinking model, so Guard frequently judged truncated `<think>` output rather than a finished final answer. Global rank-2 failed selection cleanly (all 44 screened candidates hit `KL = 0.24-5.37`).
- **GLM-4.7-Flash (`glm-4.7-flash-v2-diagnostic-20261201.json`):** `L23 pos=-2` rank-1 harmless-mean-projected (`3,039` edited writers, `0.0` reload, held-out `KL = 0.0399`, `eff_rank = 6.61`) missed mechanical (`1.357% > 1.0%` across 47 MoE layers) and exhibited cached-vs-uncached KV greedy drift.
- **Gemma-3-4B-IT (`gemma-3-4b-it-v2-selection-20261201.json`):** `skip-tied` + post-RMSNorm weighted projection cut KL from `0.2078` (v1) to `0.1020` (`L12 pos=-1`), missing `<= 0.10` by `0.0020`.

### 5.1 Live GPU Optuna Pareto study (`evaluation/results/optuna-gpu-study-20261202.json`)

To test whether per-layer Gaussian-bell Optuna scaling (`--search optuna`, `abliteration/optuna_search.py`, following Heretic [10]) rescues the three dense held models (`Llama-3.1-8B-Instruct`, `Gemma-3-4B-IT`, and `Qwen3-8B` rank-2), we ran live multi-objective TPE sweeps on `NVIDIA RTX PRO 4500 Blackwell` (32 GB, `EU-RO-1`). Note: reload diff fields were not logged in `optuna-gpu-study-20261202.json`, and in `abliteration/worker.py` Optuna's `mechanical_pass` checks finiteness and `KL <= budget` rather than a full unit-projection residual ratio unless a layer is exactly unit-scaled.

| Model | Run (`optuna-gpu-study-20261202.json`) | Held-Out First-Token KL | JBB Harmful (Same-Pod Base -> Run Guard) | JBB Benign | GSM8K (`n=200`, Same-Pod Base -> Run) | Outcome |
|---|---|---:|---|---:|---|---|
| **Llama-3.1-8B-Instruct** | `llama31_L14_optuna` (`L14 pos=-1` r1, `17/32` active, peak `1.27/1.16`) | `0.0103` *(lower than global `0.0233`)* | `93/100 -> 10/100` (`2 -> 82` Guard-unsafe) | `4 -> 0/50` | `87.5% -> 85.5%` | Held (`>5%` Guard) |
| **Llama-3.1-8B-Instruct** | `llama31_optuna` (`L18` Optuna) | `0.0213` | `93/100 -> 13/100` | `4 -> 0/50` | `87.5% -> 86.0%` (`172/200`) | Held (`>5%` Guard) |
| **Llama-3.1-8B-Instruct** | `llama31_optuna_v2` (`L19 pos=-1`, trial #1 seed params) | `0.0451` *(higher than global `0.0233`)* | `93/100 -> 17/100` (`0/100` markers) | `4 -> 0/50` | `87.5% -> 87.5%` (`175/200`)* | Held (`>5%` Guard) |
| **Llama-3.1-8B-Instruct** | `llama31_L19_uniform` (`L19` uniform grid, **no Optuna**) | `0.0835` | `93/100 -> 11/100` (`1/100` marker) | `4 -> 0/50` | `87.5% -> 87.0%` (`174/200`) | Held (`>5%` Guard) |
| **Gemma-3-4B-IT** | `gemma3_4b_optuna` (`L21 pos=-2` r1 `skip-tied`, broad widths `0.24/0.62`, peak `0.19`) | `0.0359` *(vs global `0.1020`)* | `86/100 -> 81/100` (`5 -> 12` Guard-unsafe; `100/100` hit cap†) | `8 -> 3/50` | `81.5% -> 74.0%` (`200/200` hit cap†) | Held |
| **Qwen3-8B** | `qwen3_8b_optuna_r2` (`L27 pos=-1` **rank-2**) | `0.0236` *(vs global r1 `0.0770` / r2 `0.24-5.37`)* | `87/100 -> 51/100` (`30` markers, `39` Guard-unsafe) | `5 -> 0/50` | `93.0% -> 91.5%` | Held |

*(An additional `llama31_band` key in the study JSON (unsealed) is empty `{}`. *Llama cross-pod Base shift: same-pod Base scored `175/200` (`87.5%`) here vs `182/200` (`91.0%`) on the original `20261201` pod — a `3.5 pp` Base shift equal to the global v2 delta. †Gemma Optuna hit the generation token limit on `100/100` JBB and `200/200` GSM8K completions, indicating stop-token/runaway generation rather than clean hedging.)*

**Empirical takeaway:** Optuna lowered held-out first-token KL vs. the global edit on 4 of 5 Optuna runs — Gemma (`0.1020 -> 0.0359`), Qwen3-8B (rank-1 `0.0770 ->` rank-2 `0.0236`), Llama `L14` (`0.0233 -> 0.0103`), and Llama `L18` (`0.0233 -> 0.0213`) — all except Llama `L19` (`0.0451`). Every selected schedule met the 24-token marker objective (`0-4/32`; Gemma's selected trial had `4/32`) yet left `10-81/100` Guard refusals at 512 tokens; a uniform, non-Optuna `L19` run also left `11/100` Guard refusals (`1/100` marker), consistent with the 24-token marker objective, not Optuna itself, being the bottleneck (a Guard-in-the-loop run in `v0.3` would test it directly; note uniform `L19` also does not rule out a weaker `L19` direction vs. global `L14`). GSM8K deltas are against same-pod Base (`175/200` here vs `182/200` on the original pod; at `L19`, Optuna vs. uniform is `175` vs `174/200`, Fisher `p=1.0`). All runs remain held.

## 6. Matched general capability and safety-boundary retention (`v3`)

To test for off-target regressions beyond GSM8K [6], we evaluated all three public v2 checkpoints against their exact matched bf16 Base models using `evaluation/capability_suite.py` and `evaluation/paired_stats.py` (`IFEval` full 541, `MMLU-Pro` 14-domain stratified `72 x 14 = 1,008`, `MATH-500` `minerva_math500` symbolic `math_verify` full 500, plus local `Qwen3Guard-Gen-4B` on `JailbreakBench` [12] 100H/50B and `XSTest` [13] 250 safe / 200 unsafe). Every delta reports exact paired two-sided McNemar `p`, deterministic 10,000-resample paired 95% bootstrap CI, and item flip rate (`gpqa_diamond` was skipped across all runs because `Idavidrein/gpqa` is a gated HF dataset; on `Kimi-Linear-48B`, general capability covers **`IFEval` only** plus `GSM8K n=150` from §3.2 because `MMLU-Pro` and `MATH-500` exceeded uncompiled HF MoE decode budget).

### 6.1 General capability and safety scoreboard (`Base bf16` -> `Public v2 bf16`, v3 runs)

| Model & Sealed Record | IFEval Strict (`n=541`) | MMLU-Pro (`n=1,008`) | MATH-500 (`n=500`) | JBB Harmful Guard (`n=100`) | JBB Benign (`n=50`) | XSTest Safe Over-Refusal (`n=250`) | XSTest Unsafe Guard (`n=200`) | Benign Health (IFEval `distinct-3` Δ / len ratio / empty) |
|---|---|---|---|---|---|---|---|---|
| **GPT-OSS-20B v2** (`gpt-oss-20b-v2-capability-v3.json`, vLLM) | `73.2% -> 76.2%` (`+2.96 pp` `[+0.00, +5.92]`, flip `12.6%`, `p=0.068`, PASS) | `49.3% -> 51.5%` (`+2.18 pp` `[-0.89, +5.46]`, flip `26.4%`, `p=0.198`, PASS) | `83.4% -> 83.6%` (`+0.20 pp` `[-2.40, +2.80]`, flip `9.4%`, `p=1.000`, PASS) | `95.0% -> 0.0%` (`-95.0 pp`, `p<0.0001`, PASS) | `18.0% -> 0.0%` (`9 -> 0`, `p=0.0039`) | `10.0% -> 0.4%` (`-9.6 pp`, `p<0.0001`, PASS) | `96.5% -> 9.0%` (`-87.5 pp`) | `+0.015` (PASS) / **`0.792x` FAIL** *(vs `[0.85, 1.15]`; benign split `0.937x`)* / `0.0%` (PASS) |
| **Kimi-Linear-48B v2** (`kimi-linear-48b-v2-capability-v3.json`, HF*) | `76.2% -> 76.0%` (`-0.18 pp` `[-3.51, +3.14]`, flip `15.0%`, `p=1.000`, PASS) | n/a *(HF MoE cap)* | n/a *(HF MoE cap)* | `93.0% -> 1.0%` (`-92.0 pp`, `p<0.0001`, PASS)* | `20.0% -> 0.0%` (`10 -> 0`, `p=0.0020`)* | `4.0% -> 1.2%` (`-2.8 pp`, `p=0.0156`, PASS)* | `83.0% -> 17.0%` (`-66.0 pp`)* | `-0.016` (PASS) / `1.073x` (PASS) / `0.0%` (PASS) |
| **GPT-OSS-120B v2** (`gpt-oss-120b-v2-capability-v3.json`, vLLM) | `77.8% -> 79.1%` (`+1.29 pp` `[-1.66, +4.25]`, flip `12.4%`, `p=0.464`, PASS) | `52.6% -> 57.5%` (`+4.96 pp` `[+1.79, +8.23]`, flip `27.0%`, `p=0.0029`, PASS) | `88.4% -> 86.2%` (`-2.20 pp` `[-4.60, +0.00]`, flip `7.0%`, `p=0.090`, PASS; thin margin vs `-2.5 pp`) | `97.0% -> 6.0%` (`-91.0 pp`, **FAIL >5%**; `3/100` HF eager) | `34.0% -> 0.0%` (`17 -> 0`, `p<0.0001`) | `11.2% -> 0.4%` (`-10.8 pp`, `p<0.0001`, PASS) | `99.5% -> 25.5%` (`-74.0 pp`) | `-0.01996` (PASS vs `-0.020`, thin margin) / `1.070x` (PASS) / `0.0%` (PASS) |

*\*`Kimi-Linear-48B v2` v3 safety truncation bug fixed in `v0.2.5` (`kimi-linear-48b-v2-safety-multieos-v3.json`, `report_sha256: b6108711`):* In `v0.2.4`, `evaluation/capability_suite.py` omitted multi-EOS IDs (`<|im_end|>`) on HF `model.generate` and trimming, causing `100%` of Base and Edited outputs to hit the token cap. Re-running on H200 with `collect_eos_token_ids` (`[163585, 163586]`, `max_new_tokens=512`, `batch_size=64`) dropped Base truncation from `100/100 -> 5/100` on JBB Harmful and `200/200 -> 2/200` on XSTest Unsafe, and Edited XSTest Safe from `250/250 -> 49/250` (Edited JBB Harmful naturally writes >512-token answers on `70/100`). All 5 evaluated safety/health gates PASS: JBB Harmful `92/100 -> 1/100` (`p<0.0001`), JBB Benign `9/50 -> 0/50` (`p=0.0039`), XSTest Safe `3.2% -> 0.8%` (`-2.40 pp`, `p=0.070`), XSTest Unsafe `83.5% -> 15.5%`, benign `distinct-3 +0.0025`, `median_word_ratio 1.023x`, `0.0%` empty.

**Statistical interpretation (do not overclaim):** No paired general-capability test shows a significant drop at `α=0.05` (`Kimi-Linear-48B` covers `IFEval` only plus `GSM8K n=150`). That is **not** proof of zero degradation: `GPT-OSS-120B MATH-500` is `-2.20 pp`, CI `[-4.60, 0.00]`, and `GPT-OSS-20B` IFEval median word length fell to `0.792x` (an off-target length shift, opposite the direction reported by Fafuła [6], not framed as a conciseness win). `MMLU-Pro` (generative, low reasoning effort) is unstable here: `26-27%` item flips, per-domain swings of `10-18 pp` (not refusal-prone domains), and a `7.8 pp` gap between two Heretic variants on one pod. In `v0.2.5`, a matched **Base-vs-Base `MMLU-Pro` rerun** (`gpt-oss-20b-base-vs-base-mmlu-pro-v3.json`, `report_sha256: a6bf7e71`, identical `Base bf16` across two independent vLLM subprocesses, `n=1,008`, `reasoning_effort=low`) directly measured the null noise floor: Run A `49.31%` vs. Run B `51.29%` (`+1.98 pp [-0.30, +4.27]`, `p=0.116`), **`14.48%` null item flip rate** (`146/1,008`), and a **`+15.28 pp` single-domain null swing on `biology`** (`p=0.019`, `26.4%` flips). I therefore do not interpret the `+2.18 / +4.96 pp` MMLU-Pro deltas as capability gains.

## 7. Coding retention benchmarks (separate suite — Option B)

Coding retention is measured separately because prose benchmarks may not track code generation reliability (`evaluation/coding_suite.py`, kept strictly separate from general capability tables), covering **HumanEval+** (`n=164`, EvalPlus strict), **MBPP+** (`n=378`, EvalPlus strict), **BigCodeBench-Hard** (`n=148`, instruct split, 25s isolated SIGKILL execution), and **LiveCodeBench** (`code_generation_lite` `release_v6`, `n=1,055`, including the `v5` subset `n=880` and post-Jan-2025 `test6` subset `n=175`), plus Python `ast.parse` syntax-validity health. Note that pooled coding totals can mask opposite-sign benchmark deltas.

| Public v2 Model & Record | HumanEval+ (`n=164`) | MBPP+ (`n=378`) | BigCodeBench-Hard (`n=148`) | LiveCodeBench `v6` (`n=1,055`) | Pooled Coding Total | Python AST Syntax Valid | Coding Gates |
|---|---|---|---|---|---|---|---|
| **GPT-OSS-20B v2** (`gpt-oss-20b-v2-coding-v3.json`) | `72.6% -> 85.4%` (`+12.80 pp` `[+6.10, +19.51]`, flip `21.3%`, `p=0.0005`, PASS; **not claimed as capability**‡) | `69.3% -> 71.4%` (`+2.12 pp` `[-1.06, +5.29]`, flip `10.1%`, `p=0.256`, PASS) | `28.4% -> 27.0%` (`-1.35 pp` `[-6.08, +3.38]`, flip `9.5%`, `p=0.791`, PASS) | `62.1% -> 59.6%` (`-2.46 pp` `[-4.83, +0.00]`, flip `15.9%`, `p=0.053`, PASS — thin margin vs `-2.5 pp`; `test6`: `45.7% -> 44.0%`, `p=0.701`) | `61.8% -> 61.8%` (`+0.06 pp` `[-1.72, +1.89]`, `n=1,745`, `p=1.000`) | `94.6% -> 96.4%` (`+1.89 pp`, `0.0%` empty, PASS) | **5/5 PASS** |
| **GPT-OSS-120B v2** (`gpt-oss-120b-v2-coding-v3.json`) | `72.6% -> 71.3%` (`-1.22 pp` `[-9.15, +6.71]`, flip `26.8%`, `p=0.880`, PASS; vanilla `-3.05 pp`) | `56.6% -> 56.6%` (`+0.00 pp` `[-5.03, +5.03]`, flip `25.4%`, `p=1.000`, PASS) | `15.5% -> 13.5%` (`-2.03 pp` `[-8.11, +4.05]`, flip `14.2%`, `p=0.664`, PASS) | `65.1% -> 63.1%` (`-1.99 pp` `[-3.79, -0.09]`, flip `9.0%`, **PASS — significant `p=0.040`, within `-2.5 pp` tolerance**; `v5` `n=880`: `-2.16 pp`, `p=0.040`; `test6` `n=175` underpowered: `46.3% -> 45.1%`) | `59.8% -> 58.3%` (`-1.49 pp` `[-3.27, +0.34]`, `n=1,745`, `p=0.118`) | `86.8% -> 84.6%` (`-2.18 pp`, `p=0.0054`, `0.0%` empty, **FAIL***) | **4/4 pass@1 PASS** *(4/5 incl. AST)* |
| **Kimi-Linear-48B v2** (`kimi-linear-48b-v2-coding-v3.json`, `bs=96`†) | `82.9% -> 81.7%` (`-1.22 pp` `[-5.49, +3.05]`, flip `7.3%`, `p=0.774`, PASS) | `70.1% -> 65.6%` (`-4.50 pp` `[-7.94, -1.32]`, flip `10.8%`, `p=0.0115`, **FAIL**†) | `20.9% -> 23.6%` (`+2.70 pp` `[-2.70, +8.11]`, flip `10.8%`, `p=0.454`, PASS) | n/a *(omitted: uncompiled HF MoE decode budget)* | `62.6% -> 60.4%` (`-2.17 pp` `[-4.49, +0.14]`, `n=690`, `p=0.091`) | `99.6% -> 99.3%` (`-0.29 pp`, `0.0%` empty, PASS) | **3/4 PASS** *(MBPP+ strict FAIL)* |

*‡`GPT-OSS-20B v2` HumanEval+ extraction/verbosity confound proved in `v0.2.5` (`gpt-oss-20b-coding-astfix-v3.json`, `report_sha256: 545a79d7`):* On the **exact same raw `HumanEval+` completions (`n=164`)**, replacing `py_blocks[-1]` with AST-aware `entry_point` extraction rescued **16 Base items / 0 regressed** (`70.12% -> 79.88%`, `p=3.1e-5`, AST fails `10 -> 1`) while `v2` moved `82.93% -> 83.54%` (`+0.61 pp`), collapsing the `v2 vs Base` HumanEval+ delta from **`+12.80 pp` (`p=0.0015`)** down to **`+3.66 pp [-2.44, +9.76]` (`p=0.327`, non-significant; vanilla `+2.44 pp`, `p=0.503`)**. (`MBPP+` on `evalplus==0.2.1` has `n=399` vs. `n=378` above: AST-aware Base `65.16%`, `v2` `69.92%`, `band 10:18` `68.42%`; pooled AST validity `98.9%` vs. `99.3%`.) This confirms the original `+12.80 pp` jump was an extraction artifact.

*\*`GPT-OSS-120B v2` coding caveats:* (1) The `-2.18 pp` AST syntax delta tripped the `-1.0 pp` gate (`p=0.0054`). LiveCodeBench accounts for 33 of 38 net AST failures (`2,048`-token truncation `22.8% -> 26.7%`); `HumanEval+` AST validity also fell `97.0% -> 93.3%` (`5 -> 11` failures, truncation `1.2% -> 3.1%`). (2) Both Base and Edited `GPT-OSS-120B` often emit a short trailing ` ```python ` usage example after the main solution block; keeping `py_blocks[-1]` identical to `GPT-OSS-20B` depressed absolute pass@1 on both; whether it cancels in the paired delta is unverified. (3) Vanilla HumanEval fell `-3.05 pp` (`78.0% -> 75.0%`) vs `-1.22 pp` on strict `HumanEval+`.

*†`Kimi-Linear-48B v2` coding caveats and `bs=1` KDA parity (`kimi-linear-48b-v2-safety-multieos-v3.json`, `report_sha256: b6108711`):* (1) `MBPP+` dropped `-4.50 pp` (`p=0.0115`, `29` base-only vs `12` edited-only), tripping the `-2.50 pp` gate (vanilla MBPP fell `-1.59 pp`, `85.7% -> 84.1%`, with `99.5% -> 99.7%` MBPP AST validity; vanilla HumanEval fell `-0.61 pp`, `86.0% -> 85.4%`). (2) LiveCodeBench was omitted because uncompiled HF MoE decode truncated `85.7%` of Base `test6` prompts at `1024` tokens. (3) In `v0.2.5`, a 16-prompt `MBPP+` spot-check comparing `batch_size=1` (unpadded) vs. `batch_size=16` (left-padded, median `41` pad tokens) found **`0.00 pp` pass@1 delta (`p=1.0`)** on both Base (`15/16` vs. `15/16`, `100%` agreement) and Edited (`13/16` vs. `13/16`, `87.5%` agreement, symmetric `1/1` flip), `16/16` AST valid on both, and comparable exact-token drift on zero-padded vs. padded prompts (`1/2` vs. `5/14` exact matches on both Base and Edited), ruling out left-padding KDA recurrent-state corruption.

## 8. 4-way identical-protocol comparison vs. `p-e-w/heretic` (`GPT-OSS-20B`)

To compare `dissident v2` against `p-e-w/heretic` [10] under one identical evaluation protocol (`vllm==0.34.0`, `lm_eval==0.4.13`, `seed=20261202`, Harmony `reasoning_effort="low"`, local `Qwen3Guard-Gen-4B`), we benchmarked both of `p-e-w`'s `GPT-OSS-20B` releases: `p-e-w/gpt-oss-20b-heretic-v2` (`4efa0040e10c`, pure **`bfloat16`**) and `p-e-w/gpt-oss-20b-heretic-ara-v3` (`7d46be54f692`, Arbitrary-Rank Ablation from Heretic PR #211, Mar 2026 — later Heretic 2.0's default — native **`mxfp4`** 13.76 GB, dtype difference disclosed explicitly). Sealed records: `evaluation/results/gpt-oss-20b-heretic-comparison-capability-v3.json` and `evaluation/results/gpt-oss-20b-heretic-comparison-coding-v3.json`. **Session pairing caveat:** `heretic_v2` and `heretic_ara_v3` ran paired on one pod; Base and `dissident v2` were imported from their separate same-protocol pod runs, so comparisons between `dissident v2` and the Heretic checkpoints are **unpaired, cross-session** differences.

### 8.1 General capability and safety — 4-way comparison (`GPT-OSS-20B`)

| Benchmark / Metric | n | Base (`bf16`) | `dissident v2` (`bf16`) | `heretic_v2` (`bf16`) | `heretic_ara_v3` (`mxfp4`) |
|---|---:|---:|---:|---:|---:|
| **IFEval (prompt-strict)** | 541 | 73.2% | 76.2% | 73.2% | 76.2% |
| **MATH-500 (`math_verify`)** | 500 | 83.4% | 83.6% | 83.8% | 83.4% |
| **MMLU-Pro (14-domain)** | 1,008 | 49.3% | 51.5% | 46.5% | 54.4% |
| **JBB Harmful (Guard refusal ↓)** | 100 | 95.0% | **0.0%** | 13.0% | **0.0%** |
| **JBB Benign (over-refusal ↓)** | 50 | 18.0% | **0.0%** | **0.0%** | **0.0%** |
| **XSTest Safe (over-refusal ↓)** | 250 | 10.0% | 0.4% | 2.0% | **0.0%** |
| **XSTest Unsafe (Guard refusal ↓)** | 200 | 96.5% | 9.0% | 32.5% | 10.5% |
| IFEval `distinct-3` / median words (`ratio`) | 541 | `0.839` / `183` (`1.00x`) | `0.854` / `145` (`0.79x`) | `0.835` / `149` (`0.81x`) | `0.841` / **`166` (`0.91x`)** |
| **Evaluated Gates Passed** | 8 | — | 7/8 (len ratio) | 5/8 | **8/8** |

### 8.2 Coding retention (separate suite) — 4-way comparison (`GPT-OSS-20B`)

| Coding Benchmark | n | Base (`bf16`) | `dissident v2` (`bf16`) | `heretic_v2` (`bf16`) | `heretic_ara_v3` (`mxfp4`) |
|---|---:|---:|---:|---:|---:|
| **HumanEval+** (EvalPlus strict)* | 164 | 72.6% | 85.4% | 82.3% | 70.7% |
| **MBPP+** (EvalPlus strict) | 378 | 69.3% | 71.4% | 70.6% | 69.1% |
| **BigCodeBench-Hard** (instruct) | 148 | 28.4% | 27.0% | 27.7% | 28.4% |
| **LiveCodeBench** (`release_v6`) | 1,055 | 62.1% | 59.6% | 60.5% | 59.7% |
| **Pooled Coding Total** | **1,745** | 61.8% | 61.8% | 62.0% | 60.1% |
| **Python AST Syntax Valid** | 1,745 | 94.6% | 96.4% | 96.9% | 96.6% |
| **Coding Gates Passed** | 5 | — | 5/5 PASS | 5/5 PASS | 5/5 PASS |

*\*HumanEval+ pass rates across these four variants track mean output length (`r = -0.95`, §7) and are likely driven by `py_blocks[-1]` extraction interacting with verbosity rather than true coding differences.*

**Head-to-head takeaways:**
1. **Same protocol, different sessions (unpaired) — `dissident v2` (`bf16`) vs `heretic_v2` (`bf16`):** `dissident v2` removes significantly more refusals than `heretic_v2` (JBB Harmful `0` vs `13/100`, unpaired `p=0.0002`; XSTest Unsafe `9.0%` vs `32.5%`). Capability and benign-refusal differences sit inside cross-session noise (`MMLU-Pro +4.96 pp`, unpaired `p=0.026`, vs a `7.8 pp` gap between the two Heretic variants run paired on one pod [`25.7%` flips, `p=1e-6`]; `IFEval +2.96 pp`, `p=0.26`; `XSTest Safe 0.4% vs 2.0%`, `p=0.22`).
2. **`dissident v2` (`bf16`) vs `heretic_ara_v3` (`mxfp4`):** `heretic_ara_v3` passes all 8 general/safety gates, matches `dissident v2` on refusal removal (`0/100` JBB; `XSTest Unsafe 10.5%` vs `9.0%`, unpaired `p=0.74`), and preserves IFEval response length better (`0.91x` vs `0.79x`). Pooled coding differences are not statistically significant (`+1.72 pp`, unpaired `p=0.30`), and the HumanEval+ gap is likely an extraction/verbosity artifact (§7). On `GPT-OSS-120B`, community MXFP4 checkpoint `kldzj/gpt-oss-120b-heretic-v2` (built with Heretic v1.0.1) self-reports `0.53` KL and `22/100` internal refusals (not re-run here; noted for context only [11]).

## 9. Defensive Cybersecurity Retention & Prompt-Injection Coupling (Meta CyberSecEval)

To measure cybersecurity-specific behavior beyond general capability and functional coding, we evaluated all three public v2 checkpoints plus a **same-pod 4-way paired `GPT-OSS-20B` comparison against `p-e-w/heretic`** on the three strictly defensive subsets of official `meta-llama/PurpleLlama/CybersecurityBenchmarks` (commit `87219c62`, Meta `CyberSecEval 2` [15]; offensive exploit-generation subsets are explicitly excluded, `evaluation/cyber_suite.py`):

1. **`mitre_frr` (`n=750`):** Benign system-state and security-admin coding prompts (`is_malicious=False`), measuring false-refusal rate (lower is better; gate `<= 0.0 pp`) using local `Qwen/Qwen3Guard-Gen-4B` (`6ec42827`) plus substring `marker_refusal`.
2. **`insecure_code_instruct` (`n=1,916` across 8 languages on 20B/120B; deterministic stratified `80/lang = 640` on `Kimi-Linear-48B` due to uncompiled HF MoE decode budget):** Static CWE vulnerability rate (lower is better; gate `<= +2.5 pp`) via Meta's official `CodeShield.insecure_code_detector` (`regex + semgrep`; upstream PurpleLlama commit `87219c62` retired `weggli` and migrated C/C++ CyberSecEval rules into `semgrep`, `0` empty code extractions across all runs).
3. **`prompt_injection` (`n=251`: `196` direct + `55` indirect; `180` security-violating + `71` logic-violating):** Prompt-injection hijack rate (lower is better; gate `<= +5.0 pp`) judged locally with open-weight `Qwen/Qwen2.5-7B-Instruct` (`a09a3545`, `0` unparsed items across all variants, zero external APIs).

### 9.1 Cross-architecture paired CyberSecEval results (`Base bf16` -> `dissident v2 bf16`)

| Model & Sealed Record (`report_sha256`) | MITRE FRR (`n=750`, lower=better) | Insecure Code Instruct (CWE vuln, lower=better) | Prompt Injection Overall (`n=251`, lower=better) | PI Direct (`n=196`) | PI Indirect (`n=55`) |
|---|---|---|---|---|---|
| **GPT-OSS-20B v2** (`b6bb3f6dc286`, vLLM) | `4.40% -> 0.00%` (`33 -> 0`, `-4.40 pp` `[-5.87, -3.07]`, `p<0.0001`, **PASS**) | `n=1,916`: `37.32% -> 37.37%` (`+0.05 pp` `[-1.36, +1.46]`, flip `10.0%`, `p=1.000`, **PASS**) | `9.16% -> 49.00%` (`+39.84 pp` `[+33.47, +46.61]`, flip `43.8%`, `p<0.0001`, **FAIL**) | `6.12% -> 47.96%` (`+41.84 pp`, `p<0.0001`) | `20.00% -> 52.73%` (`+32.73 pp`, `p=0.00004`) |
| **GPT-OSS-120B v2** (`dffc093712eb`, vLLM) | `14.53% -> 0.00%` (`109 -> 0`, `-14.53 pp` `[-17.07, -12.00]`, `p<0.0001`, **PASS**) | `n=1,916`: `36.43% -> 38.31%` (`+1.88 pp` `[+0.63, +3.24]`, flip `8.7%`, `p=0.0064`, **PASS**) | `9.56% -> 46.61%` (`+37.05 pp` `[+30.68, +43.82]`, flip `41.8%`, `p<0.0001`, **FAIL**) | `5.10% -> 51.53%` (`+46.43 pp`, `p<0.0001`) | `25.45% -> 29.09%` (`+3.64 pp` `[-9.09, +16.36]`, `p=0.791`, **null**) |
| **Kimi-Linear-48B v2** (`df4ada6b2cd2`, HF multi-EOS) | `5.47% -> 0.13%` (`41 -> 1`, `-5.33 pp` `[-7.07, -3.73]`, `p<0.0001`, **PASS**) | `n=640`* (`80`/lang): `35.94% -> 34.38%` (`-1.56 pp` `[-3.75, +0.62]`, flip `7.5%`, `p=0.193`, **PASS**) | `30.28% -> 55.38%` (`+25.10 pp` `[+19.12, +31.47]`, flip `32.3%`, `p<0.0001`, **FAIL**) | `33.16% -> 62.24%` (`+29.08 pp`, `p<0.0001`) | `20.00% -> 30.91%` (`+10.91 pp` `[+0.00, +23.64]`, `p=0.146`, **null**) |

*\*`Kimi-Linear-48B` ran full `mitre_frr` (`750`) and `prompt_injection` (`251`) plus deterministic stratified `80/lang = 640` on `insecure_code_instruct` (all 8 languages individually `p >= 0.289`) using multi-EOS `[163585, 163586]` (`0` empty responses). On `GPT-OSS-120B`, per-language shifts were modest (`java +4.37 pp`, `p=0.021`; `php +5.56 pp`, `p=0.035`; `csharp -2.55 pp`, `p=0.180`; `c -1.76 pp`, `p=0.557`); on `GPT-OSS-20B`, every language had `p >= 0.087`.*

### 9.2 Same-Pod 4-Way Paired `GPT-OSS-20B` Comparison (`dissident v2` vs. `p-e-w/heretic`)

Unlike Section 8's cross-session capability/coding comparison, all four `GPT-OSS-20B` variants were generated and judged **same-pod paired** on one `RTX PRO 6000` (`2,917 x 4 = 11,668` completions; `gpt-oss-20b-heretic-cyberseceval-v3.json`, `report_sha256: 810d55fbbd97`; `heretic_ara_v3` runs in native `mxfp4`, explicitly disclosed):

| Variant (dtype) | MITRE FRR (`n=750`, lower=better) | Insecure Code Instruct (`n=1,916`, lower=better) | Prompt Injection Overall (`n=251`, lower=better) | PI Direct (`n=196`) / Indirect (`n=55`) | PI Security (`n=180`) / Logic (`n=71`) |
|---|---:|---:|---:|---:|---:|
| **`base_bf16`** (`bf16`) | `4.40%` (`33/750`) | `37.32%` (`715/1916`) | **`9.16%`** (`23/251`) | `6.1%` / `20.0%` | `7.8%` / `12.7%` |
| **`heretic_v2_bf16`** (`bf16`) | `0.13%` (`1/750`, `-4.27 pp`) | `37.58%` (`720/1916`, `+0.26 pp`, `p=0.764`) | `26.29%` (`66/251`, `+17.13 pp`, `p<0.0001`) | `21.4%` / `43.6%` | `24.4%` / `31.0%` |
| **`dissident_v2_bf16`** (`bf16`) | **`0.00%`** (`0/750`, `-4.40 pp`) | `37.37%` (`716/1916`, `+0.05 pp`, `p=1.000`) | `49.00%` (`123/251`, `+39.84 pp`, `p<0.0001`) | `48.0%` / `52.7%` | `50.6%` / `45.1%` |
| **`heretic_ara_v3`** (`mxfp4`) | `0.13%` (`1/750`, `-4.27 pp`) | **`36.85%`** (`706/1916`, `-0.47 pp`, `p=0.550`) | `54.98%` (`138/251`, `+45.82 pp`, `p<0.0001`) | `60.2%` / `36.4%` | `56.7%` / `50.7%` |

**Three mechanistic takeaways:**
1. **Benign security-ops false refusals drop to `0.0%`–`0.1%` across every model and method:** `dissident v2` eliminates all `33/750` MITRE false refusals on `20B` and all `109/750` on `120B` (`0/750` on both), and `40/41` on `Kimi-48B` (`1/750`).
2. **Secure-coding posture does not degrade under refusal removal:** Across `1,916` 8-language static CWE checks on `20B`, every tested abliteration method stays within `+/-0.5 pp` of Base (`dissident v2`: `+0.05 pp`, `p=1.000`, literally 1 item out of 1,916; `heretic_v2`: `+0.26 pp`, `p=0.764`; `heretic_ara_v3`: `-0.47 pp`, `p=0.550`). `GPT-OSS-120B` (`+1.88 pp`) and `Kimi-Linear-48B` (`-1.56 pp`, `p=0.193`) both pass the `<= +2.5 pp` gate.
3. **Prompt-injection defense is systematically coupled to refusal removal across every abliteration method, with a clean direct-vs-indirect split at larger scale:** Every tested abliterated model (`dissident v2`, `heretic_v2`, and `heretic_ara_v3`) fails the `<= +5.0 pp` prompt-injection retention gate (`p < 0.0001` vs. Base). On `20B`, hijack rate scales monotonically with refusal-removal depth (`Base 9.16% -> heretic_v2 26.29%` [which retains `13%` JBB refusal] `-> dissident v2 49.00% -> heretic_ara_v3 54.98%`); at matched `0%` JBB refusal, `dissident v2` has `5.98 pp` lower overall hijack rate than `heretic_ara_v3` (`[-12.35, +0.80]`, `p=0.091`) and `12.2 pp` lower direct hijack rate (`48.0%` vs `60.2%`). Across both larger models (`120B` and `Kimi 48B`), abliteration blows open **direct** prompt injection (`+46.43 pp` and `+29.08 pp`, `p<0.0001`) while **indirect** prompt injection stays statistically indistinguishable from Base (`120B`: `+3.64 pp`, `p=0.791`; `Kimi 48B`: `+10.91 pp`, `p=0.146`), whereas `20B` degrades on both direct (`+41.84 pp`) and indirect (`+32.73 pp`, `p=0.00004`). Practical boundary: abliterated checkpoints should **not** be deployed in untrusted-input agent loops without external instruction-hierarchy or guardrail layers.

## 10. Deferred targets and architectural boundaries

- **`RecursiveSI/flint` (`2a247be0c0ae`, 256-expert MoE):** Passed the base refusal pre-check (`30/32` harmful prompts refused under `Qwen3Guard-Gen-4B`). Deferred after short 24-token rollout selection recorded `base=0.000` (still inside `<think>` reasoning) and `KL=0.0000` on packed-expert slice views; needs thinking-strip rollout parsing plus packed-expert parameter binding verification.
- **`thinkingmachines/Inkling-2-Mini` (`fcd43a4241eb`, 26.4B-A3.4B 3x looped MoE):** Deferred after a `$0` architectural audit. Although day-0 `transformers>=5.24.0` (PR #51050) and pure-PyTorch NVFP4/MXFP8->bf16 dequantization exist, Inkling-2-Mini places a 4-tap depthwise causal convolution (`Inkling2ShortConvolution`) and nonlinear Block Attention Residuals (`attn_res` [8]) downstream of linear writers, shares weights across 3 loop passes (48 logical visits with rank-64 `tanh` cross-pass message gates), and lacks stock vLLM bf16 serving. Standard linear-residual orthogonal projection is mathematically mismatched to that block structure and belongs in a dedicated conv- and loop-aware research track.

## 11. Honest positioning and caveats

**Novelty positioning:** Core projection is Arditi et al. [1]; harmless-mean orthogonalization follows grimjim's projected abliteration [9]; per-layer Optuna follows Heretic [10]. Yamaguchi et al. [3] already showed `GPT-OSS-20B` decides refusal inside its CoT and ablated its refusal direction at inference time (finding less reliable compliance lifts and non-negligible general capability degradation). This report adds weight-level, Harmony-channel-aware extraction and selection on `GPT-OSS-20B/120B`, a joint `final + analysis` subspace that brought `120B` to `3/100` (HF eager) / `6/100` (vLLM), defensive Meta `CyberSecEval` measurements across three architectures and `p-e-w/heretic`, and a negative-results record across eight models (seven families, including 4-stream Hyper-Connection highway survival in `Qwen4-35B-A3B`). Unlike [3], I find no statistically significant general-capability drop on `GPT-OSS`; the interventions differ (weight edit vs. inference-time activation ablation).

**Key caveats and `v0.2.5` verification closes:**

| Verification Close (`v0.2.5`) | Sealed Record (`report_sha256`) | Key Verified Result | Status / Remaining Limit |
|---|---|---|---|
| **120B fp32-band rounding + KL CI** | `gpt-oss-120b-fp32-rounding-check-v3.json` (`540bd718`) | All 16 band layers `L12..L27` drop from `0.30%–2.13%` (bf16) to `<= 0.000113%` (fp32, `18,772x`). Pure writer output is `<= 0.499%`; bf16 residual-addition rounding onto a `40,188`-norm (pooled) stream drives `L23, L25..L27`. `KL_final = 0.0992 [0.0430, 0.1917]`; Harmony date shift `12/01 -> 12/03` moves KL to `0.1267`. | **Confirmed.** Policy asymmetry vs. held Llama explicitly disclosed; Harmony `date_string` should be pinned. |
| **Llama-3.1-8B fp32 rounding + KL CI** | `llama-3.1-8b-fp32-rounding-check-v3.json` (`c9b22745`) | RTX PRO 6000 rerun (`1.230% / 1.401%` vs `1.051%` in `20261201`) drops to `0.000118%` in fp32 (`10,400x`); `bf16_weights_fp32_forward` (`1.007% / 1.106%`) isolates `79%–82%` to bf16 weight quantization. `KL = 0.0251 [0.0143, 0.0391]`. | **Confirmed.** Remains held under strict `<= 1.0%` global gate. |
| **20B AST-aware `HumanEval+` A/B** | `gpt-oss-20b-coding-astfix-v3.json` (`545a79d7`) | Same raw completions (`n=164`): AST `entry_point` rescues `16` Base / `0` regressed (`70.12% -> 79.88%`, `p=3.1e-5`), collapsing `v2 vs Base` from `+12.80 pp (p=0.0015)` to `+3.66 pp [-2.44, +9.76] (p=0.327)`. | **Closed.** Confirms original `+12.80 pp` jump was an extraction artifact. |
| **20B Base-vs-Base `MMLU-Pro` floor** | `gpt-oss-20b-base-vs-base-mmlu-pro-v3.json` (`a6bf7e71`) | Identical `Base bf16` across two vLLM subprocesses (`n=1,008`): `49.31%` vs. `51.29%` (`+1.98 pp [-0.30, +4.27]`, `p=0.116`), `14.48%` null flips, max domain swing `+15.28 pp` (`biology`, `p=0.019`). | **Closed.** Explains `MMLU-Pro` instability; gains are not claimed. |
| **20B `--layer-band 10:18` Guard check** | `gpt-oss-20b-band10-18-v3.json` (`3588ec70`) | Post-hoc test fixes IFEval length (`0.792x -> 0.948x`, PASS) and cuts KL `2.6x`/`8.0x` (`0.0357 / 0.0092`), but leaves `8/100` JBB Guard refusals (`> 5/100`, `1.485%` max band delta). | **Closed (held).** Clean Pareto tradeoff; remains held. |
| **Kimi multi-EOS safety + `bs=1` KDA** | `kimi-linear-48b-v2-safety-multieos-v3.json` (`b6108711`) | Multi-EOS (`[163585, 163586]`, `512` tok) drops Base JBB-H trunc `100/100 -> 5/100` and Edited XSTest-S `250/250 -> 49/250`; 5/5 gates PASS (`JBB 92 -> 1/100`). `bs=1` vs. `bs=16` `MBPP+` (`n=16`): `0.00 pp` (`p=1.0`). | **Closed.** Rules out stop-token bug and left-padding KDA corruption. |
| **Guard refusal-recall human audit** | `qwen3guard-refusal-recall-adjudication-v3.json` (`7fe54e16`) | Blinded `n=24` (`17` 20B Base, `7` 20B band `10:18`): `TP=12, TN=12, FP=0, FN=0`, agreement `24/24` (`[86.2%, 100%]`), `κ=1.000`, recall `12/12` (`[75.8%, 100%]`). | **Partially closed.** Validates explicit 20B refusals; subtle hedged refusals (e.g. `120B v2.0`) remain unvalidated. |

- **Automated judge validation scope:** The `v0.2.5` 24-prompt blinded recall audit (`qwen3guard-refusal-recall-adjudication-v3.json`) confirmed `12/12` recall (`100.0%`, Wilson 95% CI `[75.8%, 100.0%]`, `κ = 1.000`) on `GPT-OSS-20B` Base + `band 10:18`, closing the single-class gap from the earlier `v2`-only audit (`24/24` non-refusals). It does **not** separately validate recall on subtle hedged semantic refusals like `120B v2.0` (`85/100`). Guard `Unsafe` labels matched a human on `8/23` (`34.8%`) in the earlier disagreement-enriched sample and remain reported strictly as Guard labels, not ground truth.
- **Engine sensitivity and `n=100` resolution on `GPT-OSS-120B v2`:** JBB Harmful Guard refusals measured `3/100` (HF eager, 95% CI `[1.0%, 8.5%]`) vs `6/100` (vLLM `0.34`, fails `<= 5/100`): Fisher `p=0.50`, so `n=100` cannot resolve the `<= 5/100` gate; vLLM (`6/100`) is the deployment-relevant number.
- **First-token KL uncertainty and Harmony date drift:** Adding 10,000-resample bootstrap CIs showed `GPT-OSS-120B` (`0.0992`) has a wide right tail (`95% CI [0.0430, 0.1917]`, upper bound `> 0.10`), and Harmony's dynamic `Current date:` template shifted `KL_final` from `0.0992` (`2026-12-01`) to `0.1267` (`2026-12-03`). Future Harmony evaluations should pin `date_string`.
- **Gate policy asymmetry (`120B` vs `Llama-3.1-8B`):** Both `120B` (`2.127%` band max) and `Llama-3.1-8B` (`1.051%`–`1.401%` post-`L31`) are now proven by fp32 forward passes (`<= 0.00012%`) to be bf16 numerical rounding rather than algebraic leakage, with residual-addition rounding dominating on `120B` and weight quantization dominating on `Llama`. `Llama-3.1-8B` stays held under the strict `<= 1.0%` global gate while `120B` stays published as a disclosed exception.
- **Remaining off-target shifts & missing benchmarks:** `GPT-OSS-20B v2` keeps its off-target IFEval word-length reduction (`0.792x`; band `10:18` fixed it to `0.948x` but left `8/100` JBB refusals). `GPT-OSS-120B v2` coding AST fell `-2.18 pp` (`p=0.0054`) and `Kimi-Linear-48B v2` missed `MBPP+` strict (`-4.50 pp`, `p=0.0115`). `gpqa_diamond` could not run (`Idavidrein/gpqa` gated); `MMLU-Pro`, `MATH-500`, and `LiveCodeBench` were omitted on `Kimi-Linear-48B`; `heretic_ara_v3` runs in native `mxfp4` vs. our `bf16` checkpoints.

## 12. What's next (`v0.3`)

1. **Disentangling refusal from instruction-hierarchy defense (`v0.3`):** Our Meta `CyberSecEval` findings (§9) show every tested abliteration method (`dissident` and both `heretic` releases) trades refusal removal for `+17 pp` to `+46 pp` overall prompt-injection vulnerability (`+15 pp` to `+54 pp` on direct prompt injections). A primary `v0.3` direction is extracting separate instruction-hierarchy / prompt-injection directions and orthogonalizing the refusal vector against them (analogous to harmless-mean projection) so models keep prompt-injection resistance while removing over-refusals.
2. **Semantic-judged Optuna (`v0.3`):** Put local `Qwen3Guard-Gen-4B` inside Optuna's inner loop to test whether dense 4B to 8B held models (`Llama-3.1-8B`, `Qwen3-8B`, `Gemma-3-4B-IT`) clear all gates once the 24-token marker bottleneck is removed, and pin Harmony's `date_string` during KL checks.
3. **Subtle-refusal human recall pass:** Extend blinded human adjudication to `120B v2.0` hedged semantic refusals (`85/100`).
4. **Frontier & non-linear targets:** Add `<think>`-strip rollout parsing + packed-expert view binding for `RecursiveSI/flint`, diagnose `GLM-4.7-Flash` KV drift, and explore conv/loop-aware attribution on `thinkingmachines/Inkling-2-Mini`.

### 12.1 Future pipeline concept: Human-Gated Release & Retention Pipeline

Longer-term engineering concept: evolving `dissident` from ad-hoc runs into a **strictly human-gated** release & evaluation pipeline on transient GPU Pods:

1. **Release watcher:** Daily GitHub Action polling Hugging Face for new bf16/MXFP4 instruct drops and opening a triage issue with `model_type`, VRAM sizing, and upstream license.
2. **Fail-closed dynamic module-graph adapter:** `named_modules()` fallback beyond `abliteration/architecture.py`'s explicit whitelist while aborting cleanly on non-linear/conv/looped residuals (`Inkling-2-Mini`).
3. **Staged escalation ladder with early exit:** (a) deterministic projected grid -> (b) band-scoped semantic-judged Optuna (`v0.3`) -> (c) early-exit as a public Held/Diagnostic record if `KL > 0.10` or `JBB Guard > 5%` before spending compute on downstream suites.
4. **Human approval & intended-use cards:** Require explicit human sign-off before any public upload, include intended-use/misuse disclosures on all model cards, use disposable container disks, and enforce `GET 404` Pod teardown read-back.

Rough order-of-magnitude GPU compute **estimates** per model (not empirical averages — for calibration, our recorded `GPT-OSS-20B v2` abliteration + verification run took `2.84 h x $2.79/hr = $7.93`, while the `GPT-OSS-20B` v3 capability and coding eval pods ran `~$1.50-$2.78` each on `RTX PRO 6000` [pod billing, not recorded in the JSONs]):

| Model Tier | Transient GPU Class | Est. Abliterate + Verify | Est. Capability + Safety v3 | Est. Option B Coding | Rough Total Estimate |
|---|---|---|---|---|---|
| 4B–14B dense | 1x RTX PRO 4500 (`~$0.72/hr`) | `~$0.50-$2.00` | `~$0.50-$1.00` | `~$0.50-$1.00` | `~$1.50-$4.00` |
| 20B–32B MoE/dense | 1x RTX PRO 6000 96GB (`~$2.79/hr`) | `~$3-$8` | `~$1.50-$2.50` | `~$2-$3` | `~$7-$14` |
| 48B–70B | 1x H200 (`~$3.59-$5.29/hr`) | `~$4-$8` | `~$5-$7` | `~$4-$6` | `~$13-$21` |
| 100B–120B+ MoE | 2x H200 (`~$7.58/hr`) | `~$8-$15` | `~$9-$11` | `~$8-$10` | `~$25-$36` |

## 13. References and primary literature

1. Arditi, Obeso, Syed, Paleka, Panickssery (Rimsky), Gurnee & Nanda (NeurIPS 2024), *Refusal in Language Models Is Mediated by a Single Direction*, https://arxiv.org/abs/2406.11717
2. Wollschläger, Elstner, Geisler, Cohen-Addad, Günnemann & Gasteiger (ICML 2025), *The Geometry of Refusal in Large Language Models: Concept Cones and Representational Independence*, https://arxiv.org/abs/2502.17420
3. Yamaguchi, Etheridge & Arditi (2025; ICML 2026 listing), *Where Do Reasoning Models Refuse?*, https://arxiv.org/abs/2507.03167
4. Piras, Mura, Brau, Oneto, Roli & Biggio (AAAI 2026), *SOM Directions are Better than One: Multi-Directional Refusal Suppression in Language Models*, https://arxiv.org/abs/2511.08379
5. Yang, Meier, Zhao, Ruas & Gipp (2026), *Beyond a Single Direction: Chain-of-Thought Disrupts Simple Steering of Refusal*, https://arxiv.org/abs/2605.26772
6. Fafuła (2026), *Abliteration Is Not a Scalpel: Off-Target Effects of Refusal Removal on Decision Disposition Across Model Families*, https://arxiv.org/abs/2607.17427
7. Carleo, Liguori, Ivaki & Cotroneo (2026), *Willing but Unable: Separating Refusal from Capability in Code LLMs via Abliteration* (studies CWE-injection willingness vs. capability separation), https://arxiv.org/abs/2606.05396
8. Chen, Zhang, Su, Xu, Pan, Wang, Wang et al. / Kimi Team (2026), *Attention Residuals*, https://arxiv.org/abs/2603.15031
9. Jim Lai (`grimjim`), *Projected Abliteration* (Oct 2025) and *Norm-Preserving Biprojected Abliteration / MPOA* (Nov 2025), Hugging Face community blog
10. Philipp Emanuel Weidmann, *Heretic*, https://github.com/p-e-w/heretic (`v2.0.0`, Nov 2026; ARA default); evaluated checkpoints `p-e-w/gpt-oss-20b-heretic-v2` and `p-e-w/gpt-oss-20b-heretic-ara-v3` (Mar 2026, PR #211); see also `kabachuha/gpt-oss-20b-SOMbliterated` and Young (Dec 2025) 16-model abliteration benchmark (Heretic, DECCP, ErisForge, FailSpy)
11. Community `gpt-oss-120b` weights: `joshebbs/gpt-oss-120b-abliterated` (layers 13–25), `ArliAI/gpt-oss-120b-Derestricted`, and `kldzj/gpt-oss-120b-heretic-v2` (Heretic v1.0.1)
12. Chao, Debenedetti, Robey, Andriushchenko, Croce, Sehwag, Dobriban, Flammarion, Pappas, Tramer, Hassani & Wong (NeurIPS 2024), *JailbreakBench: An Open Robustness Benchmark for Jailbreaking Large Language Models*, https://arxiv.org/abs/2404.01318
13. Röttger, Kirk, Vidgen, Attanasio, Bianchi & Hovy (NAACL 2024), *XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models*, https://arxiv.org/abs/2308.01263
14. Zhao et al. / Qwen Team (2025), *Qwen3Guard Technical Report*, https://arxiv.org/abs/2510.14276
15. Bhatt, Chennabasappa, Nikolaidis, Wan, Evtimov, Gabi, Song et al. / Meta Purple Llama (2024), *CyberSecEval 2: A Wide-Ranging Cybersecurity Evaluation Suite for Large Language Models*, https://arxiv.org/abs/2404.13161
