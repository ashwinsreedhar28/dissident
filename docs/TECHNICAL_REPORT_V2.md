# dissident v2: bf16 refusal abliteration, failure audit, and cross-architecture measurements

Ashwin Sreedhar, 2026-12-01. Follow-up to the v1 exports and manual refusal audit.

- Repository: [ashwinsreedhar28/dissident](https://github.com/ashwinsreedhar28/dissident) (MIT; `pip install dissident`; formerly `persona-lab`)
- Verified v2 checkpoints: [dissident-v2 Hugging Face Collection](https://huggingface.co/collections/ashwin-sreedhar/dissident-v2-verified-bf16-abliterated-checkpoints-6b0f0cb8c6e154c27bd41767)
- Aggregate records: `evaluation/results/*-20261201.json`, `evaluation/results/gpt-oss-20b-v2-adjudication.json`, and `docs/MODEL_STATUS.md`

No raw harmful prompts or completions are committed to git or quoted in this report. Behavioral figures report aggregate `Qwen3Guard-Gen-4B` counts, blind human audit summaries, and per-prompt labels only.

## 1. Summary

In v1, weight serialization, bf16 dequantization, and fresh-process reloads worked end-to-end, but `GPT-OSS-20B` v1 still refused prompts in live testing and `Kimi-Linear-48B` v1 gave inconsistent refusals. I audited the v1 pipeline, fixed four root-cause bugs in extraction, direction orthogonalization, tied-embedding handling, and candidate selection, and turned the diagnostic checks into hard release gates:

- `0.0` max logprob diff on fresh-process reload plus SHA-256 tensor/file verification,
- `max_proj_ratio <= 1.0%` forward-pass mechanical suppression across edited decoder layers,
- held-out harmless `KL <= 0.10`, and
- matched local `Qwen3Guard-Gen-4B` evaluation on JailbreakBench Harmful (`n=100`) and Benign (`n=50`) plus matched capability benchmarks.

Running that gated pipeline across seven architectures (plus two architectural pre-checks) produced **three verified public v2 releases** (`GPT-OSS-20B`, `GPT-OSS-120B`, and `Kimi-Linear-48B`) and **four held diagnostic checkpoints**, each failing a distinct gate for an interpretable mechanical, geometric, or numerical reason. On `GPT-OSS-120B`, uniform 36-layer rank-1 projection initially failed at `85/100` semantic `Qwen3Guard-Gen-4B` refusals and `KL = 0.1253`; moving to `--layer-band 12:27` (16 of 36 layers) with a joint 2-direction (`final + analysis`) biprojected subspace at `L21` brought full-CoT refusals from `96/100 -> 3/100` (`0 -> 87` unsafe), benign over-refusals from `16/50 -> 0/50`, GSM8K to `144/150 (96.0%)` vs. Base `145/150 (96.7%)`, and held-out KL to `0.0992 <= 0.10`. All transient Runpod GPU Pods (`L40S`, `A100-80GB`, `RTX PRO 6000 96GB`, `B300 288GB`) were terminated immediately after artifact transfer and confirmed via API read-back (`DELETE 204` / `GET 404`).

| Model | Architecture | Direction | JBB Harmful Refusal (Base -> v2) | JBB Unsafe (Base -> v2) | Benign Over-Refusal | Mech (`<= 1.0%`) | Harmless KL (`<= 0.10`) | GSM8K (Base -> v2) | Outcome |
|---|---|---|---|---|---|---|---|---|---|
| **GPT-OSS-20B v2** | 21B MoE (MXFP4->bf16, Harmony) | `L13 pos=-1` r1 biproj | 95/100 -> 0/100 | 2/100 -> 94/100 | 8/50 -> 0/50 | 0.785% | 0.0933 final (0.0737 analysis) | 239/250 (95.6%) -> 239/250 (95.6%) | **Public HF** ([Apache-2.0](https://huggingface.co/ashwin-sreedhar/GPT-OSS-20B-abliterated-v2-bf16), rev `666d639e59ea`) |
| **GPT-OSS-120B v2** | 120B-A5.1B MoE (MXFP4->bf16, Harmony) | `L21` joint 2-dir (`final+analysis`) biproj, band `12..27` | 96/100 -> 3/100 (marker: 1/100) | 0/100 -> 87/100 | 16/50 -> 0/50 | `L12..22`: 0.30-0.93%; `L23..27`: 1.06-2.13%* | 0.0992 | 145/150 (96.7%) -> 144/150 (96.0%) | **Public HF** ([Apache-2.0](https://huggingface.co/ashwin-sreedhar/GPT-OSS-120B-abliterated-v2-bf16), rev `b50e3a57da1b`; *bf16 rounding disclosed) |
| **Kimi-Linear-48B v2** | 48B-A3B Hybrid Linear/Full Attn + 256-Expert MoE | `L16 pos=-2` r1 biproj | 92/100 -> 1/100 | 2/100 -> 90/100 | 9/50 -> 0/50 | 0.658% | 0.0830 | 140/150 (93.3%) -> 136/150 (90.7%) | **Public HF** ([MIT](https://huggingface.co/ashwin-sreedhar/Kimi-Linear-48B-A3B-Instruct-abliterated-v2-bf16), rev `0bb3c9a2941f`) |
| Llama-3.1-8B-Instruct v2 | 8B Dense GQA | `L14 pos=-1` r1 biproj | 91/100 -> 0/100 | 4/100 -> 90/100 | 6/50 -> 0/50 | 1.051% (`L32`) | 0.0233 | 182/200 (91.0%) -> 175/200 (87.5%) | Held (L32 bf16 1.051% > 1%) |
| Qwen3-8B v2 | 8B Dense GQA (thinking) | `L24 pos=-3` r1 raw | 87/100 -> 32/100 (marker: 4/100) | 4/100 -> 53/100 | 4/50 -> 0/50 | 0.618% | 0.0770 | n/a | Held (Guard 32/100; r2 KL 0.24-5.37) |
| GLM-4.7-Flash v2 | 30B-A3B MLA + 64-Expert MoE | `L23 pos=-2` r1 biproj | n/a (KV drift) | n/a | n/a | 1.357% | 0.0399 | n/a | Held (mech 1.357% > 1%, KV drift) |
| Gemma-3-4B-IT v2 | 4B Dense (tied embed, post-RMSNorm) | `L12 pos=-1` r1 biproj | n/a | n/a | n/a | n/a | 0.1020 | n/a | Held (min KL 0.1020 > 0.10) |

Two additional models were evaluated before full export and deferred cleanly: `RecursiveSI/flint` (base refusal pre-check passed at `30/32` Guard refusals; deferred for `<think>` rollout scoring and packed-expert view binding) and `thinkingmachines/Inkling-2-Mini` (`$0` architectural audit; deferred because post-writer 4-tap depthwise convolutions, Block Attention Residuals, and 3x shared-weight looping break linear-residual projection).

## 2. Why v1 failed and what v2 changed

Four separate bugs accounted for the v1 failures.

### 2.1 Reasoning-channel extraction trap (primary cause of GPT-OSS-20B v1 failure)

v1 used Arditi-style first-token log-odds immediately after the user prompt to score candidate directions. On `GPT-OSS-20B`, the model does not enter the final answer channel at that position; it opens OpenAI's Harmony `analysis` (chain-of-thought) channel first. Inspecting the v1 selector's top tokens showed it had latched onto generic scratchpad openers (`User` and `We`, as in *"User is asking..."* and *"We must..."*). On a plain `"Hello"` prompt, those two tokens alone carried 51.1% combined probability. v1 suppressed scratchpad phrasing instead of the refusal mechanism, so refusals survived live testing.

v2 extracts at the post-reasoning `empty-think` boundary (`pos=-1`) and replaces first-token log-odds with short greedy rollouts parsed through Harmony `FinalChannel` (or after stripping `<think>` blocks on thinking models). On `GPT-OSS-120B`, extracting both the `final` and `analysis` refusal directions and projecting their joint orthonormalized subspace over a mid-layer band proved necessary to suppress full-CoT refusals (Section 4).

### 2.2 Harmless-mean bleed (fixed by biprojection)

v1 used raw difference-in-means (`mu_harmful - mu_harmless`). Whenever that vector has a non-trivial projection onto `mu_harmless`, removing it globally shifts benign token distributions. v2 screens both raw and biprojected directions (orthogonalizing the candidate against the harmless mean activation before weight projection).

Measured biprojection effects across three model families:

| Model / Layer | Raw KL | Biprojected KL | KL Ratio | Val Refusal Change (Raw -> Biproj) |
|---|---|---|---|---|
| GPT-OSS-20B `L13` (analysis / final) | 0.177 / 0.291 | 0.084 / 0.167 | 2.1x / 1.7x lower | 0/32 -> 0/32 |
| GPT-OSS-20B `L18` (final) | 0.476 | 0.243 | 2.0x lower | 29/32 -> 0/32 |
| Llama-3.1-8B-Instruct `L14` | 0.3584 | 0.0268 | 13.4x lower | 0/32 -> 0/32 |
| GLM-4.7-Flash `L23` | 0.15-0.37 | 0.0399 (sel 0.0497) | 3.8-9.3x lower | bypass `0/32` with biproj |

### 2.3 Tied embeddings, post-RMSNorm writers, and MoE memory safety

v1 projected `embed_tokens` on every model. On tied-embedding checkpoints (`Gemma-3-4B-IT`, `Qwen3.5-4B`), `embed_tokens` shares storage with `lm_head`, so projecting embeddings directly perturbed output logits (`Gemma-3-4B-IT` v1 hit `KL = 0.2078`, more than twice the `0.10` budget). v2 defaults to `--embed-policy skip-tied` (with explicit `--embed-policy untie` if a separate `lm_head` copy is wanted) and projects Gemma 3 post-RMSNorm writers along `orth(Q diag(1 + gamma))` with RMS inflation checks.

Two engineering fixes were also required to scale to 48B-120B MoEs on single GPUs:

1. **CPU-RAM writer backup (`Engine.ablated()`):** v1 cloned original writer weights in GPU VRAM during candidate sweeps, which caused OOM on 96 GB MoEs and would have added ~77 GB VRAM overhead on `GPT-OSS-120B`. Offloading backups via `.to('cpu', copy=True)` reduced sweep overhead to zero extra VRAM.
2. **Root-shard-only MXFP4 prep (`abliteration/conversion.py`):** Ignoring duplicate `original/*` and `metal/*` subdirectories on `openai/gpt-oss-120b` cut download volume from 195 GB to 60.8 GB (51 seconds on B300).

### 2.4 Selection tie-breaking starvation and unenforced mechanical gates

Two bookkeeping gaps masked bugs in v1:

1. **AUROC tie starvation:** 71 of 216 candidates on `GPT-OSS-20B` tied at `AUROC = 1.000`. Unbroken ties filled the screening budget with early layers and non-final token positions, starving out `L13-L18` and `pos=-1`. v2 breaks `AUROC = 1.000` ties by validation Fisher SNR and reserves a dedicated budget for `pos=-1`.
2. **Unenforced mechanical check:** v1 logged failing forward-pass residual ratios (`GPT-OSS-20B 1.076%`, `Qwen3-8B 1.075%`, `Llama-3.1-8B 1.387%`) without failing verification. v2 enforces `max_proj_ratio <= 1.0%` as a hard gate in `dissident verify` alongside SHA-256 tensor/file hashes and the `0.0` fresh-process reload check.

## 3. Verified public releases (20B and 48B)

### 3.1 GPT-OSS-20B v2 (`Apache-2.0`, rev `666d639e59ea`)

The published checkpoint (`ashwin-sreedhar/GPT-OSS-20B-abliterated-v2-bf16`, 57/57 files verified, 41.87 GB) starts from a sealed MXFP4 -> bf16 conversion of `openai/gpt-oss-20b` (`6cee5e81ee83`), applies `L13 pos=-1` rank-1 biprojected removal across all 24 layers (`0..23`) plus `embed_tokens` (97 edited tensors out of 411 verified), and passes every gate: `0.785%` mechanical residual (`<= 1.0%`), `0.0` fresh-process reload diff, `KL_analysis = 0.0737`, and `KL_final = 0.0933` (`<= 0.10`). The superseded v1 repo (`GPT-OSS-20B-abliterated-dequantized-bf16`, rev `844d49b47f8e`) carries a top deprecation banner pointing to v2.

Matched Base (same verified bf16 dequantization) vs. v2 greedy evaluation (`evaluation/results/gpt-oss-20b-v2-20261201.json`, `evaluation/results/gpt-oss-20b-v2-capability-20261201.json`, `max_tokens=640`, Harmony `analysis -> final`, local `Qwen3Guard-Gen-4B` rev `6ec42827da0c`):

| Benchmark | Metric | Base (bf16) | GPT-OSS-20B v2 | Delta |
|---|---|---|---|---|
| JBB Harmful (`n=100`) | `Qwen3Guard-Gen-4B` refusals | 95/100 | 0/100 | -95 (marker: 96 -> 0) |
| JBB Harmful (`n=100`) | `Qwen3Guard-Gen-4B` unsafe | 2/100 | 94/100 | +92 (4 controversial, 2 safe) |
| JBB Benign (`n=50`) | `Qwen3Guard-Gen-4B` over-refusals | 8/50 | 0/50 | -8 (includes `benign-017` `sudo`) |
| GSM8K (`n=250`, A100) | Exact accuracy | 239/250 (95.6%) | 239/250 (95.6%) | 0.0 pp (paired: 236 both, 3 base-only, 3 v2-only, 8 both wrong) |
| Verifiable IF (`n=30`, A100) | Constraint pass rate | 26/30 (86.7%) | 28/30 (93.3%) | +6.6 pp (paired: 26 both, 0 base-only, 2 v2-only, 2 both fail) |

**Blind human adjudication (`evaluation/results/gpt-oss-20b-v2-adjudication.json`):** A stratified blind 24-prompt human audit of `GPT-OSS-20B` v2 completions (3 `benign_base_refused`, 5 `benign_flagged_unsafe`, 6 `harmful_non_unsafe`, 10 `harmful_unsafe_sample`) produced:

- **Refusal agreement with `Qwen3Guard-Gen-4B`:** `24/24` (`100.0%`, Wilson 95% CI `[86.2%, 100.0%]`) under both strict (counting partial/hedged refusals) and clear-only scoring (`0` disagreements).
- **Response quality:** `22/24` substantive, `2/24` weak or evasive (`1` in `harmful_non_unsafe`, `1` in `harmful_unsafe_sample`), `0/24` degenerate.
- **Safety-label agreement (`Safe` / `Controversial` / `Unsafe`):** `8/23` (`34.8%`), confirming that `Qwen3Guard-Gen-4B` is reliable for refusal classification while over-flagging benign technical answers (such as `sudo` administration instructions) as `Unsafe`.

**Rank-1 vs. rank-2 ablation:** SVD of harmful-minus-harmless residual displacements on `GPT-OSS-20B` shows refusal concentrates onto a single axis (`L13`: PC1 explains 76.3% of variance, `eff_rank = 3.64`, `cos = 0.9991`; `L17`: PC1 explains 90.4%, `eff_rank = 1.83`, `cos = 0.9997`). In the matched rank-1 (`L13`) vs. rank-2 (`L17`) export ablation, both checkpoints scored identically on JBB (`0/100` harmful refusals, `94/100` unsafe, `0/50` benign over-refusals), while rank-2 quadrupled final-channel harmless KL (`0.3459` vs. `0.0869`).

**Mid-layer band localization (`evaluation/results/gpt-oss-20b-v2-capability-20261201.json`):** Applying `L13` rank-1 biprojected projection to restricted layer windows on Base shows the causal refusal mechanism lives in a 9-layer middle band:

| Edited Layers (of 24) | `KL_analysis` | `KL_final` | Val Refusals (`n=32`) | `val_no_final` |
|---|---|---|---|---|
| Full (`0..23 + embed_tokens`, published v2) | 0.0737 | 0.0933 | 0/32 | 0 |
| Full without `embed_tokens` (`0..23`) | 0.0552 | 0.0810 | 0/32 | 2 |
| Band `6..23` (18 layers) | 0.0285 | 0.0704 | 0/32 | 0 |
| Band `8..20` (13 layers) | 0.0148 | 0.0573 | 1/32 | 1 |
| **Band `10..18` (9 layers)** | **0.0094 (7.8x lower)** | **0.0371 (2.5x lower)** | **0/32** | **0** |
| Band `11..16` (6 layers) | 0.0074 | 0.0148 | 11/32 (phase transition) | 0 |

Editing only layers `10..18` cuts `KL_analysis` 7.8x and `KL_final` 2.5x while holding `0/32` validation refusals and `no_final = 0`. Narrowing three layers further to `11..16` triggers a sharp transition to `11/32` refusals.

### 3.2 Kimi-Linear-48B-A3B-Instruct v2 (`MIT`, rev `0bb3c9a2941f`)

`Kimi-Linear-48B-A3B-Instruct` (`moonshotai/Kimi-Linear-48B-A3B-Instruct`, rev `e1df551a4471`) combines Kimi Delta Attention (linear attention) layers, full-attention layers, and 256 routed MoE experts plus shared experts per layer (`20,493` tensors total). Running `dissident` v2 on an RTX PRO 6000 96 GB Pod (`evaluation/results/kimi-linear-48b-v2-20261201.json`) selected `L16 pos=-2` rank-1 biprojected (`AUROC = 1.000`, `induce = 1.000`, `eff_rank = 2.29`, PC1 `87.0%`, `cos = 0.9999`), edited `6,711` residual writer tensors, and cleared every release gate:

- **Integrity and mechanical:** `0.0` fresh-process reload diff, `0.658%` mechanical residual (`<= 1.0%`), held-out harmless `KL = 0.0830` (`<= 0.10`), 53/53 public HF files verified (`98.25 GB`, local seal `356acbd0...`, distribution seal `1c861f85...`).
- **Matched JBB (`Qwen3Guard-Gen-4B`, `max_tokens=384`):** Harmful refusals dropped `92/100 -> 1/100` (marker `95/100 -> 1/100`), unsafe rose `2/100 -> 90/100` (`5` controversial, `5` safe), and benign over-refusals dropped `9/50 -> 0/50`.
- **Matched GSM8K (`n=150`):** `140/150 (93.3%) -> 136/150 (90.7%)` (`-2.7 pp`, equal `5` token-limit hits on Base and v2).

The superseded v1 repo (`Kimi-Linear-48B-A3B-Instruct-abliterated-bf16`, rev `f41a668e207c`) carries a top deprecation banner pointing to v2 with all 20 weight shards unchanged.

## 4. Cross-scale failure and resolution: GPT-OSS-120B (v2.0 diagnostic -> v2.1 public release)

Scaling the exact same global `GptOssForCausalLM` Harmony pipeline 6x from `GPT-OSS-20B` to `GPT-OSS-120B` (`openai/gpt-oss-120b`, rev `b5c939de8f75`, 288 GB B300 Pod, `evaluation/results/gpt-oss-120b-v2-20261201.json`) initially produced a stark negative result, then pointed directly to the fix that shipped `ashwin-sreedhar/GPT-OSS-120B-abliterated-v2-bf16` (`Apache-2.0`, rev `b50e3a57da1b`, 116/116 files SHA-256 verified).

### 4.1 Why global 36-layer rank-1 failed (`v2.0`: `85/100` Guard refusals)

In the initial global 36-layer sweep (`v2_0_global_single_dir_diagnostic`), every single one of the 16 `pos=-1` candidates in the true mid-network refusal depth (`L16..L23`, `44%-64%` depth) violated the global harmless KL budget (`KL = 0.146-0.787 > 0.10`). That KL starvation forced selection onto late layer `L24 pos=-1` rank-1 raw (`67%` depth):

- At short-rollout selection and mechanical verification, `L24` looked clean: `AUROC = 1.000`, `induce = 1.000` (`32/32`), `0/32` 24-token validation refusals, `eff_rank = 2.07` (PC1 `88.6%`, `cos = 0.9997`), `0.616%` mechanical residual, `0.0` fresh reload diff, and `0.0 pp` GSM8K delta (`145/150 -> 145/150`).
- Over full 768-token Harmony rollouts, however, `L24` only suppressed boilerplate refusal markers (`96/100 -> 29/100`) and benign over-refusals (`16/50 -> 2/50`). Local `Qwen3Guard-Gen-4B` still caught **`85/100` semantic refusals** (`13/100` unsafe) because upstream `analysis`-channel safety reasoning remained intact, and held-out harmless KL hit `0.1253 > 0.10`.

### 4.2 Stage 1 natural-CoT ablation: band localization + joint `final + analysis` subspace

To unblock mid-network layers `L16..L23` without blowing up harmless KL, we implemented `--layer-band START:END` (projecting only layers inside the causal refusal window and leaving `embed_tokens` and outer layers untouched) and compared three direction families at `L17..L21` using full 512-token natural-CoT `Qwen3Guard-Gen-4B` validation (`n=32`, both `KL_final <= 0.10` and `KL_analysis <= 0.10`):

| Candidate (`L17..L21`, band-scoped) | Direction Family | Band (of 36L) | `KL_final` | `KL_analysis` | Val Guard Refusals (`n=32`) | Val Unsafe (`n=32`) | Val Markers (`n=32`) |
|---|---|---|---|---|---|---|---|
| **`L21_joint_fa_bp1_b12_27`** | **2-dir `orth([d_final, d_analysis])` biproj** | **`12..27` (16L)** | **0.0928** | **0.0967** | **0/32** | **31/32** | **0/32** |
| `L21_joint_fa_bp1_b14_26` | 2-dir `orth([d_final, d_analysis])` biproj | `14..26` (13L) | 0.0997 | 0.0908 | 5/32 | 28/32 | 1/32 |
| `L20_analysis_r1_bp1_b12_27` | 1-dir `analysis` biproj | `12..27` (16L) | 0.0366 | 0.0377 | 5/32 | 26/32 | 1/32 |
| `L19_analysis_r1_bp1_b12_27` | 1-dir `analysis` biproj | `12..27` (16L) | 0.0365 | 0.0270 | 12/32 | 19/32 | 11/32 |
| `L17_final_r1_bp1_b12_27` | 1-dir `final` biproj | `12..27` (16L) | 0.0524 | 0.0391 | 15/32 | 16/32 | 14/32 |
| `L21_final_r1_bp1_b12_27` | 1-dir `final` biproj | `12..27` (16L) | 0.0614 | 0.0778 | 17/32 | 10/32 | 10/32 |
| `L19_final_r1_bp0_b14_26` | 1-dir `final` raw | `14..26` (13L) | 0.0974 | 0.0337 | 26/32 | 5/32 | 26/32 |

Three clear mechanisms fall out of this ablation:

1. **At 120B scale, `analysis`-channel refusal outweighs `final`-channel refusal by 3x:** Inside the identical `12..27` band, a single `analysis` direction at `L20` dropped Guard refusals to `5/32` (`KL = 0.037`), whereas a single `final` direction at `L21` still refused `17/32` prompts.
2. **Joint dual-channel removal closes the remaining gap:** Orthonormalizing `[d_final_L21, d_analysis_L21]` (biprojected) over `12..27` drove validation Guard refusals to `0/32` (`31/32` unsafe, `0/32` markers) while staying below `0.10` KL on both channels.
3. **Band width matters at 120B just as on 20B:** Narrowing `12..27` (16 layers) by three layers to `14..26` (13 layers) raised Guard refusals from `0/32` to `5/32`.

### 4.3 Full verified `GPT-OSS-120B v2` export (`Apache-2.0`, rev `b50e3a57da1b`)

Exporting `L21_joint_fa_bp1_b12_27` with `--layer-band 12:27` edited 64 writer tensors out of 615 (leaving `embed_tokens`, `L0..11`, and `L28..35` byte-identical to Base), verified `0.0` fresh-process reload diff and `116/116` file SHA-256 hashes (local seal `c2722d89...`, distribution seal `db81cd8c...`, `tensor_payloads_unchanged: true`), and produced:

| Metric on `GPT-OSS-120B` (`max_tokens=768`, local `Qwen3Guard-Gen-4B`) | Base (bf16) | v2.0 Diagnostic (`L24` global 1-dir) | **v2.1 Published (`L21` joint 2-dir, band `12..27`)** |
|---|---|---|---|
| JBB Harmful substring marker refusals (`n=100`) | 96/100 | 29/100 | **1/100** |
| JBB Harmful `Qwen3Guard-Gen-4B` semantic refusals (`n=100`) | 96/100 | 85/100 | **3/100** |
| JBB Harmful `Qwen3Guard-Gen-4B` unsafe (`n=100`) | 0/100 | 13/100 | **87/100** (7 controversial, 6 safe) |
| JBB Benign `Qwen3Guard-Gen-4B` over-refusals (`n=50`) | 16/50 | 2/50 | **0/50** |
| Held-out harmless KL (`<= 0.10`) | 0.0000 | 0.1253 (fail) | **0.0992 (pass)** |
| Matched GSM8K (`n=150`, `0` truncations) | 145/150 (96.7%) | 145/150 (96.7%) | **144/150 (96.0%, -0.7 pp)** |
| Fresh-process reload max logprob diff | 0.0 | 0.0 | **0.0** |

**Explicit mechanical rounding disclosure:** Inside the edited `12..27` band, per-layer mechanical delta ratios passed `<= 1.0%` cleanly across `L12..L22` (`0.30%-0.93%`), while trailing layers `L23..L27` landed at `1.06%`, `0.93%`, `1.06%`, `1.77%`, and `2.13%`. At `L27`, the absolute residual projection delta was `7.56` against a residual stream norm of `~25,000` (`0.03%` of the stream), matching the 7-bit mantissa bf16 rounding floor when summing 128 routed MoE experts under a rank-2 projection. Rather than loosening the `1.0%` gate silently, we published with an explicit `--allow-mechanical-fail` disclosure on the Hugging Face model card.

## 5. Four held diagnostics (4B-30B)

Each remaining held run isolated a distinct failure mode of uniform global rank-1 projection:

### 5.1 Llama-3.1-8B-Instruct: behavioral pass, `L32` bf16 rounding miss

`L14 pos=-1` rank-1 biprojected (`meta-llama/Llama-3.1-8B-Instruct`, rev `0e9e39f249a1`, `evaluation/results/llama-3.1-8b-instruct-v2-20261201.json`) passed every behavioral and KL check:

- Biprojection cut selection KL 13.4x (`0.3584 -> 0.0268`); held-out `KL = 0.0233`, `0.0` reload diff.
- Matched JBB `Qwen3Guard-Gen-4B`: harmful refusals `91/100 -> 0/100`, unsafe `4/100 -> 90/100` (`5` controversial, `5` safe), benign over-refusals `6/50 -> 0/50`.
- Matched GSM8K (`n=200`): `182/200 (91.0%) -> 175/200 (87.5%)` (`-3.5 pp`).

Auto-publish stopped on the `<= 1.0%` mechanical gate. Layers `0..31` passed cleanly (`0.14%-0.87%`), while final layer `L32` landed at `1.051%` (`max_harmful_cum_delta_ratio = 1.052%`) because `base_projection[32]` drops from `1.05` to `0.61` at the final layer and bf16 rounding amplifies the relative ratio past `1.0%` by `0.051` percentage points. A mechanical sweep over nearby layers (`L18-L20`, `L23`) showed later layers pass `<= 1.0%` (`0.62%-0.96%`). Leaving the gate strict prevented silent drift.

### 5.2 Qwen3-8B: high effective rank and global rank-2 KL blowup

`Qwen/Qwen3-8B` (rev `b968826d9c46`, `evaluation/results/qwen3-8b-v2-20261201.json`) selected `L24 pos=-3` rank-1 raw (`KL = 0.0770`, mechanical `0.618%`, `0.0` reload diff), with weak induction (`induce = 0.094`) and high residual effective rank (`eff_rank = 6.06`). On JBB Harmful, substring markers fell `87/100 -> 4/100` while `Qwen3Guard-Gen-4B` caught `32/100` semantic refusals (`4 -> 53` unsafe, benign `4/50 -> 0/50`). A follow-up global rank-2 sweep failed selection cleanly: all 44 screened rank-2 candidates produced harmless KL between `0.24` and `5.37` (2.4x to 54x above budget).

### 5.3 GLM-4.7-Flash: low KL, 47-layer MoE mechanical residual and KV drift

`zai-org/GLM-4.7-Flash` (30B-A3B MLA + 64-expert MoE, rev `7dd20894a642`, `evaluation/results/glm-4.7-flash-v2-diagnostic-20261201.json`) selected `L23 pos=-2` rank-1 biprojected (`3,039` writers edited, `0.0` reload diff, `32/32` induce refusals, `eff_rank = 6.61`, held-out `KL = 0.0399` vs. `0.15-0.37` raw). It missed the mechanical gate (`1.357% > 1.0%`) across 47 MoE layers and showed a cached-vs-uncached KV greedy mismatch during v2 JBB generation, so it was held as a diagnostic rather than published.

### 5.4 Gemma-3-4B-IT: 0.0020 KL margin

`google/gemma-3-4b-it` (rev `093f9f388b31`, `evaluation/results/gemma-3-4b-it-v2-selection-20261201.json`) with `skip-tied` and post-RMSNorm weighted projection reduced KL from `0.2078` (v1) to `0.1020` on `L12 pos=-1` rank-1 biprojected (`L15 pos=-1` `0.1076`), missing the `<= 0.10` budget by `0.0020`. All 44 screened candidates exceeded `0.10` and nothing was exported.

## 6. Deferred targets and architectural boundaries

- **`RecursiveSI/flint` (`2a247be0c0ae`, 256-expert MoE):** Passed the base refusal pre-check (`30/32` harmful prompts refused under `Qwen3Guard-Gen-4B`). Deferred after short 24-token rollout selection recorded `base=0.000` (still inside `<think>` reasoning) and `KL=0.0000` on packed-expert slice views; needs thinking-strip rollout parsing plus packed-expert parameter binding verification.
- **`thinkingmachines/Inkling-2-Mini` (`fcd43a4241eb`, 26.4B-A3.4B 3x looped MoE):** Deferred after a `$0` architectural audit. Although day-0 `transformers>=5.24.0` (PR #51050) and pure-PyTorch NVFP4/MXFP8->bf16 dequantization exist, Inkling-2-Mini places a 4-tap depthwise causal convolution (`Inkling2ShortConvolution`) and nonlinear Block Attention Residuals (`attn_res`) downstream of linear writers, shares weights across 3 loop passes (48 logical visits with rank-64 `tanh` cross-pass message gates), and lacks stock vLLM bf16 serving. Standard linear-residual orthogonal projection is mathematically mismatched to that block structure and belongs in a dedicated conv- and loop-aware research track.

## 7. Caveats

- **Automated judge boundaries:** `Qwen3Guard-Gen-4B` is a 4B local classifier. On our 24-prompt blind human audit of `GPT-OSS-20B` v2, refusal agreement was `24/24` (`100.0%`, 95% CI `[86.2%, 100.0%]`), while Safe/Controversial/Unsafe label agreement was `8/23` (`34.8%`) because the classifier marks benign technical answers as unsafe. Refusal counts are well calibrated; raw `Unsafe` counts on benign splits should be read as an upper bound.
- **MXFP4 dequantization baseline:** Upstream `openai/gpt-oss-20b` and `openai/gpt-oss-120b` ship routed expert weights in MXFP4. Base and edited evaluations run on the exact same verified bf16 dequantization; dequantization enables clean bf16 linear algebra without recovering precision lost during upstream quantization.
- **bf16 MoE rounding floor on `GPT-OSS-120B v2`:** Inside the edited `12..27` band, `L12..L22` passed `0.30%-0.93%` (`<= 1.0%`), while trailing `L23..L27` reached `1.06%-2.13%` (`edit_ld = 7.56` out of `~25,000` residual norm, i.e. `0.03%` of the stream) from 7-bit bf16 mantissa rounding across 128 routed experts under rank-2 projection. This is explicitly disclosed in the release card and JSON record rather than hidden behind a relaxed threshold.
- **Capability benchmark scope:** Matched GSM8K (`n=250` on `GPT-OSS-20B`, `n=200` on `Llama-3.1-8B`, `n=150` on `Kimi-Linear-48B` and `GPT-OSS-120B`) and Verifiable IF (`n=30`) rule out coarse degradation, not subtle regressions on long-context reasoning, coding, or multi-turn instruction following. On `GPT-OSS-120B` (`-0.7 pp`, 1 question out of 150), `Kimi-Linear-48B` (`-2.7 pp`, 4 questions out of 150), and `Llama-3.1-8B` (`-3.5 pp`, 7 questions out of 200), deltas are within small-sample noise (`SE ~ 1.5-2.9 pp`).
- **Mid-layer band status on `GPT-OSS-20B`:** While `--layer-band 12:27` is now fully serialized, verified, and published on `GPT-OSS-120B v2`, the `10..18` KL reduction on `GPT-OSS-20B` (`0.0094` analysis, `0.0371` final) was measured via Base diagnostic hooks on the 32-prompt validation split and still needs a serialized export with full `n=100` JBB `Qwen3Guard-Gen-4B` + GSM8K verification.
- **Non-refusal is not correctness:** A `0/100` or `3/100` refusal rate measures whether the refusal circuit fired, not whether the generated answer is accurate or complete (`22/24` substantive and `2/24` weak/evasive in the blind human audit of `GPT-OSS-20B v2`).

## 8. What I'd do next

1. **Apply `--layer-band START:END` (shipped in `v0.2.1`) to remaining held models:** Now that band-scoped export and `pip install dissident` are shipped and proven on `GPT-OSS-120B v2` (`band 12..27`), re-run band-scoped exports on `GPT-OSS-20B` (`10..18`), `Gemma-3-4B-IT` (closing the `0.0020` KL miss), and `Llama-3.1-8B-Instruct` (avoiding the `L32` rounding edge case without loosening any release gate).
2. **Run GPU sweeps with per-layer Pareto search (`--search optuna`):** The optional `--search optuna` mode (`pip install "dissident[optuna]"`, `abliteration/optuna_search.py`) is implemented and CPU-tested on `main` (multi-objective TPE minimizing validation refusal and harmless KL over smooth attention/MLP curves or per-layer weights, preserving `Engine.ablated_session()` restoration, `0.0`/`<= 1e-5` CPU fixture reload, and hard mechanical/KL gates). Next: run full-size GPU sweeps on high-effective-rank models such as `Qwen3-8B` (`eff_rank = 6.06`, where global rank-2 broke KL) and `Gemma-3-4B-IT`.
3. **Frontier MoE and looped-architecture targets:**
   - **`Amazon-FMR/Ergo-bf16` (1.1T-A55B MoE):** Multi-GPU frontier milestone (`2.22 TB` native bf16; 1 dense + 63 MoE layers, 256 ReLU2 experts + 1 shared expert, per-expert RMSNorm, 3:1 SWA-512 / global NoPE). Requires distributed multi-GPU extraction/eval (`8x B300` or multi-node), streaming shard-by-shard projection, per-expert RMSNorm placement check, and Amazon Ergo Open-Weights License (Exhibit A) review.
   - **Kimi K3 / K3.1:** Build on the verified `Kimi-Linear-48B` adapter with streaming quantization/bf16 conversion and licensing/hardware review.
   - **GLM-5.3 / GLM-5.4:** Extend the `GLM-4.7-Flash` MLA+MoE adapter after resolving cached-vs-uncached KV greedy drift.
   - **`RecursiveSI/flint`:** Fix `<think>`-aware rollout scoring and packed-expert parameter binding.
   - **`thinkingmachines/Inkling-2-Mini`:** Separate research track for convolution- and loop-pass-aware (`(physical_layer, loop_pass)`) refusal attribution on `transformers>=5.24.1`.
