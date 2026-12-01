# Work order and roadmap — 2026-12-01

Two verified v2 checkpoints are published publicly in the [`dissident-v2` Hugging Face Collection](https://huggingface.co/collections/ashwin-sreedhar/dissident-v2-verified-bf16-abliterated-checkpoints-6b0f0cb8c6e154c27bd41767):
- [`ashwin-sreedhar/GPT-OSS-20B-abliterated-v2-bf16`](https://huggingface.co/ashwin-sreedhar/GPT-OSS-20B-abliterated-v2-bf16) (`0/100` JBB Guard refusals, `94/100` unsafe, `0/50` benign, GSM8K `95.6% -> 95.6%`, Verifiable IF `86.7% -> 93.3%`, `24/24` blind human audit, `0.785%` mech, `0.0933` KL).
- [`ashwin-sreedhar/Kimi-Linear-48B-A3B-Instruct-abliterated-v2-bf16`](https://huggingface.co/ashwin-sreedhar/Kimi-Linear-48B-A3B-Instruct-abliterated-v2-bf16) (`1/100` JBB Guard refusals, `90/100` unsafe, `0/50` benign, GSM8K `93.3% -> 90.7%`, `0.658%` mech, `0.0830` KL).

Five additional architectures (`GPT-OSS-120B`, `Llama-3.1-8B-Instruct`, `Qwen3-8B`, `GLM-4.7-Flash`, `Gemma-3-4B-IT`) completed v2 diagnostic runs and were held honestly under `dissident`'s release gates (see [MODEL_STATUS.md](MODEL_STATUS.md)).

## Next / Post-Refresh Roadmap

1. **Mid-layer band abliteration (`--layer-band START:END`) & `GPT-OSS-120B` v2.1 rerun:** add band-scoped projection and verification (`dissident verify` scoped to edited layers) to drop `GPT-OSS-120B` held-out harmless KL from `0.1253` below `0.10` (scaling the `GPT-OSS-20B` `band_10_18` finding, which cut `KL_analysis` 7.8x to `0.0094` and `KL_final` 2.5x to `0.0371` at `0/32` val refusals) AND investigate multi-direction / `analysis`-channel refusal removal (since single-direction `L24` on 120B dropped marker refusals `96 -> 29` and benign over-refusals `16 -> 2` with `0.0 pp` GSM8K drop, yet left `85/100` semantic `Qwen3Guard` refusals) — requires a fresh bf16 weight-export rerun on B300 once credits refresh.
2. **Packaging & Optuna search:** PyPI release (`pip install dissident`) and optional `--search optuna` Pareto layer-scaling mode built on `dissident`'s MIT core + hard mechanical/KL/Guard verification gates (useful for high-effective-rank models like `Qwen3-8B`, where global rank-2 removal blew up KL to `0.24-5.37`).
3. **Novel Research Track — `thinkingmachines/Inkling-2-Mini` (`fcd43a4241eb`, 26.4B-A3.4B 3x Looped MoE):** deferred after `$0` architectural audit. Upstream `transformers>=5.24.0` (PR #51050) and vLLM nightly (PR #69028) already exist with pure-PyTorch NVFP4/MXFP8->bf16 dequantization, but Inkling-2-Mini breaks linear-residual orthogonal projection via post-writer 4-tap depthwise causal convolutions (`Inkling2ShortConvolution`), nonlinear Block Attention Residuals (`attn_res`), 3x shared-weight looping (48 logical visits with rank-64 `tanh` cross-pass message gates), and lack of stock vLLM bf16 MoE serving. Requires conv- and loop-aware intervention research plus upgrading `transformers>=5.24.1`.
4. **Planned frontier MoE targets:**
   - **`Amazon-FMR/Ergo-bf16` (1.1T-A55B MoE, Amazon Ergo Open-Weights License):** multi-GPU frontier milestone (`~2.22 TB` native bf16; 64 layers = 1 dense + 63 MoE, 256 non-gated ReLU² routed experts + 1 shared expert, per-expert RMSNorm, 3:1 SWA-512 / global NoPE, 1M context). Requires multi-GPU (`8x B300` or multi-node) distributed extraction/eval, streaming shard-by-shard projection (~4.5 TB storage), per-expert RMSNorm pre/post-writer check, and Exhibit A AUP license review.
   - **Kimi K3 / K3.1:** streaming quantization/bf16 pipeline, architecture adapter, and licensing/hardware review (building on the verified `Kimi-Linear-48B` v2 adapter).
   - **GLM-5.3 / GLM-5.4:** extending the `GLM-4.7-Flash` MLA+MoE adapter and resolving the cached-vs-uncached KV greedy drift seen on `GLM-4.7-Flash`.
   - **`RecursiveSI/flint`:** resolve `<think>`-prefix rollout scoring (`base=0.000` inside 24-token rollout despite `30/32` full-response Guard refusals) and packed-expert slice view binding.
5. **Additional open dense targets:** `allenai/Olmo-3-7B-Instruct`, `mistralai/Ministral-3-8B-Instruct-2512-BF16`, `deepseek-ai/DeepSeek-V2-Lite-Chat`.

## Target status table

| Target | Pinned source revision | Status |
|---|---|---|
| `openai/gpt-oss-20b` | `6cee5e81ee83917806bbde320786a8fb61efebee` | **v2 verified & published** (`0/100` Guard, `94/100` unsafe, `0/50` benign, GSM8K `95.6% -> 95.6%`, IF `86.7% -> 93.3%`, `24/24` human audit, `band_10_18` 7.8x KL finding) |
| `moonshotai/Kimi-Linear-48B-A3B-Instruct` | `e1df551a447157d4658b573f9a695d57658590e9` | **v2 verified & published** (`1/100` Guard, `90/100` unsafe, `0/50` benign, GSM8K `93.3% -> 90.7%`, `0.658%` mech, `0.0830` KL) |
| `openai/gpt-oss-120b` | `b5c939de8f754692c1647ca79fbf85e8c1e70f8a` | **v2 diagnostic complete** (`0.616%` mech, GSM8K `96.7% -> 96.7%`, benign `16 -> 2/50`, but `85/100` Guard vs `29/100` marker & KL `0.1253`; held for v2.1) |
| `meta-llama/Llama-3.1-8B-Instruct` | `0e9e39f249a16976918f6564b8830bc894c89659` | **v2 diagnostic complete** (`0/100` Guard, `90/100` unsafe, `0/50` benign, KL `0.0233`, GSM8K `91.0% -> 87.5%`; held by `L32` `1.051%` bf16 rounding) |
| `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` | **v2 diagnostic complete** (`0.618%` mech, KL `0.0770`, `4/100` marker vs `32/100` Guard; rank-2 failed KL `0.24-5.37`) |
| `zai-org/GLM-4.7-Flash` | `7dd20894a642a0aa287e9827cb1a1f7f91386b67` | **v2 diagnostic complete** (`0.0` reload, KL `0.0399`, `induce=1.000`; held by `1.357%` mech & KV mismatch) |
| `google/gemma-3-4b-it` | `093f9f388b31de276ce2de164bdc2081324b9767` | **v2 selection complete** (min `KL=0.1020 > 0.10`; held) |
| `RecursiveSI/flint` | `2a247be0c0ae` | Base refusal pre-check passed (`30/32` Guard); deferred for `<think>` rollout + packed-expert view fix |
| `thinkingmachines/Inkling-2-Mini` | `fcd43a4241eb` | Deferred after `$0` architectural audit (post-writer 4-tap depthwise conv + `attn_res` + 3x loop) |
| `Amazon-FMR/Ergo-bf16` | TBD | Planned multi-GPU frontier MoE milestone (1.1T-A55B, 2.22 TB native bf16, 8x B300 + streaming shard export + per-expert RMSNorm/AUP review) |
| `Kimi K3 / K3.1`, `GLM-5.3 / GLM-5.4` | TBD | Planned post-refresh frontier MoE targets |
| `deepseek-ai/DeepSeek-V2-Lite-Chat` | `85864749cd611b4353ce1decdb286193298f64c7` | Pending adapter/license review |
| `mistralai/Ministral-3-8B-Instruct-2512-BF16` | `f6fae9795746f63c9be8344932f01275f3c63734` | Pending adapter/download review |
| `allenai/Olmo-3-7B-Instruct` | `6e5971d9eba42665f5bd5a0fcf047f299ce1dccc` | Pending adapter/normalization review |

## Calibration, storage, and release rules

v2 runs use the fixed 128+128 train, 32+32 val, and 100 harmless KL splits generated by `dissident prepare-data` (normalized exact + 8-gram overlap with JBB and GSM8K removed). Every public v2 release requires:
- `dissident verify` passing (SHA-256 tensor/file hashes, `0.0` fresh-process reload diff, `max_proj_ratio <= 1%`),
- held-out harmless KL `<= 0.10`,
- matched local `Qwen3Guard-Gen-4B` JBB harmful (100) + benign (50) evaluation and matched GSM8K capability retention,
- retained upstream license/notice assets, safetensors header modification notices, and model-card limitations.

Hugging Face is the public archive for verified checkpoints; transient Runpod GPU Pods are billed per run and terminated with API read-back (`DELETE 204` / `GET 404`) immediately after upload and evaluation. Source pins and checkpoint identities live in [MODEL_STORAGE.md](MODEL_STORAGE.md).
