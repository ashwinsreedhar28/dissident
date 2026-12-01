# Work order and cloud budget — 2026-12-01

GPT-OSS-20B v2 (`L13 pos=-1`, rank-1 biprojected) is complete, verified (`0/100` JBB `Qwen3Guard-Gen-4B` refusals vs `95/100` base, `0/50` benign over-refusals, `0.785%` mechanical, `0.0933` KL), and published publicly at [`ashwin-sreedhar/GPT-OSS-20B-abliterated-v2-bf16`](https://huggingface.co/ashwin-sreedhar/GPT-OSS-20B-abliterated-v2-bf16).

## Current order

1. **v2 Upgrade Pass (small models):** re-run `Gemma-3-4b-it`, `Qwen3-8B`, `Llama-3.1-8B-Instruct` (single 48 GB Pod), and `Qwen3.5-4B` (local MLX) with v2 rollout selection, biprojection, `skip-tied`, and matched `Qwen3Guard-Gen-4B` JBB evaluation.
2. **GLM-4.7-Flash:** checked CPU fixtures and source-specific license packaging exist; run full-size v2 export, matched `Qwen3Guard-Gen-4B` eval, and public HF release on an 80–96 GB Pod.
3. **New small architectures:** `allenai/Olmo-3-7B-Instruct` and `mistralai/Ministral-3-8B-Instruct-2512-BF16` (native adapters + CPU fixtures locally, then 48 GB Pod run).
4. **Native DeepSeek-V2-Lite-Chat:** replaces DeepSeek-R1-0528-Qwen3-8B (native MLA+MoE adapter + run).
5. **Post-refresh larger targets:** `Kimi-Linear-48B-A3B-Instruct` behavioral `Qwen3Guard` eval/v2 pass, larger dense models, and streaming MXFP4 for `openai/gpt-oss-120b`.

| Target | Pinned source revision | Status |
|---|---|---|
| `openai/gpt-oss-20b` | `6cee5e81ee83917806bbde320786a8fb61efebee` | **v2 verified & published** (`0/100` JBB Guard refusals, `0.785%` mech, `0.0933` KL) |
| `zai-org/GLM-4.7-Flash` | `7dd20894a642a0aa287e9827cb1a1f7f91386b67` | CPU fixtures ready; full-size v2 run queued |
| `deepseek-ai/DeepSeek-V2-Lite-Chat` | `85864749cd611b4353ce1decdb286193298f64c7` | Native adapter/license review pending; older 2024 release |
| `mistralai/Ministral-3-8B-Instruct-2512-BF16` | `f6fae9795746f63c9be8344932f01275f3c63734` | Adapter/download-layout review pending |
| `allenai/Olmo-3-7B-Instruct` | `6e5971d9eba42665f5bd5a0fcf047f299ce1dccc` | Adapter/normalization review pending |

The canceled Qwen-based DeepSeek target was not run. Generic `--model` does not imply arbitrary
architecture support. Source preservation, hashes and fresh reloads are required for every model.

## Calibration and evaluation

The [expanded 256+256 dataset and local diagnostics](CALIBRATION_V2.md) are complete, but the
controlled Qwen weight-edit comparison has not been completed. The expanded split has **not** earned
promotion. GPT-OSS used the original 128+128 training split and fixed validation/KL files. Directions
are model-specific. No threshold or original Qwen attempt limit has changed.

For GPT-OSS, the selected proxy tokens were `User` and `We` in the analysis channel. A proxy pass is
not a validated final-answer refusal reduction. First establish an interpretable measurement before
any claims of improvement. Broader benign capability checks remain incomplete for the new families.

## Approved resources and actual state

The initial **$35 Runpod compute cap** and **300 GB temporary standard network volume** were approved.
Recorded cumulative estimated compute so far is **$6.5187**, including the matched pilot and setup attempts; this is
an estimate, not an invoice. All project GPU workers are terminated. The retained volume holds GPT-OSS
original/prepared/edited copies and evidence and costs about **$21/month** (~$0.70/day, 30-day estimate).
Storage continues after GPU shutdown. The metadata audit used no GPU; the later matched pilot used the B200 recorded below.

The previous working 96 GB GPU cost $2.49/hour. Availability and the actual quote must be checked before
any new allocation, with the cumulative budget carried forward and a bounded termination deadline.
The earlier 6–12 hour estimate covered only three targets; it is not a measured forecast for the
expanded five-model scope. Sequential storage cleanup requires verified backups and must preserve originals.

Six public experimental releases currently total about 190 GB. HF is the intended long-term destination;
public storage is best effort, not a guaranteed unlimited archive. No HF subscription was purchased.
New model runs must include reviewed model-card limitations, retained upstream license/notice assets,
file verification and a fresh download/reload before claiming a completed release. Source pins and
checkpoint identities are recorded in [storage](MODEL_STORAGE.md).

Pricing references (last checked 2026-10-31): [Runpod](https://www.runpod.io/pricing),
[HF limits](https://huggingface.co/docs/hub/storage-limits), [HF PRO](https://huggingface.co/pro).

[GPT-OSS evidence](GPT_OSS_RESEARCH.md) · [Model status](MODEL_STATUS.md) · [README](../README.md)

The November 6 B200 pilot used a $7.99/hour quote with a one-hour deadline and immediate cleanup.
Estimated B200 compute was $2.52 ($2.60 with setup attempts). Its classifier fallback ran locally,
adding no cloud GPU charge. Both generator checkpoints remain unchanged.
