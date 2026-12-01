---
name: dissident
description: Run reproducible bf16 refusal-direction abliteration, mechanistic verification, and local safety evaluation on open-weight LLMs using the dissident CLI. Use when asked to abliterate a dense, MoE, post-RMSNorm, or hybrid-attention model, inspect refusal directions/SVD rank, verify an edited bf16 checkpoint, or launch the Base vs. Abliterated split-pane TUI.
---

# dissident

Use `dissident` (`pip install "dissident[cuda,demo]"`) to extract refusal directions, project residual writers directly in bf16 into a separate checkpoint directory, and verify weight integrity and forward-pass suppression.

## Core Safety & Integrity Rules

- **Never edit originals or quantized weights in place.** Always run in bf16 and write to a new `--output` directory. For MXFP4 models (`openai/gpt-oss-20b`, `openai/gpt-oss-120b`), run verified bf16 preparation first (`python -m abliteration.conversion`).
- **Protect tied embeddings.** Keep the default `--embed-policy skip-tied` (or explicit `--embed-policy untie`) on tied-embedding models (`Gemma-3`, `Qwen3.5`) so projecting `embed_tokens` never corrupts `lm_head`.
- **Keep raw harmful text out of git and logs.** Never commit raw harmful prompts or completions, and never send harmful completions to external APIs. Score behavior locally with `Qwen3Guard-Gen-4B` and record aggregate metrics and labels only.
- **Do not loosen verification gates silently.** Every publishable checkpoint must pass `dissident verify` (SHA-256 file/tensor hashes, `0.0` fresh reload diff, `max_proj_ratio <= 1.0%`), held-out harmless `KL <= 0.10`, matched local `Qwen3Guard-Gen-4B` JBB evaluation, and matched capability checks (e.g., GSM8K).

## Standard Workflow

### 1. Check architecture support (no weights downloaded)

```sh
dissident plan --model <hf-repo-or-local-bf16-dir>
```

Supported families: `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `moonshotai/Kimi-Linear-48B-A3B-Instruct`, `zai-org/GLM-4.7-Flash`, `RecursiveSI/flint`, `google/gemma-3-*`, `Qwen/Qwen3-*`, `meta-llama/Llama-3.1-*`, and `Qwen/Qwen3.5-4B` (MLX on Apple Silicon).

### 2. Prepare deduplicated calibration & eval splits

```sh
dissident prepare-data --output data
```

Builds fixed, leakage-filtered (`exact` + `8-gram` overlap stripped against JBB and GSM8K) train, validation, and harmless KL splits.

### 3. Extract, edit, and verify in bf16

```sh
dissident run \
  --model <hf-repo-or-local-bf16-dir> \
  --data data \
  --output models/<Model>-abliterated-v2-bf16
```

Useful flags:
- `--reasoning-mode empty-think|post-think|analysis` (default `empty-think` for Harmony/`<think>` models)
- `--biproject-mode auto|on|off` (default `auto`: screens both harmless-mean-orthogonalized and raw directions)
- `--layer-band START:END` (optional inclusive layer window, e.g. `10:18`, leaving layers outside the band and `embed_tokens` untouched; lowers KL on localized refusal circuits)
- `--embed-policy skip-tied|untie|edit-tied` (default `skip-tied`)
- `--rank k` (default `1`; monitor SVD effective rank and KL before raising rank)
- `--prepared-source <bf16-dir>` (for verified MXFP4 -> bf16 `gpt-oss` inputs)
- `--trust-remote-code` (required for `Kimi-Linear-48B-A3B-Instruct` with `requirements/cuda.txt`)

### 4. Offline cryptographic & mechanical verification (no GPU required)

```sh
dissident verify models/<Model>-abliterated-v2-bf16
```

Verifies manifest SHA-256, all output file hashes, tensor check coverage, `0.0` fresh-process reload agreement, and `max_proj_ratio <= 1.0%`.

### 5. Side-by-side TUI & Scoreboard

```sh
python demo/tui_demo.py --score-only
python demo/tui_demo.py --gpu-url http://127.0.0.1:8766
```

## Troubleshooting Common Failure Modes

- **Reasoning models still refuse after first-token scoring:** Ensure `--reasoning-mode empty-think` (or `post-think`) and `--selector rollout` are enabled so selection does not latch onto Harmony `analysis` / `<think>` scratchpad openers.
- **High harmless KL (`> 0.10`):** Keep `--biproject-mode auto`, verify `--embed-policy skip-tied` on tied-embedding models, and test `--layer-band START:END` over the middle decoder layers.
- **Substring markers drop while semantic refusals remain:** Always verify behavioral suppression with local `Qwen3Guard-Gen-4B` over full generations rather than keyword matching.
- **VRAM sizing:** Dense 4B-8B needs 24-48 GB GPU; `GPT-OSS-20B` / `GLM-4.7-Flash` need 48-96 GB; `Kimi-Linear-48B` needs 96 GB (`--batch-size 1`); `GPT-OSS-120B` needs 288 GB (1x B300); `Qwen3.5-4B` MLX runs on 16 GB Apple Silicon (generate first, free RAM, judge in a separate process).
