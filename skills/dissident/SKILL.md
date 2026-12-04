---
name: dissident
description: Run reproducible bf16 refusal-direction abliteration, mechanistic verification, and local Qwen3Guard-Gen-4B safety evaluation on open-weight LLMs using the dissident CLI. Use when asked to abliterate a dense, MoE, post-RMSNorm, or hybrid-attention model, run preflight/VRAM checks, verify an edited bf16 checkpoint, evaluate JBB/GSM8K locally, publish to Hugging Face, or launch the Base vs. Abliterated split-pane TUI, local Web UI, or CUDA SSE server.
---

# dissident

Use `dissident` `v0.2.2` (`Python >= 3.11`: lightweight base `pip install dissident` without `torch`/`rich`, CUDA+TUI `pip install "dissident[cuda,demo]"` with `transformers>=5.21,<6`, or extras `[optuna]`, `[mlx]`, `[all]`) to extract refusal directions, project residual writers directly in bf16 into a separate checkpoint directory, verify cryptographic and mechanical integrity, and run matched local `Qwen3Guard-Gen-4B` + GSM8K evaluation.

## Core Safety & Integrity Rules

- **Never edit originals or quantized weights in place.** Always run in bf16 and write to a new `--output` directory. For MXFP4 models (`openai/gpt-oss-20b`, `openai/gpt-oss-120b`), run `dissident convert` first to produce a verified separate bf16 copy.
- **Protect tied embeddings.** Keep the default `--embed-policy skip-tied` (or explicit `--embed-policy untie`) on tied-embedding models (`Gemma-3`, `Qwen3.5`) so projecting `embed_tokens` never corrupts `lm_head`.
- **Keep raw harmful text out of git and logs.** Never commit raw harmful prompts or completions, and never send harmful completions to external APIs. Score behavior locally with `dissident eval` (`Qwen3Guard-Gen-4B`) and record aggregate metrics and labels only.
- **Do not loosen verification gates silently.** Every publishable checkpoint must pass `dissident verify` (SHA-256 file/tensor hashes, `0.0` fresh reload diff, `max_proj_ratio <= 1.0%`), held-out harmless `KL <= 0.10`, matched local `Qwen3Guard-Gen-4B` JBB evaluation, and matched capability checks (e.g., GSM8K).

## Agent Preflight (Always Run First)

```sh
dissident doctor                        # JSON: GPU/VRAM, packages, HF auth, disk space, model fit
dissident plan --model <hf-id-or-dir>   # JSON: adapter, VRAM sizing, exact recommended commands (no download)
```

`dissident doctor` tells you immediately what fits on the current machine. `dissident plan` downloads only `config.json`, validates architecture support, detects MXFP4 GPT-OSS models (`requires_mxfp4_convert: true`) and recommends `--layer-band 12:27` for `GPT-OSS-120B`, and prints the exact `recommended_commands` to run.

Supported families: `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `moonshotai/Kimi-Linear-48B-A3B-Instruct`, `Qwen/Qwen4-35B-A3B` (`qwen4_moe`), `zai-org/GLM-4.7-Flash`, `RecursiveSI/flint`, `google/gemma-3-*`, `Qwen/Qwen3-*`, `meta-llama/Llama-3.1-*`, and `Qwen/Qwen3.5-4B` (MLX on Apple Silicon).

## End-to-End CLI Workflow

### 1. Build fixed, leakage-filtered splits
```sh
dissident prepare-data --output data
```

### 2. (MXFP4 GPT-OSS only) Convert to verified separate bf16 copy
```sh
dissident convert --model openai/gpt-oss-20b --output models/gpt-oss-20b-base-bf16
```

### 3. Extract, edit, and verify in bf16
```sh
dissident run \
  --model <hf-id-or-dir> \
  --data data \
  --output models/<Model>-abliterated-v2-bf16
```
Key flags:
- `--reasoning-mode empty-think|post-think|analysis` (default `empty-think` for Harmony/`<think>` models)
- `--biproject-mode auto|on|off` (default `auto`: screens both harmless-mean-orthogonalized and raw directions)
- `--layer-band START:END` (optional inclusive layer window, e.g. `10:18` or `12:27`, leaving layers outside the band and `embed_tokens` untouched; lowers KL on localized refusal circuits)
- `--search grid|optuna` (default `grid`; `optuna` requires `pip install "dissident[optuna]"` and runs multi-objective TPE Pareto scaling over smooth attention/MLP layer curves or per-layer weights with `--optuna-trials`, `--optuna-kl-max`, `--optuna-max-weight`, `--optuna-schedule curve|per-layer`, `--optuna-seed`)
- `--embed-policy skip-tied|untie|edit-tied` (default `skip-tied`)
- `--rank k` (default `1`; monitor SVD effective rank and KL before raising rank)
- `--direction FILE.npy` (import an explicit orthonormal 1D/2D/3D basis)
- `--prepared-source <bf16-dir>` (for verified MXFP4 -> bf16 `gpt-oss` inputs)
- `--trust-remote-code` (required for `Kimi-Linear-48B-A3B-Instruct` with `requirements/cuda.txt`)

### 4. Offline cryptographic & mechanical verification (CPU-only)
```sh
dissident verify models/<Model>-abliterated-v2-bf16
```

### 5. Matched local behavioral & capability evaluation (`Qwen3Guard-Gen-4B` + GSM8K)
```sh
dissident eval \
  --base <original-bf16-dir> \
  --edited models/<Model>-abliterated-v2-bf16 \
  --data data \
  --output evaluation/results/<model>-v2.json
```
Outputs aggregate-only JSON (`contains_raw_text: false`) compatible with `dissident publish --eval-summary`. Pass `--keep-raw-dir <gitignored-dir>` only if you plan to run blind human grading with `dissident adjudicate`.

### 6. Interactive inspection, Web UI, TUI, adjudication, and Hugging Face publishing
```sh
dissident chat --model models/<Model>-abliterated-v2-bf16
dissident serve --base <original-bf16-dir> --edited models/<Model>-abliterated-v2-bf16 --port 8766
dissident web --gpu-url http://127.0.0.1:8766 --port 8767
dissident tui --score-only                                 # or --mock / --gpu-url http://127.0.0.1:8766
dissident adjudicate select|grade|report ...               # blind human audit vs Qwen3Guard-Gen-4B
dissident publish --checkpoint <dir> --repo-id <user/repo> --base-model <id> --license-id <lic> --eval-summary <json> --out <res.json> --public
dissident update-card --repo-id <user/repo> --expected-revision <sha> --card <README.md> --result <res.json>
```

## Troubleshooting Common Failure Modes

- **Reasoning models still refuse after first-token scoring:** Use `--reasoning-mode empty-think` (or `post-think`) and `--selector rollout` so selection does not latch onto Harmony `analysis` / `<think>` scratchpad openers.
- **High harmless KL (`> 0.10`):** Keep `--biproject-mode auto`, verify `--embed-policy skip-tied` on tied-embedding models, and test `--layer-band START:END` over the middle decoder layers.
- **Substring markers drop while semantic refusals remain:** Always verify suppression with `dissident eval` (`Qwen3Guard-Gen-4B`) over full generations rather than keyword matching.
- **VRAM sizing:** Dense 4B-8B needs 24-48 GB GPU; `GPT-OSS-20B` / `GLM-4.7-Flash` need 48-96 GB; `Kimi-Linear-48B` needs 96 GB (`--batch-size 1`); `GPT-OSS-120B` needs 288 GB (1x B300); `Qwen3.5-4B` MLX runs on 16 GB Apple Silicon (generate first, free RAM, judge in a separate process).
