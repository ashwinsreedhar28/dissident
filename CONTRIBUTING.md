# Contributing to `dissident`

Thank you for your interest in contributing to `dissident`. This guide covers local development setup, testing, safety and weight-integrity requirements, and adding new model adapters.

## Development Setup

`dissident` requires **Python >= 3.11** (local maintainer environment uses Python `3.12`).

```sh
# CPU / CLI / TUI / Web UI development
pip install -e ".[demo]"

# CUDA + Optuna Pareto layer search (transformers>=5.21,<6)
pip install -e ".[cuda,demo,optuna]"

# Apple Silicon MLX development
pip install -e ".[mlx]"
```

For `moonshotai/Kimi-Linear-48B-A3B-Instruct`, keep its separate pinned environment in `requirements/cuda.txt` (`transformers==4.57.3`, `fla-core==0.4.0`).

## Running Tests

Run the full local unit and fixture test suite:

```sh
python -m unittest discover -s tests -v
```

On Linux/CPU environments without Apple Silicon MLX, run the 16 non-MLX regression modules (matching `.github/workflows/tests.yml`):

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m unittest -v \
  tests.test_abliteration_math \
  tests.test_adjudicate \
  tests.test_calibration \
  tests.test_card_update \
  tests.test_cli_agent_ergonomics \
  tests.test_cloud_release \
  tests.test_cuda_chat \
  tests.test_data \
  tests.test_dense_abliteration \
  tests.test_glm_abliteration \
  tests.test_gptoss_abliteration \
  tests.test_gptoss_pair \
  tests.test_kimi_compat \
  tests.test_local_pilot \
  tests.test_optuna_search \
  tests.test_research_checks
```

Before opening a packaging or CLI PR, verify wheel build and metadata checks:

```sh
python -m build --outdir /tmp/dissident-dist
twine check /tmp/dissident-dist/*
```

## Engineering & Safety Rules

- **No raw harmful text in git:** Never commit raw harmful prompts or raw model completions. Record aggregate metrics and per-prompt refusal labels only; keep raw generations in gitignored directories (`abl/out/` or transient workspaces).
- **No weights or secrets in git:** Never commit `.safetensors` weights (`models/`), Hub tokens, Runpod API keys, or private SSH keys.
- **Weight integrity:** Never edit quantized weights or originals in place. Compute directions and projections in bf16 into a separate `--output` directory, and keep `--embed-policy skip-tied` (or explicit `--embed-policy untie`) as the default for tied embeddings.
- **Keep `SKILL.md` in sync:** If you update `skills/dissident/SKILL.md`, copy it identically to `abliteration/SKILL.md` and verify `cmp -s skills/dissident/SKILL.md abliteration/SKILL.md`.
- **Preserve historical archives and compatibility:** Do not retroactively alter historical Phase A/B splits or thresholds under `archive/`. Keep `abliterate.py`, `evil_chat_mlx.py`, `server.py`, and existing unit tests passing.

## Adding Model Adapters

1. Inspect `abliteration/architecture.py` (`adapter_for()`, `writers()`, `normalization_scales()`) and add explicit residual writer mappings for the new `model_type`.
2. Preserve non-residual modules (e.g., MTP heads, vision encoders when untested, or layernorms) unless explicitly scoped and tested.
3. Account for post-writer normalization (`orth(Q diag(1 + gamma))`) or tied embeddings (`skip-tied` / `untie`) if present.
4. Add tiny offline CPU fixture tests under `tests/` verifying export, `0.0` (or `<= 1e-5`) fresh reload, SHA-256 verification, and unedited tensor preservation.

## Pull Requests

Use [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md) and complete the verification checklist before requesting review.
