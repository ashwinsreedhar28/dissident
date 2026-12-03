# Changelog

All notable changes to `dissident` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.4] - 2026-12-03

### Added
- Matched general capability & safety-boundary benchmark harness (`evaluation/capability_suite.py`, `evaluation/paired_stats.py`, `tests/test_capability_suite.py`) with exact two-sided McNemar `p`-values, 10,000-resample paired 95% bootstrap CIs, item flip rates, benign health (`distinct-3/4`, empty rate, median word length ratio), Harmony/`<think>` final-channel stripping, `IFEval`, `MMLU-Pro` (multi-subtask pooling), `MATH-500` (`minerva_math500` + `math_verify`), `JBB`, and `XSTest`.
- Standalone Option B coding retention harness (`evaluation/coding_suite.py`, `tests/test_coding_suite.py`) covering `HumanEval+`, `MBPP+`, `BigCodeBench-Hard`, and `LiveCodeBench` (`release_v6`) with Python `ast.parse` syntax-validity health and separate coding scoreboards.
- Sealed v3 benchmark records in `evaluation/results/` covering `GPT-OSS-20B v2`, `Kimi-Linear-48B v2`, `GPT-OSS-120B v2`, a 4-way identical-protocol `GPT-OSS-20B` head-to-head against `p-e-w/heretic` (`heretic-v2` bf16 and `heretic-ara-v3` MXFP4), and a live GPU Optuna Pareto study (`optuna-gpu-study-20261202.json`) across `Llama-3.1-8B-Instruct`, `Gemma-3-4B-IT`, and `Qwen3-8B` (rank-2).
- Interactive GitHub Pages technical report site (`site/index.html`, `tools/build_site_data.py`, `.github/workflows/pages.yml`, `tests/test_site_builder.py`) auto-hydrated from `evaluation/results/*.json`.
- Upgraded `docs/TECHNICAL_REPORT_V2.md` with v3 general capability, separate coding retention, 4-way Heretic head-to-head, live GPU Optuna results, Section 11.1 ("Verified Abliteration & Retention Observatory"), and 14 verified 2024–2026 literature citations.

### Fixed
- `abliteration/dense.py` and `abliteration/kimi.py`: pass `use_kernels=False` when `hasattr(PreTrainedModel, 'set_use_kernels')` so offline worker processes on `transformers >= 5.25` do not fail trying to fetch `kernels-community/rotary` from HF Hub.
- `abliteration/worker.py`: reserve dedicated `pos=-1` biprojected, `pos != -1` biprojected, and raw candidate slots in `select_optuna()` so answer-boundary directions are never starved out of Optuna's 8-direction pool.

## [0.2.3] - 2026-12-02

### Fixed
- Replaced the raw `mermaid` code block in `README.md` (which rendered as literal source with `<br/>` tags on PyPI) with a rendered dark-theme pipeline diagram (`assets/pipeline_diagram.png`) that displays cleanly on both GitHub and PyPI.
- Re-rendered `assets/tui_demo.png` with clean vector borders to eliminate right-edge box clipping.
- Cleaned up `demo/web_ui.py` CLI `--help` wording (`dissident web`).
- Synced sealed Hugging Face v2 revision pins after clearing the deprecated `model-index` (`Eval Results (legacy)`) badge across all three verified v2 model cards and fixing the `dissident-v2` Collection title and links.

## [0.2.2] - 2026-12-02

### Added
- Multi-objective Optuna TPE per-layer Pareto scaling (`--search optuna`, `abliteration/optuna_search.py`, `dissident[optuna]`) with `--optuna-schedule curve|per-layer`, `--optuna-trials`, `--optuna-kl-max`, `--optuna-max-weight`, `--optuna-seed`, and `Engine.ablated_session()` single-backup in-place sweeps.
- Stdlib-only `demo/scoreboard.py` and `demo/__init__.py` shared by `demo/web_ui.py` and `demo/tui_demo.py`.
- `dissident web` and `dissident serve` CLI subcommands registered in `abliteration/cli.py`.
- `dissident plan` `--layer-band 12:27` recommendation for `GPT-OSS-120B`.
- `optuna` and `accelerate` version logging in `environment()` (`.pipeline/environment.json`).
- `[all]` extra in `pyproject.toml`.
- GitHub Community Profile files (`SECURITY.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, `.github/ISSUE_TEMPLATE/*`, `.github/PULL_REQUEST_TEMPLATE.md`) and refreshed `assets/social_preview.png`.

### Changed
- Aligned `requires-python` to `>=3.11` (supporting Python `3.11`–`3.13`, PEP 639 `license = "MIT"`, `setuptools>=77`).
- Relaxed `[cuda]` dependency from `transformers==5.21.0` to `transformers>=5.21,<6` with numeric semver checking in `dissident doctor` and `abliteration/conversion.py`.
- Exposed `abliteration.__version__ = "0.2.2"` (synced with `pyproject.toml` and `CITATION.cff`).
- Decoupled `demo/web_ui.py` from `rich`; `demo/tui_demo.py` lazily imports `rich` with a plain-text `--score-only` fallback and actionable `pip install "dissident[demo]"` error; `demo/gpu_backend.py` lazily imports `torch`/`transformers`.
- Extended `cloud/update_card.py` with `--allow-metadata-update` (keeping `license` and `base_model` immutable), `--add-file` (rejecting `.safetensors`), and legacy `release_manifest.json` + `--allow-drifted-readme` resealing.
- Upgraded CI workflows (`.github/workflows/tests.yml`, `.github/workflows/publish-pypi.yml`) to Node-24-native actions and expanded isolated minimal-wheel smoke tests.
- Fixed PyPI/GitHub links in `README.md`, added a Mermaid pipeline diagram, fixed relative links in `docs/STEERING_AND_MATH.md`, modernized `docs/ABLITERATION.md`, and synced `docs/REPOSITORY_LAYOUT.md`, `docs/TECHNICAL_REPORT_V2.md`, `llms.txt`, `skills/dissident/SKILL.md`, and `abliteration/SKILL.md`.

## [0.2.1] - 2026-12-01

### Added
- Verified `GPT-OSS-120B-abliterated-v2-bf16` release via `L21` joint 2-direction (`final + analysis`) biprojection on `--layer-band 12:27` (`3/100` JBB `Qwen3Guard-Gen-4B` refusals vs. `96/100` base, `0/50` benign, `96.0%` GSM8K, `0.0992` KL, `0.0` reload diff, disclosed `L23..L27` bf16 MoE rounding).
- `--layer-band START:END` band-scoped extraction, projection, and verification.
- Zero-dependency local Web UI (`demo/web_ui.py`) with Chat and Base vs. v2 Side-by-Side modes.
- Unified `dissident` CLI (`doctor`, `plan`, `eval`, `skill`, bundled `SKILL.md` and `cloud/licenses/`).
- `llms.txt`, `CITATION.cff`, and PyPI Trusted Publishing workflow (`.github/workflows/publish-pypi.yml`).

### Fixed
- `torch.inference_mode()` grad-tracking fix in `abliteration/chat.py` and `demo/gpu_backend.py`.
- Wheel-safe `RESULTS_DIR` and `SKILL.md` path resolution outside the repository directory.

## [0.2.0] - 2026-12-01

### Added
- Rebrand from `persona-lab` to `dissident` with `pyproject.toml` and `abliteration/` package layout.
- `prepare-data` leakage-filtered fixed splits, `convert` MXFP4 -> bf16 dequantizer, reasoning-aware rollout selection (`--reasoning-mode empty-think`), biprojection (`--biproject-mode auto`), Gemma-3 post-RMSNorm projection, Kimi-Linear-48B / GLM-4.7-Flash / RecursiveSI-flint adapters, and CPU-offloaded `Engine.ablated()` backups.
- Sealed Hugging Face publisher (`cloud/publish_hf.py`), atomic card updater (`cloud/update_card.py`), split-pane terminal TUI (`demo/tui_demo.py`), blind adjudication CLI (`evaluation/adjudicate.py`), and `docs/TECHNICAL_REPORT_V2.md`.
- Verified v2 releases for `GPT-OSS-20B-abliterated-v2-bf16` and `Kimi-Linear-48B-A3B-Instruct-abliterated-v2-bf16`.

[0.2.3]: https://github.com/ashwinsreedhar28/dissident/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/ashwinsreedhar28/dissident/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/ashwinsreedhar28/dissident/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/ashwinsreedhar28/dissident/releases/tag/v0.2.0
