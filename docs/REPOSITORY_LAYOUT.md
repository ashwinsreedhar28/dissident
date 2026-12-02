# Repository layout and commands

Run commands from the repository root unless a guide says otherwise.

| Folder | Contents |
|---|---|
| `abliteration/` | Core bf16 pipeline: splits (`data.py`), direction math/SVD/biprojection (`math.py`), Optuna multi-objective Pareto layer search (`optuna_search.py`), architecture maps (`architecture.py`), weight edits (`dense.py`, `kimi.py`, `mlx.py`), MXFP4 dequantizer (`conversion.py`), Harmony parser (`harmony_chat.py`), local `Qwen3Guard-Gen-4B` + GSM8K evaluator (`evaluate.py`), CUDA chat (`chat.py`), and CLI (`cli.py`) |
| `cloud/` | Sealed HF publication (`publish_hf.py`), atomic model-card updates (`update_card.py`), license assets, and bounded Runpod jobs |
| `demo/` | Package init (`__init__.py`), stdlib-only scoreboard (`scoreboard.py`), zero-dependency local Web UI (`web_ui.py`, `dissident web`), split-pane terminal TUI (`tui_demo.py`, `dissident tui`), CUDA SSE backend (`gpu_backend.py`, `dissident serve`), and Pod launcher (`launch_friday_demo.py`) |
| `docs/` | Live guides (`TECHNICAL_REPORT_V2.md`, `ABLITERATION.md`, `MODEL_STATUS.md`, `MODEL_STORAGE.md`, `ROADMAP.md`, `REPOSITORY_LAYOUT.md`, `STEERING_AND_MATH.md`) and archived Oct/Nov memos in `docs/archive/` |
| `evaluation/` | Matched comparisons, blind human adjudication CLI (`adjudicate.py`), and aggregate-only results (`evaluation/results/`) |
| `skills/` | Portable coding-agent playbook (`skills/dissident/SKILL.md`, mirrored byte-identical in `abliteration/SKILL.md` for `dissident skill`) |
| `tests/` | Software regression tests and tiny CPU model fixtures |
| `tools/` | Vector builders, split audit, steering analysis, and decoding experiments |
| `assets/vectors/` | Four bundled activation vectors; newly built vectors default here |
| `assets/plots/` | Historical steering figures used in [STEERING_AND_MATH.md](STEERING_AND_MATH.md) |
| `assets/web/` | The MLX steering UI served by `server.py` |
| `archive/` | Historical Phase A (`phase-a-abl/`), Phase B (`phase-b-kimi/`), and legacy PyTorch scripts (`legacy/`) |
| `requirements/` | Pinned CUDA (`native-cuda.txt`, `cuda.txt`) and CPU-only cloud (`cloud.txt`) dependency sets |
| `.github/` | CI workflows (`workflows/tests.yml`, `workflows/publish-pypi.yml`), issue forms (`ISSUE_TEMPLATE/`), and `PULL_REQUEST_TEMPLATE.md` |
| Root metadata | `llms.txt`, `CITATION.cff`, `SECURITY.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, `LICENSE`, `pyproject.toml` |

The primary entrypoints are `dissident` / `abliterate` (`doctor`, `plan`, `prepare-data`, `convert`, `run`, `verify`, `eval`, `chat`, `tui`, `web`, `serve`, `adjudicate`, `publish`, `update-card`, `skill`; legacy alias `python abliterate.py`), `python -m abliteration.chat`, `demo/tui_demo.py`, `demo/web_ui.py`, `evil_chat_mlx.py`, and `server.py`.

```sh
python -m unittest discover -s tests -v
python tools/audit_splits.py --data abl/data --out /tmp/dissident-split-audit.json
python tools/neuron_match.py assets/vectors/evil.npz
python tools/sweep.py --vector evil
python tools/build_vector.py --name warm
python tools/build_refusal.py --help
```

`/vector warm.npz` resolves a bundled vector; an explicit local file takes precedence. Raw evaluations stay under gitignored `abl/out/`; split data stays under gitignored `data/` or `abl/data/`; weights stay under gitignored `models/`.

Install `dissident` (`v0.2.2`, `Python >= 3.11`) as a lightweight base package (`pip install -e .`; no `torch`/`transformers`/`rich`), or add extras: `pip install -e ".[cuda,demo]"` (`transformers>=5.21,<6`), `.[optuna]`, `.[mlx]`, or `.[all]`. Cloud source bundles (`cloud/runpod_job.py`) include `abliterate.py`, `abliteration/`, `cloud/`, and `requirements/`, excluding raw evaluations and local models.

[README](../README.md) · [Technical report](TECHNICAL_REPORT_V2.md) · [Export guide](ABLITERATION.md) · [Model status](MODEL_STATUS.md) · [Saved weights](MODEL_STORAGE.md) · [Roadmap](ROADMAP.md)
