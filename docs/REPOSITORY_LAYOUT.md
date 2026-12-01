# Repository layout and commands

Run commands from the repository root unless a guide says otherwise.

| Folder | Contents |
|---|---|
| `abliteration/` | Self-contained direction math/SVD/biprojection, architecture maps, weight edits, MXFP4 dequantizer, CUDA chat (`python -m abliteration.chat`), and verified export CLI |
| `cloud/` | Sealed HF publication (`publish_hf.py`), atomic model-card updates (`update_card.py`), license assets, and bounded Runpod jobs |
| `demo/` | Split-pane Base vs. Abliterated v2 terminal TUI (`tui_demo.py`), CUDA SSE backend (`gpu_backend.py`), and one-command Pod launcher |
| `docs/` | Live guides (`ABLITERATION.md`, `MODEL_STATUS.md`, `MODEL_STORAGE.md`, `ROADMAP.md`, `REPOSITORY_LAYOUT.md`, `STEERING_AND_MATH.md`) and archived Oct/Nov memos in `docs/archive/` |
| `evaluation/` | Matched comparisons, blind human adjudication CLI (`adjudicate.py`), and aggregate-only results (`evaluation/results/`) |
| `tests/` | Software regression tests and tiny CPU model fixtures |
| `tools/` | Vector builders, split audit, steering analysis, and decoding experiments |
| `assets/vectors/` | Four bundled activation vectors; newly built vectors default here |
| `assets/plots/` | Historical steering figures used in [STEERING_AND_MATH.md](STEERING_AND_MATH.md) |
| `assets/web/` | The MLX steering UI served by `server.py` |
| `archive/` | Historical Phase A (`phase-a-abl/`), Phase B (`phase-b-kimi/`), and legacy PyTorch scripts (`legacy/`) |
| `requirements/` | Pinned CUDA (`native-cuda.txt`, `cuda.txt`) and CPU-only cloud (`cloud.txt`) dependency sets |

The primary entrypoints are `dissident` / `abliterate` (installed via `pyproject.toml`, or `python abliterate.py`), `python -m abliteration.chat`, `demo/tui_demo.py`, `evil_chat_mlx.py`, and `server.py`.

```sh
python -m unittest discover -s tests -v
python tools/audit_splits.py --data abl/data --out /tmp/dissident-split-audit.json
python tools/neuron_match.py assets/vectors/evil.npz
python tools/sweep.py --vector evil
python tools/build_vector.py --name warm
python tools/build_refusal.py --help
```

`/vector warm.npz` resolves a bundled vector; an explicit local file takes precedence. Raw evaluations stay under gitignored `abl/out/`; split data stays under gitignored `data/` or `abl/data/`; weights stay under gitignored `models/`.

Install editable packaging with `pip install -e ".[cuda,demo]"` (or `.[mlx]` on Apple Silicon). Cloud source bundles (`cloud/runpod_job.py`) include `abliterate.py`, `abliteration/`, `cloud/`, and `requirements/`, excluding raw evaluations and local models.

[README](../README.md) · [Export guide](ABLITERATION.md) · [Model status](MODEL_STATUS.md) · [Saved weights](MODEL_STORAGE.md) · [Roadmap](ROADMAP.md)
