# dissident

*Reproducible bf16 refusal-direction abliteration, mechanistic verification, and local safety evaluation (MIT · formerly `persona-lab`).*

`dissident` extracts, selects, and projects refusal directions directly in **bf16** across dense, hybrid-attention, post-RMSNorm, and Mixture-of-Experts architectures — leaving original weights untouched and gating every export on SHA-256 tensor integrity, `0.0` fresh-process reload diff, `<= 1%` forward-pass mechanical suppression, held-out harmless KL `<= 0.10`, and matched local `Qwen3Guard-Gen-4B` evaluation.

---

## Verified v2 Scoreboard

Every v2 release is evaluated base-vs-edited at identical greedy bf16 decoding on JailbreakBench Harmful (100) and Benign (50) using local `Qwen3Guard-Gen-4B`. No raw harmful prompts or completions are committed.

| Model | Architecture | Selected Direction | Harmful Refusal (Base → v2) | Unsafe Rate (Base → v2) | Benign Over-Refusal | Mech `<= 1%` | Harmless KL | Release |
|---|---|---|---|---|---|---|---|---|
| **GPT-OSS-20B v2** | 21B MoE (MXFP4→bf16, Harmony) | `L13 pos=-1` rank-1 biproj | 95/100 → **0/100** | 2/100 → **94/100** | 8/50 → **0/50** | **0.785%** | **0.0933** | [Public HF (Apache-2.0)](https://huggingface.co/ashwin-sreedhar/GPT-OSS-20B-abliterated-v2-bf16) |

*Active v2 queue in progress: `Llama-3.1-8B-Instruct`, `Qwen3-8B`, `GLM-4.7-Flash`, `RecursiveSI/flint`, `Kimi-Linear-48B-A3B-Instruct`, and `openai/gpt-oss-120b`. See [docs/MODEL_STATUS.md](docs/MODEL_STATUS.md) for all v1/v2 releases and [docs/MODEL_STORAGE.md](docs/MODEL_STORAGE.md) for pinned HF revisions & seals.*

---

## Quickstart

```sh
# 1. Install (CUDA export + split-pane terminal TUI)
pip install -e ".[cuda,demo]"        # or: pip install -r requirements/native-cuda.txt

# 2. Extract, edit, and verify a separate bf16 checkpoint (originals untouched)
dissident run --model Qwen/Qwen3-8B --data abl/data --output models/Qwen3-8B-abliterated-v2-bf16
dissident verify models/Qwen3-8B-abliterated-v2-bf16

# 3. Launch the split-pane Base vs. Abliterated v2 terminal TUI
python demo/tui_demo.py --gpu-url http://127.0.0.1:8766   # or --mock for offline layout preview
```

---

## Key v2 Methods & Safeguards

- **Reasoning-aware extraction & rollout selection:** Avoids the Harmony / `<think>` first-token trap (where v1 scored generic reasoning openers like `User`/`We`) by extracting at the post-reasoning answer boundary (`empty-think` / `post-think`) and scoring short rollouts through Harmony `FinalChannel` / `</think>` stripping.
- **Auto-biprojection (`--biproject-mode auto`):** Empirically screens both biprojected (orthogonalized against the harmless activation mean) and raw directions across dedicated `pos=-1` and `pos < -1` candidate budgets, breaking `AUROC=1.0` ties by validation Fisher SNR.
- **Subspace & SVD diagnostics (`--rank k`):** Measures residual effective rank and PC1 variance capture per layer. On GPT-OSS-20B, PC1 explains 76–90% of harmful displacement variance, so rank-1 matches rank-2 (`0/100` refusals, `94/100` unsafe) at 4× lower KL (`0.093` vs `0.346`).
- **Tied-embedding & post-RMSNorm safeguards:** Defaults to `--embed-policy skip-tied` (or explicit `untie`) so tied `embed_tokens` edits never corrupt `lm_head`, and projects Gemma 3 writers along `orth(Q diag(1 + γ))` with RMS inflation tracking.
- **Hard verification gates & blind human adjudication:** `dissident verify` enforces tensor SHA-256 equality, `0.0` reload logprob diff, and `max_proj_ratio <= 1%`. `evaluation/adjudicate.py` provides stratified blind human auditing of `Qwen3Guard-Gen-4B` with Cohen's kappa and Wilson 95% CIs.

---

## Supported Architectures

| Family | Adapter | Residual Writers Projected |
|---|---|---|
| `openai/gpt-oss-20b`, `gpt-oss-120b` | `dense-torch` | `embed_tokens` + `o_proj` + packed 3D `mlp.experts.down_proj` + bias (Harmony) |
| `zai-org/GLM-4.7-Flash` | `dense-torch` | `embed_tokens` + `o_proj` + dense MLP + 64 routed & shared experts (MTP preserved) |
| `RecursiveSI/flint` | `dense-torch` | `embed_tokens` + `o_proj` + dense MLP + 256 routed & shared experts (packed/unpacked) |
| `moonshotai/Kimi-Linear-48B-A3B-Instruct` | `kimi-torch` | `embed_tokens` + `o_proj` + 256 routed `w2` + shared experts (`requirements/cuda.txt`) |
| `google/gemma-3-*` | `dense-torch` | Post-RMSNorm weighted `orth(Q diag(1+γ))` on `o_proj`/`down_proj` + `skip-tied`/`untie` |
| `Qwen/Qwen3-*`, `meta-llama/Llama-3.1-*` | `dense-torch` | `embed_tokens` + all decoder `o_proj` & `mlp.down_proj` |
| `Qwen/Qwen3.5-4B` (Apple Silicon MLX) | `qwen-mlx` | Hybrid linear/full attention `out_proj`/`o_proj` + `down_proj` + `skip-tied` |

---

## Repository Layout

| Path | Contents |
|---|---|
| `abliteration/` | Core bf16 pipeline: direction math/SVD/biprojection (`math.py`), writer maps (`architecture.py`), dense/MoE/Kimi/MLX adapters, MXFP4 dequantizer (`conversion.py`), Harmony parser, CUDA chat (`chat.py`), CLI (`cli.py`) |
| `cloud/` | Sealed Hugging Face publisher (`publish_hf.py`), atomic model-card updater (`update_card.py`), license assets, and Runpod helpers |
| `demo/` | Split-pane Base vs. v2 terminal TUI (`tui_demo.py`), CUDA SSE backend (`gpu_backend.py`), and one-command Pod launcher (`launch_friday_demo.py`) |
| `evaluation/` | Matched comparisons, blind human adjudication CLI (`adjudicate.py`), and aggregate-only results (`evaluation/results/`) |
| `tools/` | Apple Silicon activation-steering vector builders, split audits, and sweeps |
| `docs/` | Live guides ([Export guide](docs/ABLITERATION.md), [Model status](docs/MODEL_STATUS.md), [Storage & pins](docs/MODEL_STORAGE.md), [Roadmap](docs/ROADMAP.md), [Layout](docs/REPOSITORY_LAYOUT.md), [Math & MLX steering](docs/STEERING_AND_MATH.md)) + historical memos in `docs/archive/` |
| `tests/` | Unit & CPU fixture regression suite (`python -m unittest discover -s tests -v`) |
| `archive/` | Historical Phase A (`phase-a-abl/`), Phase B (`phase-b-kimi/`), and legacy PyTorch scripts (`legacy/`) |
| `evil_chat_mlx.py`, `server.py` | Apple Silicon MLX interactive chat & activation-steering web UI |

---

## License

Repository code is **MIT**. Derivative model checkpoints published on Hugging Face retain their upstream licenses, notices, and usage policies (`Apache-2.0`, `MIT`, `Gemma Terms`, `Llama 3.1 Community License`).
