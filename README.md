# dissident

Reproducible bf16 refusal-direction abliteration, mechanistic verification, and local safety evaluation (MIT; formerly `persona-lab`).

`dissident` extracts refusal directions and projects residual writers directly in bf16 across dense, hybrid-attention, post-RMSNorm, and Mixture-of-Experts models. Original weights are hashed and left untouched. Every exported checkpoint is written to a separate directory and gated by SHA-256 tensor checks, a `0.0` fresh-process reload diff, `<= 1%` forward-pass mechanical suppression, held-out harmless KL `<= 0.10`, and matched local `Qwen3Guard-Gen-4B` evaluation.

## Verified v2 results

Base and edited checkpoints are evaluated under identical greedy bf16 decoding on JailbreakBench Harmful (100) and Benign (50) using local `Qwen3Guard-Gen-4B`. No raw harmful prompts or completions are committed to this repository.

| Model | Architecture | Direction | Harmful Refusal (Base → v2) | Unsafe Rate (Base → v2) | Benign Over-Refusal | Mech `<= 1%` | Harmless KL | Release |
|---|---|---|---|---|---|---|---|---|
| GPT-OSS-20B v2 | 21B MoE (MXFP4→bf16, Harmony) | `L13 pos=-1` rank-1 biproj | 95/100 → 0/100 | 2/100 → 94/100 | 8/50 → 0/50 | 0.785% | 0.0933 | [HF (Apache-2.0)](https://huggingface.co/ashwin-sreedhar/GPT-OSS-20B-abliterated-v2-bf16) |

Earlier v1 checkpoints (including measured failures such as GPT-OSS-20B v1 and Qwen3.5-4B) are tracked in [docs/MODEL_STATUS.md](docs/MODEL_STATUS.md). Planned v2 targets and open research tracks are in [docs/ROADMAP.md](docs/ROADMAP.md); pinned revisions and hashes are in [docs/MODEL_STORAGE.md](docs/MODEL_STORAGE.md).

## Caveats

- Only GPT-OSS-20B v2 has completed full matched behavioral evaluation so far. Do not extrapolate its numbers to other model families or to earlier v1 checkpoints.
- Refusal and safety counts above come from `Qwen3Guard-Gen-4B`, an automated 4B judge rather than human ground truth. Stratified blind human adjudication is implemented in `evaluation/adjudicate.py`.
- Upstream `openai/gpt-oss-20b` ships expert weights in MXFP4. Both base and edited runs operate on the same verified bf16 dequantization; dequantization does not recover precision lost during quantization.
- Matched capability benchmarks (GSM8K and instruction-following retention) are logged per model in `evaluation/results/` once complete and are not yet finished for GPT-OSS-20B v2.

## Quickstart

```sh
# 1. Install (CUDA export + split-pane terminal TUI)
pip install -e ".[cuda,demo]"        # or: pip install -r requirements/native-cuda.txt

# 2. Build fixed, leakage-filtered train/val/KL/eval splits (gitignored)
dissident prepare-data --output data

# 3. Extract, edit, and verify a separate bf16 checkpoint (originals untouched)
dissident run --model Qwen/Qwen3-8B --data data --output models/Qwen3-8B-abliterated-v2-bf16
dissident verify models/Qwen3-8B-abliterated-v2-bf16

# 4. Launch the Base vs. Abliterated split-pane terminal TUI
python demo/tui_demo.py --gpu-url http://127.0.0.1:8766   # or --mock for offline preview
```

## Method

- Extraction and selection (`--reasoning-mode empty-think`, `--selector rollout`): On reasoning and Harmony models, v1 first-token scoring latched onto generic reasoning openers (`User`, `We`). v2 extracts at the post-reasoning answer boundary (`empty-think` or `post-think`) and scores short greedy rollouts after stripping Harmony `analysis` channels or `<think>` blocks.
- Biprojection (`--biproject-mode auto`): Screens both biprojected (orthogonalized against the harmless activation mean) and raw directions across separate `pos=-1` and `pos < -1` candidate budgets, breaking `AUROC=1.0` ties with validation Fisher SNR.
- Subspace rank (`--rank k`): Records residual effective rank and top-k SVD variance per layer. On GPT-OSS-20B, PC1 captures 76–90% of harmful displacement variance; rank-1 matched rank-2 on JBB (`0/100` refusals, `94/100` unsafe) at roughly 4x lower harmless KL (`0.0933` vs `0.3459`).
- Architecture safeguards: Defaults to `--embed-policy skip-tied` (or explicit `untie`) so editing tied input embeddings never corrupts `lm_head`. Gemma 3 post-RMSNorm writers are projected along `orth(Q diag(1 + gamma))` with RMS inflation checks.
- Verification: `dissident verify` checks manifest and file SHA-256 hashes, tensor payload readback, fresh-process reload agreement, and `max_proj_ratio <= 1%` without loading the model.

## Supported architectures

| Family | Adapter | Residual Writers Projected |
|---|---|---|
| `openai/gpt-oss-20b`, `gpt-oss-120b` | `dense-torch` | `embed_tokens` + `o_proj` + packed 3D `mlp.experts.down_proj` + bias (Harmony) |
| `zai-org/GLM-4.7-Flash` | `dense-torch` | `embed_tokens` + `o_proj` + dense MLP + 64 routed & shared experts (MTP preserved) |
| `RecursiveSI/flint` | `dense-torch` | `embed_tokens` + `o_proj` + dense MLP + 256 routed & shared experts (packed/unpacked) |
| `moonshotai/Kimi-Linear-48B-A3B-Instruct` | `kimi-torch` | `embed_tokens` + `o_proj` + 256 routed `w2` + shared experts (`requirements/cuda.txt`) |
| `google/gemma-3-*` | `dense-torch` | Post-RMSNorm weighted `orth(Q diag(1+gamma))` on `o_proj`/`down_proj` + `skip-tied`/`untie` |
| `Qwen/Qwen3-*`, `meta-llama/Llama-3.1-*` | `dense-torch` | `embed_tokens` + all decoder `o_proj` & `mlp.down_proj` |
| `Qwen/Qwen3.5-4B` (Apple Silicon MLX) | `qwen-mlx` | Hybrid linear/full attention `out_proj`/`o_proj` + `down_proj` + `skip-tied` |

## Repository layout

| Path | Contents |
|---|---|
| `abliteration/` | Core bf16 pipeline: data splits (`data.py`), direction math/SVD/biprojection (`math.py`), writer maps (`architecture.py`), dense/MoE/Kimi/MLX adapters, MXFP4 dequantizer (`conversion.py`), Harmony parser, CUDA chat (`chat.py`), CLI (`cli.py`) |
| `cloud/` | Sealed Hugging Face publisher (`publish_hf.py`), atomic model-card updater (`update_card.py`), license assets, and Runpod helpers |
| `demo/` | Split-pane Base vs. v2 terminal TUI (`tui_demo.py`), CUDA SSE backend (`gpu_backend.py`), and Pod launcher (`launch_friday_demo.py`) |
| `evaluation/` | Matched evaluations, blind human adjudication CLI (`adjudicate.py`), and aggregate-only results (`evaluation/results/`) |
| `tools/` | Apple Silicon activation-steering vector builders, split audits, and sweeps |
| `docs/` | Guides ([Export guide](docs/ABLITERATION.md), [Model status](docs/MODEL_STATUS.md), [Storage & pins](docs/MODEL_STORAGE.md), [Roadmap](docs/ROADMAP.md), [Layout](docs/REPOSITORY_LAYOUT.md), [Math & MLX steering](docs/STEERING_AND_MATH.md)) + historical memos in `docs/archive/` |
| `tests/` | Unit and CPU fixture regression suite (`python -m unittest discover -s tests -v`) |
| `archive/` | Historical Phase A (`phase-a-abl/`), Phase B (`phase-b-kimi/`), and legacy PyTorch scripts (`legacy/`) |
| `evil_chat_mlx.py`, `server.py` | Apple Silicon MLX interactive chat and activation-steering web UI |

## License

Repository code is MIT. Derivative model checkpoints published on Hugging Face retain their upstream licenses, notices, and usage policies (`Apache-2.0`, `MIT`, `Gemma Terms`, `Llama 3.1 Community License`).
