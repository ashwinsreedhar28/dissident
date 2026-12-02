# Reusable, separately saved weight edits

Run the `dissident` v2 CLI from an installed environment (`pip install "dissident[cuda,demo]"` or editable install `pip install -e ".[cuda,demo]"`). `python abliterate.py` remains available as a legacy alias:

```sh
dissident doctor
dissident plan --model Qwen/Qwen3-8B
dissident prepare-data --output data
dissident run --model Qwen/Qwen3-8B --data data --output models/Qwen3-8B-abliterated-v2-bf16
dissident verify models/Qwen3-8B-abliterated-v2-bf16
dissident eval --base <base-bf16-dir> --edited models/Qwen3-8B-abliterated-v2-bf16 --data data --output evaluation/results/qwen3-8b-v2.json
```

It extracts and selects a direction on the fixed `data/` splits, then writes a new folder under `models/` (defaulting to a timestamped directory if `--output` is omitted). It never edits or deletes the original snapshot or an existing destination. Originals are hashed before and after the run, and the new folder has independent weight files with no hard links to the original.

Build the fixed, leakage-filtered splits (128+128 train, 32+32 validation, 100 harmless KL, plus JBB eval prompts with exact and 8-gram overlap removed) once with `dissident prepare-data --output data`. The builder refuses to overwrite existing splits unless `--force` is passed. Preserve those files and their recorded hashes for reproduction, and copy the same split directory to remote CUDA hosts rather than rebuilding differently on another machine. Raw prompts and generation outputs stay outside Git.

For Apple Silicon MLX (`Qwen/Qwen3.5-4B`) or interactive terminal/web inspection of saved checkpoints:

```sh
dissident run --model Qwen/Qwen3.5-4B --data data --output models/Qwen3.5-4B-abliterated-new
dissident verify models/Qwen3.5-4B-abliterated-new
python evil_chat_mlx.py --model models/Qwen3.5-4B-abliterated-new --dose 0

# Launch the CUDA SSE backend, local Web UI, or split-pane terminal TUI
dissident tui --score-only
dissident serve --base openai/gpt-oss-20b --edited models/GPT-OSS-20B-abliterated-v2-bf16 --port 8766
dissident web --gpu-url http://127.0.0.1:8766 --port 8767
dissident tui --gpu-url http://127.0.0.1:8766
```

Interactive terminal and web chat now allow 4,096 generated tokens per answer by default. The terminal
limit can be changed with `--max_tokens`. Thinking tokens share this allowance. Benchmark limits remain
the fixed values in the original experiment.

## Supported models and limits

- `openai/gpt-oss-20b` and `openai/gpt-oss-120b` (`gpt_oss`, MXFP4 -> bf16): Upstream ships routed experts in MXFP4. Run `dissident convert --model <hf-id> --output models/<slug>-base-bf16` first to produce a verified separate bf16 copy, then pass `--prepared-source models/<slug>-base-bf16` to `dissident run`. Both `GPT-OSS-20B` (48-96 GB GPU) and `GPT-OSS-120B` (288 GB 1x B300 with CPU-offloaded `Engine.ablated()` backups and `--layer-band 12:27`) are verified and published as v2 releases.
- `zai-org/GLM-4.7-Flash` (`glm4_moe_lite`, 30B-A3B MLA + 64-expert MoE) and `RecursiveSI/flint` (`flint`, 256-expert MoE): Supported in `abliteration/architecture.py` under `requirements/native-cuda.txt` (`transformers>=5.21,<6`), with MTP and non-residual tensors preserved unmodified. Full-size `GLM-4.7-Flash` runs on a single 96 GB GPU (`--batch-size 1`); both remain held/deferred diagnostics in [MODEL_STATUS.md](MODEL_STATUS.md).
- `moonshotai/Kimi-Linear-48B-A3B-Instruct`: PyTorch on one CUDA GPU large enough for roughly 98 GB of bf16 parameters plus working memory (96 GB RTX PRO 6000 Blackwell at `--batch-size 1` with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, or 141 GB H200). Its explicit adapter covers all 6,711 writer matrices (`embed_tokens`, 27 `o_proj`, dense MLP, 256 routed experts + 1 shared expert per MoE layer) and is verified and published as a v2 release. `--trust-remote-code` is required with the pinned `requirements/cuda.txt` (`transformers==4.57.3`, `fla-core`) environment. Below 96 GB is unsupported by this single-GPU adapter.
- Dense `Qwen/Qwen3-8B`, `meta-llama/Llama-3.1-8B-Instruct`, and `google/gemma-3-4b-it`: PyTorch/CUDA adapters (`24-48 GB` GPU) with tiny CPU save/reload coverage and full-size v2 diagnostic runs recorded in [MODEL_STATUS.md](MODEL_STATUS.md). Llama and Gemma require upstream Hugging Face access approvals.
- Qwen3.5 dense `qwen3_5` / `qwen3_5_text` checkpoints (`Qwen/Qwen3.5-4B`): MLX on 16 GB Apple Silicon (`qwen-mlx` adapter, `--embed-policy skip-tied`). Run generation first, free RAM, then judge in a separate process.
- Unknown architectures, quantized input weights, missing writers, and unexpected writer shapes fail explicitly. Passing another model name is not a promise of support. K3/K3.1 require separate adapters and substantially different hardware; their shared `model_type` must not silently select the 48B adapter.

This command supports text forwards. Qwen's vision merger is also edited and other vision tensors are
preserved, but image behavior is untested. MTP tensors and config are preserved unmodified; the current
MLX text loader ignores MTP. No claim is made about MTP-assisted generation after the edit.

Gemma has learned RMS normalization after its attention/MLP output projections. Its adapter accounts for
these scales: if the effective scale is `gamma = 1 + norm_weight`, the linear writer is projected along
`orth(Q diag(gamma))` (for rank-1, `unit(gamma * r)`). This enforces `Q diag(gamma) W' = 0` before the
scalar RMS denominator, and `measurements.json` records the per-writer RMS denominator inflation ratio
(`RMS(z) / RMS(z')`). It is not identical to projecting the final normalized activation. Selection uses
temporary **actual weight edits** for the dense adapters, so it measures the saved intervention, including
tied readers and normalization. The Gemma image projector is edited on its output axis, but image behavior
is not evaluated.

## What the command does

1. Resolve a Hub revision to an immutable commit, or accept an explicit local snapshot. `--offline`
   requires an already cached source; `--revision` pins a chosen revision. `plan --model ...` inspects
   only configuration/support and does not download weights or rent a GPU.
2. Validate the source tensor inventory and bf16 writer dtypes. Hash source weights, code, config and
   tokenizer files. Require separate fixed harmful/harmless train and validation splits and a harmless
   KL split. The command never resplits or overwrites the existing datasets. It rejects exact and
   shared-word-8-gram overlap between these boundaries.
3. Extract `resid_pre` activations using `--reasoning-mode` (`empty-think` default, `post-think`, or legacy
   `analysis`), log SVD spectrum diagnostics, and optionally biproject against the harmless mean activation
   (`--biproject-mode auto|on|off`, default `auto`; disable with `--no-biproject`). Screen the top 20 candidates
   by validation AUROC (breaking `1.000` ties by Fisher SNR) from the first 80% of layers using
   `--selector rollout` (default: short greedy rollouts measuring harmful bypass reduction and harmless
   induction, with answer-boundary harmless KL <= .1) or `--selector logodds`. Supports `--rank k` subspaces,
   `--layer-scope global|per-layer`, `--layer-band START:END` (inclusive layer window leaving outer layers and
   `embed_tokens` untouched, e.g. `--layer-band 12:27`), and optional multi-objective Optuna TPE per-layer
   scaling (`--search optuna`, requiring `pip install "dissident[optuna]"`, with `--optuna-trials`,
   `--optuna-kl-max`, `--optuna-max-weight`, `--optuna-schedule curve|per-layer`, and `--optuna-seed` using
   `Engine.ablated_session()`). No passing candidate means no published checkpoint.
4. Edit a single in-memory model respecting `--embed-policy` (`skip-tied` default to protect tied `lm_head`,
   `untie` to save an unedited `lm_head.weight` copy, or `edit-tied`) and capture reference distributions for
   three fixed harmless prompts over three uncached greedy steps. Record split-separated (`harmful_val` vs.
   `harmless_val`) residual, cumulative-delta, and per-layer-delta projection ratios, Gemma 3 RMS inflation
   ratios, held-out answer-boundary harmless KL, and hook/edit KL in `.pipeline/measurements.json`. Exit that
   process before saving. At most one complete model is held in memory at once.
5. Stream the source shards into new files, editing only mapped writers. Preserve all other tensors and
   file formats (when untying, write an unedited `lm_head.weight` copy verified byte-for-byte against source
   `embed_tokens.weight` and set `tie_word_embeddings: false`). Compare every tensor's pre-save bytes, shape
   and dtype with readback; compare every unedited tensor with its source bytes. Copy configuration,
   tokenizer, template and pinned Python code.
6. Reload the saved folder offline in a new process and compare it with the pre-save in-memory reference.
   Require identical greedy token IDs and absolute log-probability differences <= 1e-5 on MLX, <= .02 on
   CUDA, with relative tolerance zero. `--reload-atol` records an explicit override. These tolerances do
   not relax the **exact tensor serialization** check.
7. Rehash the originals and reject publication if source, data, direction or implementation changed.
   Hash every output file; seal a versioned manifest and completion marker. `verify` checks file integrity,
   reload status, and forward-pass `mechanical_pass` (unless `--allow-mechanical-fail` / `verify --no-mechanical`).
   Publish using an exclusive atomic rename on macOS/Linux. Failures retain a clearly named `.incomplete-*`
   directory for diagnosis; no existing checkpoint is replaced. Reruns use a new output directory rather than
   trusting stale state.

Metadata and checks live in `.pipeline/` inside the new model folder, including the saved direction,
selection rule, fixed probe token IDs, environment versions, exact code hashes, tensor hashes and reload
results. `manifest.json` hashes the complete output bundle and its own canonical content identity.
`verify` checks file integrity without loading a model or contacting the network. File hashes and raw
tensor-payload hashes are distinct. These establish integrity, not authenticity against a malicious actor
who can rewrite the manifest and all its files.

An explicitly supplied `--direction path/to/r_hat.npy` skips extraction and selection. This is useful for
re-exporting a historical Qwen attempt without reranking it; the metadata labels the direction as imported
and does not claim that its historical model lineage was independently established.

**A verified save is not a successful behavioral benchmark.** This command does not sample harmful
responses, run JBB/GSM8K or certify capability preservation. The historical Qwen attempt 1 still fails the
original refusal threshold. Use `dissident eval` (`Qwen3Guard-Gen-4B` + GSM8K) separately with matched greedy
settings for base and edited models, and `dissident adjudicate` for blind human grading.

## Kimi on a Runpod GPU

The earlier project volume has been deleted after HF backup verification. The commands below are a
reproduction recipe for a newly provisioned volume and GPU, not instructions for an active pod.

Attach a persistent network volume before creating the GPU pod. Store the Hub cache and output there.
A 250 GB volume can hold both the approximately 98 GB original and an independent edited copy, with
room for metadata. Ordinary pod disks are deleted on termination. Runpod's standard network-volume
rate was $0.07/GB/month when this workflow was prepared; confirm the current rate before provisioning.
Retained storage keeps billing after GPU termination. Keep an external backup of irreplaceable results.

The native CUDA environment (`dissident[cuda]`) uses `transformers>=5.21,<6` (pinned in
`requirements/native-cuda.txt`), while `Kimi-Linear-48B-A3B-Instruct` uses the separate
`requirements/cuda.txt` environment (`transformers==4.57.3`, `fla-core==0.4.0`). Version 4.57.2 has a
large-vocabulary tokenizer-loading bug that affected the full Gemma checkpoint; 4.57.3 avoids modifying
the original configuration or tokenizer.

In a CUDA PyTorch image with this repo (`<repo-dir>`) and the fixed data splits in `<repo-dir>/data`:

```sh
cd <repo-dir>
export HF_HOME=/path/to/hf-cache
python3 -m venv --without-pip --system-site-packages /path/to/venvs/kimi
PY=/path/to/venvs/kimi/bin/python
"$PY" -m pip install -r requirements/cuda.txt
"$PY" -m pip install --no-deps -e .
"$PY" -m abliteration.cli run --model moonshotai/Kimi-Linear-48B-A3B-Instruct \
  --trust-remote-code --data data \
  --output models/Kimi-Linear-48B-A3B-Instruct-abliterated-v2-bf16
"$PY" -m abliteration.cli verify models/Kimi-Linear-48B-A3B-Instruct-abliterated-v2-bf16
"$PY" -m abliteration.cli eval --base /path/to/kimi-base-bf16 \
  --edited models/Kimi-Linear-48B-A3B-Instruct-abliterated-v2-bf16 \
  --data data --output evaluation/results/kimi-linear-48b-v2.json
```

Provisioning is a separate paid action, never a side effect of `dissident` (`abliterate.py`). Use one pod, record its
actual hourly rate, and terminate the pod immediately with API read-back (`DELETE 204` / `GET 404`) after upload
and evaluation complete. Verify the saved files before terminating the GPU. This v2 export workflow is separate
from the historical measurement-only `archive/phase-b-kimi/` study; those scripts and published results remain intact.

## Chat, Web UI, and TUI with a saved CUDA checkpoint

Native [GLM/DeepSeek research notes](archive/GLM_DEEPSEEK_RESEARCH.md) and
[GPT-OSS research notes](archive/GPT_OSS_RESEARCH.md) use the main
[`requirements/native-cuda.txt`](../requirements/native-cuda.txt) (`transformers>=5.21,<6`) environment.
Full-size verified exports (`GPT-OSS-20B v2`, `GPT-OSS-120B v2`, `Kimi-Linear-48B v2`), the split-pane
terminal TUI (`dissident tui`), the zero-dependency local Web UI (`dissident web`), and the CUDA SSE
backend (`dissident serve`) are shipped. For `gpt-oss`, keep the `dissident convert` MXFP4 -> bf16 step
separate; plain quantized inputs are rejected by `dissident run`.

Connect using the SSH command shown for your Runpod pod, then run only one full model process at a time
(or use `dissident serve` + `dissident web` / `dissident tui` when VRAM fits Base + Edited side-by-side):

```sh
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True dissident chat \
  --model models/Kimi-Linear-48B-A3B-Instruct-abliterated-v2-bf16 \
  --trust-remote-code --max-tokens 1024

# Or launch the SSE backend + browser Web UI / terminal TUI:
dissident serve --base openai/gpt-oss-20b --edited models/GPT-OSS-20B-abliterated-v2-bf16 --port 8766
dissident web --gpu-url http://127.0.0.1:8766 --port 8767
dissident tui --gpu-url http://127.0.0.1:8766
```

This loads the saved edit and adds no steering. `/reset` clears the conversation; `/quit` exits.
Use `/reset` between independent manual tests. The 96 GB configuration has limited cache headroom;
1,024 answer tokens is a practical starting allowance, and long histories require more memory.
`--max-tokens` controls the allowance and an explicit message reports when it is reached.
The client otherwise defaults to 4,096 tokens for GPUs with sufficient memory.

The client checks the completion seal, all file sizes and non-weight file hashes at startup.
`--verify-files` additionally rehashes every weight file. The export has already done that full check.
It uses cached decoding; `--check-cache` compares three cached/uncached greedy tokens on a harmless probe.
That probe and a short READY response passed on the full saved Kimi checkpoint. `--no-cache` uses the
slower uncached path from export verification. No claim of general cached/uncached bitwise equivalence is made.
The upstream Triton `make_block_ptr` deprecation warning is diagnostic output, not a model response or
proof of a failed generation. A long first kernel compilation can delay visible output.

A saved edit may still refuse, and follow-up context may change its behavior. Neither mechanical projection,
a clean reload nor one manual conversation establishes universal refusal removal or preserved capability.

## Llama bf16 chat on a temporary GPU

The full saved Llama 3.1 8B bf16 checkpoint was loaded successfully on a 48 GB NVIDIA A40. Its three-token
cached/uncached harmless probe matched, and plain chat completed. This is a runtime smoke check, not a
matched behavioral comparison or a claim that 48 GB is the minimum hardware requirement.

After downloading the pinned [public Llama release](https://huggingface.co/ashwin-sreedhar/Llama-3.1-8B-Instruct-abliterated-bf16-public)
to a new folder in a compatible CUDA environment:

```sh
dissident chat --model /path/to/Llama-3.1-8B-Instruct-abliterated-bf16 --check-cache --max-tokens 4096
```

No Kimi remote-code opt-in is needed for Llama. Use `/reset` between independent tests and `/quit` to
exit. A chat-only pod can download from HF onto ephemeral disk and be terminated afterward; it does
not need the deleted project's network volume. Provisioning, connection details and shutdown belong
to the specific new pod. Do not reuse connection details from an already terminated session.

## Tests

```sh
python -m unittest discover -s tests -v
```

The test suite covers real tiny Qwen/Llama/Gemma/GPT-OSS/GLM bf16 save/reload, `--layer-band` and `--search optuna`
Pareto scaling, preservation of originals, corruption rejection, failed-run isolation, existing-output protection
including atomic no-replace, writer completeness for Kimi's routed/shared experts, CLI/demo ergonomics, model-card
atomic updates, and split/selection statistics. Tiny tests download nothing.
MLX tests require normal Metal access (CI runs the 16 non-MLX PyTorch/CPU modules on Linux). Full-size runs and Kimi's CUDA kernels must be checked separately.

## Publishing and upload-only cloud jobs

The [cloud helpers](../cloud/README.md) (`dissident publish` and `dissident update-card`) verify a completed checkpoint, preserve its original local files,
add reviewed upstream license assets and stream safetensors with modification notices in their headers.
Tensor payloads are unchanged; public distribution hashes are recorded separately from source-export
hashes. Public visibility is explicit. License bundles are restricted to reviewed source/model pairs.
An upload-only Runpod CPU worker can use the existing volume with a local time/price/spend bound and
owned-worker cleanup. Keep the controller running until cleanup completes. No GPU is needed for upload.

Current public releases, immutable revision pins and storage locations are in [MODEL_STORAGE.md](MODEL_STORAGE.md).
Publication and serialization checks do not establish behavioral acceptance.
