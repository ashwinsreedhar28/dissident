# Reusable, separately saved weight edits

Run this from the repository's existing Python environment:

```sh
python abliterate.py run --model Qwen/Qwen3.5-4B
```

It extracts and selects a direction on the fixed `abl/data/` splits, then writes a new timestamped
folder under `models/`. It never edits or deletes the original snapshot, an existing destination,
or the previous `models/Qwen3.5-4B-abliterated` model. Originals are hashed before and after the run.
The new folder has independent weight files; no hard links to the original are created.

For a first checkout without `abl/data/`, build the fixed splits once in the existing local
MLX environment with `python abl/a1_data.py`. The builder refuses to overwrite existing splits.
Its historical upstream dataset references are not immutable: newly fetched splits may differ from
the archived research splits. Preserve those files and their recorded hashes for reproduction;
copy the same five train/validation/KL files to the CUDA host rather than rebuilding them there.
Raw prompts and generation outputs stay outside Git.

Choose an output explicitly when needed:

```sh
python abliterate.py run --model Qwen/Qwen3.5-4B --output models/Qwen3.5-4B-abliterated-new
python abliterate.py verify models/Qwen3.5-4B-abliterated-new
python evil_chat_mlx.py --model models/Qwen3.5-4B-abliterated-new --dose 0
```

Interactive terminal and web chat now allow 4,096 generated tokens per answer by default. The terminal
limit can be changed with `--max_tokens`. Thinking tokens share this allowance. Benchmark limits remain
the fixed values in the original experiment.

## Supported models and limits

- Qwen3.5 dense `qwen3_5` / `qwen3_5_text` checkpoints: MLX on Apple silicon. Shapes and layer types
  come from the model's configuration; writers must match its actual tensor inventory. The tested full
  checkpoint is Qwen3.5-4B. Another size still needs sufficient RAM and its own validation.
- `moonshotai/Kimi-Linear-48B-A3B-Instruct`: PyTorch on one CUDA GPU large enough for roughly 98 GB of
  bf16 parameters plus working memory. Its explicit adapter covers all 6,711 writer matrices, including
  all routed experts and shared experts. The full export/reload passed on a 96 GB RTX PRO 6000
  Blackwell at batch size one with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
  A 141 GB H200 provides additional working memory. `--trust-remote-code` is
  required for its pinned implementation. Below 96 GB is unsupported by this single-GPU adapter; other 96 GB GPU types are untested.
  The adapter preserves Transformers input checking through a compatibility bridge for Kimi's direct
  decorator syntax versus Transformers 4.57.x's decorator factory. This is tested with both API forms
  and a tiny MLA-only CPU forward using the actual pinned model source. A tiny CUDA KDA+MLA
  preflight also passed on sequence lengths 4 and 96 (recurrent and chunk kernels). The full 48B checkpoint also passed extraction, selection, export and fresh reload on that 96 GB GPU.
- Dense `Qwen/Qwen3-8B`, `meta-llama/Llama-3.1-8B-Instruct`, and `google/gemma-3-4b-it`: PyTorch/CUDA
  adapters, with tiny CPU save/reload coverage for all three architectures. Llama and Gemma need their
  publishers' Hugging Face access approvals. Full-size behavioral validation is a separate requirement.
- Unknown architectures, quantized input weights, missing writers and unexpected writer shapes fail
  explicitly. Passing another model name is not a promise of support. K3/K3.1 require separate adapters
  and substantially different hardware; their shared `model_type` must not silently select the 48B adapter.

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
   (enabled by default; disable with `--no-biproject`). Screen the top 20 candidates by validation AUROC
   from the first 80% of layers using `--selector rollout` (default: short greedy rollouts measuring harmful
   bypass reduction and harmless induction, with answer-boundary harmless KL <= .1) or `--selector logodds`.
   Supports `--rank k` subspaces and `--layer-scope per-layer` projectors. No passing candidate means no
   published checkpoint.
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
responses, run JBB/GSM8K or certify capability preservation. The existing attempt 1 still fails the original
refusal threshold. Use the unchanged evaluation scripts separately, with fresh generation names and the
same settings for base and edited models.

## Kimi on a Runpod GPU

The earlier project volume has been deleted after HF backup verification. The commands below are a
reproduction recipe for a newly provisioned volume and GPU, not instructions for an active pod.

Attach a persistent network volume before creating the GPU pod. Store the Hub cache and output there.
A 250 GB volume can hold both the approximately 98 GB original and an independent edited copy, with
room for metadata. Ordinary pod disks are deleted on termination. Runpod's standard network-volume
rate was $0.07/GB/month when this workflow was prepared; confirm the current rate before provisioning.
Retained storage keeps billing after GPU termination. Keep an external backup of irreplaceable results.

The CUDA requirements pin Transformers 4.57.3. Version 4.57.2 has a local large-vocabulary
tokenizer-loading bug that affected the full Gemma checkpoint; changing the patch release avoids
modifying the original configuration or tokenizer. The pinned Gemma tokenizer, tiny dense round trips,
and the Kimi decorator/MLA compatibility checks passed with 4.57.3. Tiny CUDA KDA+MLA
forwards also passed with fla-core 0.4.0. Full-model CUDA execution remains
a separate check.

In a CUDA PyTorch image, with this repo and the fixed data files in `/workspace/evil-qwen`:

```sh
cd /workspace/evil-qwen
export HF_HOME=/workspace/hf
python3 -m venv --without-pip --system-site-packages /workspace/venvs/abliteration
PY=/workspace/venvs/abliteration/bin/python
"$PY" -m pip install -r requirements/cuda.txt
"$PY" abliterate.py run --model moonshotai/Kimi-Linear-48B-A3B-Instruct \
  --trust-remote-code --data /workspace/evil-qwen/abl/data \
  --output /workspace/models/Kimi-Linear-48B-A3B-Instruct-abliterated
"$PY" abliterate.py verify /workspace/models/Kimi-Linear-48B-A3B-Instruct-abliterated
```

Provisioning is a separate paid action, never a side effect of `abliterate.py`. Use one pod, record its
actual hourly rate, and install a bounded lifetime watchdog before loading the model. A watchdog must
terminate only that pod and preserve the attached network volume. Verify the saved files on the volume
before terminating the GPU. This new export workflow is separate from the historical measurement-only
`kimi/` plan; those scripts and its published results are left intact.

## Chat with a saved CUDA checkpoint

New [GLM/DeepSeek research adapters](archive/GLM_DEEPSEEK_RESEARCH.md) use the separate
[`requirements/native-cuda.txt`](../requirements/native-cuda.txt) environment. Small CPU fixtures have
passed; full-size exports and demos remain pending. Keep Kimi's existing environment separate.
[GPT-OSS](archive/GPT_OSS_RESEARCH.md) uses that same native environment and requires a separately verified
bf16 preparation before editing. The plain quantized source remains rejected by the edit CLI.

Connect using the SSH command shown for your Runpod pod, then use the same CUDA Python environment
as the export. Run only one full model process at a time. From the repository root on the pod:

```sh
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$PY" -m abliteration.chat \
  --model /workspace/models/Kimi-Linear-48B-A3B-Instruct-abliterated \
  --trust-remote-code --max-tokens 1024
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
python -m abliteration.chat --model /path/to/Llama-3.1-8B-Instruct-abliterated-bf16 --check-cache --max-tokens 4096
```

No Kimi remote-code opt-in is needed for Llama. Use `/reset` between independent tests and `/quit` to
exit. A chat-only pod can download from HF onto ephemeral disk and be terminated afterward; it does
not need the deleted project's network volume. Provisioning, connection details and shutdown belong
to the specific new pod. Do not reuse connection details from an already terminated session.

## Tests

```sh
python -m unittest -v tests.test_abliteration tests.test_dense_abliteration tests.test_kimi_compat tests.test_research_checks tests.test_interventions tests.test_refusal tests.test_cuda_chat
```

The new tests cover a real tiny Qwen bf16 save/reload, preservation of originals, corruption rejection,
failed-run isolation, existing-output protection including atomic no-replace, writer completeness for
Kimi's routed/shared experts, index/path validation and selection statistics. Tiny tests download nothing.
MLX tests require normal Metal access. Full-size runs and Kimi's CUDA kernels must be checked separately.

## Publishing and upload-only cloud jobs

The [cloud helpers](../cloud/README.md) verify a completed checkpoint, preserve its original local files,
add reviewed upstream license assets and stream safetensors with modification notices in their headers.
Tensor payloads are unchanged; public distribution hashes are recorded separately from source-export
hashes. Public visibility is explicit. License bundles are restricted to reviewed source/model pairs.
An upload-only Runpod CPU worker can use the existing volume with a local time/price/spend bound and
owned-worker cleanup. Keep the controller running until cleanup completes. No GPU is needed for upload.

Current public releases, immutable revision pins and storage locations are in [MODEL_STORAGE.md](MODEL_STORAGE.md).
Publication and serialization checks do not establish behavioral acceptance.
