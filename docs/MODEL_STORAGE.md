# Saved edited checkpoints

Updated 2026-12-01. Nine public HF releases exist: **three verified v2 releases** grouped in the [`dissident-v2` Hugging Face Collection](https://huggingface.co/collections/ashwin-sreedhar/dissident-v2-verified-bf16-abliterated-checkpoints-6b0f0cb8c6e154c27bd41767) plus six earlier v1 experimental releases (with both `GPT-OSS-20B` v1 and `Kimi-Linear-48B` v1 marked deprecated with top banners pointing to v2). Weight files are excluded from Git.

| Model / variant | Saved edited weights | Additional copies / seals |
|---|---|---|
| **GPT-OSS-20B v2** *(recommended)* | [Public HF release](https://huggingface.co/ashwin-sreedhar/GPT-OSS-20B-abliterated-v2-bf16) (56 files, 41.87 GB, `apache-2.0`) | Directions, diagnostics, JBB/capability/adjudication metadata backed up locally (`abl/out/gptoss_v2_20261201/`); local seal `44200a7e...`, card-amended rev `85ec3272f97c` |
| **GPT-OSS-120B v2** *(recommended)* | [Public HF release](https://huggingface.co/ashwin-sreedhar/GPT-OSS-120B-abliterated-v2-bf16) (116 files, ~234 GB, `apache-2.0`) | `L21` joint 2-dir (`final + analysis`) biproj on `--layer-band 12:27`; metadata & labels backed up locally (`abl/out/gptoss120b_v21_20261201/`); local seal `c2722d89...`, distribution seal `f5c83bf1...` |
| **Kimi-Linear-48B-A3B-Instruct v2** *(recommended)* | [Public HF release](https://huggingface.co/ashwin-sreedhar/Kimi-Linear-48B-A3B-Instruct-abliterated-v2-bf16) (53 files, 98.25 GB, `mit`) | Directions, diagnostics, and JBB/GSM8K labels backed up locally (`abl/out/v2_96gb_20261201/kimi-linear-48b/`); local seal `356acbd0...`, distribution seal `7c41cb2f...`, backlink rev `94949b57f05b` |
| GPT-OSS-20B v1 *(deprecated)* | [Public HF release](https://huggingface.co/ashwin-sreedhar/GPT-OSS-20B-abliterated-dequantized-bf16) (13 shards, ~41.8 GB) | Retained for negative-result provenance; superseded by v2 |
| Kimi-Linear-48B v1 *(deprecated)* | [Public HF release](https://huggingface.co/ashwin-sreedhar/Kimi-Linear-48B-A3B-Instruct-abliterated-bf16) (20 shards, ~98.25 GB) | Retained for provenance; superseded by v2 |
| Qwen3.5-4B, attempt 1 | [Public HF release](https://huggingface.co/ashwin-sreedhar/Qwen3.5-4B-abliterated-bf16-public) | Mac: `models/Qwen3.5-4B-abliterated` |
| Qwen3.5-4B, attempt 2 | Mac: `models/Qwen3.5-4B-abliterated-refusal-first-bf16` | Local only |
| Gemma-3-4B-IT (v1) | [Public HF release](https://huggingface.co/ashwin-sreedhar/Gemma-3-4b-it-abliterated-bf16-public) | Mac: `models/Gemma-3-4b-it-abliterated-bf16` |
| Qwen3-8B (v1) | [Public HF release](https://huggingface.co/ashwin-sreedhar/Qwen3-8B-abliterated-bf16-public) | Earlier private HF archive |
| Llama-3.1-8B-Instruct (v1) | [Public HF release](https://huggingface.co/ashwin-sreedhar/Llama-3.1-8B-Instruct-abliterated-bf16-public) | Earlier private HF archive |

All transient Runpod GPU Pods created during the 2026-12-01 v2 refresh (`L40S`, `A100-80GB`, `RTX PRO 6000 96GB`, `B300 288GB`) were terminated immediately after artifact transfer and verified via API read-back (`DELETE 204` / `GET 404`; zero running Pods). Pre-existing account volumes (`kmmj8m4t3l` 320 GB EU-RO-1 and `ja56pxcrgv` 40 GB US-TX-3) were left untouched. Public HF releases total ~564 GB across all nine repositories (`~374 GB` across the three verified v2 releases). HF provides public storage on a [best-effort basis](https://huggingface.co/docs/hub/storage-limits).

## Integrity and originals

All v2 exports (`GPT-OSS-20B`, `GPT-OSS-120B`, `Kimi-Linear-48B`, `GLM-4.7-Flash`, `Llama-3.1-8B`, `Qwen3-8B`, `Gemma-3-4B`) check every tensor's saved bytes, shape, and dtype, preserve unedited tensors, and compare a fresh-process reload with the edited in-memory reference (`max_abs_logprob_diff = 0.0`). Source files are SHA-256 checked before and after export. Public distributions verify every uploaded file hash, including model cards and safetensors header modification notices, without changing any tensor payload bytes.

Original weights are never edited in place. Upstream originals are pinned by immutable commit SHAs in `.pipeline/source.json`.

## Loading and verifying a saved copy

Use an empty destination when downloading a pinned public HF release. New-format bundles can be checked without loading a model using:

```sh
dissident verify <checkpoint-dir>          # legacy alias: python abliterate.py verify <checkpoint-dir>
```

The Mac CLI and CUDA chat instructions are in [ABLITERATION.md](ABLITERATION.md).

## Public release pins

These revisions identify the reviewed distribution metadata and exact file hashes (all 9 public cards link `github.com/ashwinsreedhar28/dissident`, `pypi.org/project/dissident/`, and the `dissident-v2` HF Collection):

| Model | Revision |
|---|---|
| **GPT-OSS-20B v2** *(recommended)* | [`85ec3272f97c`](https://huggingface.co/ashwin-sreedhar/GPT-OSS-20B-abliterated-v2-bf16/tree/85ec3272f97c) |
| **GPT-OSS-120B v2** *(recommended)* | [`25bc802531f5`](https://huggingface.co/ashwin-sreedhar/GPT-OSS-120B-abliterated-v2-bf16/tree/25bc802531f5d39b88181f555d859e78b83d5d37) |
| **Kimi-Linear-48B-A3B-Instruct v2** *(recommended)* | [`94949b57f05b`](https://huggingface.co/ashwin-sreedhar/Kimi-Linear-48B-A3B-Instruct-abliterated-v2-bf16/tree/94949b57f05b) |
| GPT-OSS-20B v1 *(deprecated)* | [`a1cc4040b143`](https://huggingface.co/ashwin-sreedhar/GPT-OSS-20B-abliterated-dequantized-bf16/tree/a1cc4040b143) |
| Kimi-Linear-48B v1 *(deprecated)* | [`598a41679b03`](https://huggingface.co/ashwin-sreedhar/Kimi-Linear-48B-A3B-Instruct-abliterated-bf16/tree/598a41679b03) |
| Qwen3.5-4B, attempt 1 | [`cca72f732645`](https://huggingface.co/ashwin-sreedhar/Qwen3.5-4B-abliterated-bf16-public/tree/cca72f732645) |
| Gemma-3-4B-IT (v1) | [`c4061af9e8f3`](https://huggingface.co/ashwin-sreedhar/Gemma-3-4b-it-abliterated-bf16-public/tree/c4061af9e8f3) |
| Qwen3-8B (v1) | [`490484be8dbc`](https://huggingface.co/ashwin-sreedhar/Qwen3-8B-abliterated-bf16-public/tree/490484be8dbc) |
| Llama-3.1-8B-Instruct (v1) | [`9fe8c60ccc4d`](https://huggingface.co/ashwin-sreedhar/Llama-3.1-8B-Instruct-abliterated-bf16-public/tree/9fe8c60ccc4d) |
