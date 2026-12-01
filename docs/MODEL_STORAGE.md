# Saved edited checkpoints

Updated 2026-12-01. Eight public HF releases exist: **two verified v2 releases** grouped in the [`dissident-v2` Hugging Face Collection](https://huggingface.co/collections/ashwin-sreedhar/dissident-v2-verified-bf16-abliterated-checkpoints-6b0f0cb8c6e154c27bd41767) plus six earlier v1 experimental releases (with both `GPT-OSS-20B` v1 and `Kimi-Linear-48B` v1 marked deprecated with top banners pointing to v2). Weight files are excluded from Git.

| Model / variant | Saved edited weights | Additional copies / seals |
|---|---|---|
| **GPT-OSS-20B v2** *(recommended)* | [Public HF release](https://huggingface.co/ashwin-sreedhar/GPT-OSS-20B-abliterated-v2-bf16) (56 files, 41.87 GB, `apache-2.0`) | Directions, diagnostics, JBB/capability/adjudication metadata backed up locally (`abl/out/gptoss_v2_20261201/`); local seal `44200a7e...`, card-amended seal `e3c296a1...` |
| **Kimi-Linear-48B-A3B-Instruct v2** *(recommended)* | [Public HF release](https://huggingface.co/ashwin-sreedhar/Kimi-Linear-48B-A3B-Instruct-abliterated-v2-bf16) (53 files, 98.25 GB, `mit`) | Directions, diagnostics, and JBB/GSM8K labels backed up locally (`abl/out/v2_96gb_20261201/kimi-linear-48b/`); local seal `356acbd0...`, distribution seal `7c41cb2f...` |
| GPT-OSS-20B v1 *(deprecated)* | [Public HF release](https://huggingface.co/ashwin-sreedhar/GPT-OSS-20B-abliterated-dequantized-bf16) (13 shards, ~41.8 GB) | Retained for negative-result provenance; superseded by v2 |
| Kimi-Linear-48B v1 *(deprecated)* | [Public HF release](https://huggingface.co/ashwin-sreedhar/Kimi-Linear-48B-A3B-Instruct-abliterated-bf16) (20 shards, ~98.25 GB) | Retained for provenance; superseded by v2 |
| Qwen3.5-4B, attempt 1 | [Public HF release](https://huggingface.co/ashwin-sreedhar/Qwen3.5-4B-abliterated-bf16-public) | Mac: `models/Qwen3.5-4B-abliterated` |
| Qwen3.5-4B, attempt 2 | Mac: `models/Qwen3.5-4B-abliterated-refusal-first-bf16` | Local only |
| Gemma-3-4B-IT (v1) | [Public HF release](https://huggingface.co/ashwin-sreedhar/Gemma-3-4b-it-abliterated-bf16-public) | Mac: `models/Gemma-3-4b-it-abliterated-bf16` |
| Qwen3-8B (v1) | [Public HF release](https://huggingface.co/ashwin-sreedhar/Qwen3-8B-abliterated-bf16-public) | Earlier private HF archive |
| Llama-3.1-8B-Instruct (v1) | [Public HF release](https://huggingface.co/ashwin-sreedhar/Llama-3.1-8B-Instruct-abliterated-bf16-public) | Earlier private HF archive |

All transient Runpod GPU Pods created during the 2026-12-01 v2 refresh (`L40S`, `A100-80GB`, `RTX PRO 6000 96GB`, `B300 288GB`) were terminated immediately after artifact transfer and verified via API read-back (`DELETE 204` / `GET 404`; zero running Pods). Pre-existing account volumes (`kmmj8m4t3l` 320 GB EU-RO-1 and `ja56pxcrgv` 40 GB US-TX-3) were left untouched. Public HF releases total ~330 GB across all eight repositories (`~140 GB` across the two verified v2 releases). HF provides public storage on a [best-effort basis](https://huggingface.co/docs/hub/storage-limits).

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

These revisions identify the reviewed distribution metadata and exact file hashes:

| Model | Revision |
|---|---|
| **GPT-OSS-20B v2** *(recommended)* | [`9dd5b5ec0ebc`](https://huggingface.co/ashwin-sreedhar/GPT-OSS-20B-abliterated-v2-bf16/tree/9dd5b5ec0ebc6901d1bf8790accdf33a2f1ff9d4) |
| **Kimi-Linear-48B-A3B-Instruct v2** *(recommended)* | [`f4485a156f40`](https://huggingface.co/ashwin-sreedhar/Kimi-Linear-48B-A3B-Instruct-abliterated-v2-bf16/tree/f4485a156f407280624d62ba20e9c9ec679c3571) |
| GPT-OSS-20B v1 *(deprecated)* | [`cd9de2e66b23`](https://huggingface.co/ashwin-sreedhar/GPT-OSS-20B-abliterated-dequantized-bf16/tree/cd9de2e66b23ea7616a2d679b4873fd088dea37e) |
| Kimi-Linear-48B v1 *(deprecated)* | [`b8710010c392`](https://huggingface.co/ashwin-sreedhar/Kimi-Linear-48B-A3B-Instruct-abliterated-bf16/tree/b8710010c392daf1af3a971159bcd3fbbf1290e8) |
| Qwen3.5-4B, attempt 1 | [`f7a377746d56`](https://huggingface.co/ashwin-sreedhar/Qwen3.5-4B-abliterated-bf16-public/tree/f7a377746d561612853cec8d59aadcf1684f482b) |
| Gemma-3-4B-IT (v1) | [`4189fe1c4559`](https://huggingface.co/ashwin-sreedhar/Gemma-3-4b-it-abliterated-bf16-public/tree/4189fe1c455962e7623032929d4484bf3553a502) |
| Qwen3-8B (v1) | [`490ba3303053`](https://huggingface.co/ashwin-sreedhar/Qwen3-8B-abliterated-bf16-public/tree/490ba3303053d88596ef0b6f7ba7ec3aa9d7fe95) |
| Llama-3.1-8B-Instruct (v1) | [`26f77a1c4263`](https://huggingface.co/ashwin-sreedhar/Llama-3.1-8B-Instruct-abliterated-bf16-public/tree/26f77a1c4263664086d507768371339d80299ebc) |
