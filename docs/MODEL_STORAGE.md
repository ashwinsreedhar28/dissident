# Saved edited checkpoints

Updated 2026-12-02. Nine public HF releases exist: **three verified v2 releases** grouped in the [`dissident-v2` Hugging Face Collection](https://huggingface.co/collections/ashwin-sreedhar/dissident-v2-verified-bf16-abliterated-checkpoints-6b0f0cb8c6e154c27bd41767) plus six earlier v1 experimental releases (with both `GPT-OSS-20B` v1 and `Kimi-Linear-48B` v1 marked deprecated with top banners pointing to v2, and `Qwen3.5-4B` v1 resealed on `release_manifest.json`). Weight files are excluded from Git.

| Model / variant | Saved edited weights | Additional copies / seals |
|---|---|---|
| **GPT-OSS-20B v2** *(recommended)* | [Public HF release](https://huggingface.co/ashwin-sreedhar/GPT-OSS-20B-abliterated-v2-bf16) (57 files, 41.87 GB, `apache-2.0`) | Directions, diagnostics, JBB/capability/adjudication metadata backed up locally (`abl/out/gptoss_v2_20261201/`); local seal `44200a7e...`, distribution seal `31819d29...`, rev `4af83ca7a1ad`; upstream `USAGE_POLICY` (`200` B, `d6387ef7...`) added and sealed |
| **GPT-OSS-120B v2** *(recommended)* | [Public HF release](https://huggingface.co/ashwin-sreedhar/GPT-OSS-120B-abliterated-v2-bf16) (116 files, 233.70 GB, `apache-2.0`) | `L21` joint 2-dir (`final + analysis`) biproj on `--layer-band 12:27`; metadata & labels backed up locally (`abl/out/gptoss120b_v21_20261201/`); local seal `c2722d89...`, distribution seal `8167e369...`, rev `b6502d4581e6`; upstream `USAGE_POLICY` (`201` B, `fc48d386...`) included |
| **Kimi-Linear-48B-A3B-Instruct v2** *(recommended)* | [Public HF release](https://huggingface.co/ashwin-sreedhar/Kimi-Linear-48B-A3B-Instruct-abliterated-v2-bf16) (53 files, 98.25 GB, `mit`) | Directions, diagnostics, and JBB/GSM8K labels backed up locally (`abl/out/v2_96gb_20261201/kimi-linear-48b/`); local seal `356acbd0...`, distribution seal `ddfb2d41...`, rev `f365c9d4e2dd` |
| GPT-OSS-20B v1 *(deprecated)* | [Public HF release](https://huggingface.co/ashwin-sreedhar/GPT-OSS-20B-abliterated-dequantized-bf16) (56 files / 13 shards, ~41.8 GB) | Retained for negative-result provenance; superseded by v2; distribution seal `43325758...`, rev `844d49b47f8e` |
| Kimi-Linear-48B v1 *(deprecated)* | [Public HF release](https://huggingface.co/ashwin-sreedhar/Kimi-Linear-48B-A3B-Instruct-abliterated-bf16) (53 files / 20 shards, ~98.25 GB) | Retained for provenance; superseded by v2; distribution seal `e503b7d3...`, rev `f41a668e207c` |
| Qwen3.5-4B, attempt 1 | [Public HF release](https://huggingface.co/ashwin-sreedhar/Qwen3.5-4B-abliterated-bf16-public) (18 files / 2 shards) | Mac: `models/Qwen3.5-4B-abliterated`; `release_manifest.json` resealed (`d2aa3700...`), rev `8ba9a0a610eb` |
| Qwen3.5-4B, attempt 2 | Mac: `models/Qwen3.5-4B-abliterated-refusal-first-bf16` | Local only |
| Gemma-3-4B-IT (v1) | [Public HF release](https://huggingface.co/ashwin-sreedhar/Gemma-3-4b-it-abliterated-bf16-public) (37 files / 2 shards) | Mac: `models/Gemma-3-4b-it-abliterated-bf16`; distribution seal `1029eeb1...`, rev `70ddd2cd6993` |
| Qwen3-8B (v1) | [Public HF release](https://huggingface.co/ashwin-sreedhar/Qwen3-8B-abliterated-bf16-public) (34 files / 5 shards) | Earlier private HF archive; distribution seal `59dcceff...`, rev `4dbe437efb65` |
| Llama-3.1-8B-Instruct (v1) | [Public HF release](https://huggingface.co/ashwin-sreedhar/Llama-3.1-8B-Instruct-abliterated-bf16-public) (36 files / 4 shards) | Earlier private HF archive; distribution seal `8453eb83...`, rev `a3fecf384a34` |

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

These revisions identify the reviewed distribution metadata (`manifest.json` / `release_manifest.json` canonical `manifest_sha256` seal == `COMPLETE`) and exact file hashes (all 9 public cards link `github.com/ashwinsreedhar28/dissident`, `pypi.org/project/dissident/`, and the `dissident-v2` HF Collection):

| Model | Revision | Manifest & Seal (`COMPLETE`) |
|---|---|---|
| **GPT-OSS-20B v2** *(recommended)* | [`4af83ca7a1ad`](https://huggingface.co/ashwin-sreedhar/GPT-OSS-20B-abliterated-v2-bf16/tree/4af83ca7a1adf535052b2252d7a68e54c0ade0cb) | `manifest.json` `31819d291e71a4237cb7bdb46336abad4bb6b40a89ad344f21ab2634b6928e0e` |
| **GPT-OSS-120B v2** *(recommended)* | [`b6502d4581e6`](https://huggingface.co/ashwin-sreedhar/GPT-OSS-120B-abliterated-v2-bf16/tree/b6502d4581e6c7f776d79b5e55eef7470678a60b) | `manifest.json` `8167e369e9b4bf1056c4501e11eba58e3bfd5c19d8984950f925ea0baa4a3eb1` |
| **Kimi-Linear-48B-A3B-Instruct v2** *(recommended)* | [`f365c9d4e2dd`](https://huggingface.co/ashwin-sreedhar/Kimi-Linear-48B-A3B-Instruct-abliterated-v2-bf16/tree/f365c9d4e2dda92eb5679c9c502c673977e87eb2) | `manifest.json` `ddfb2d41cc0df9a3793463e05fb9bbdd06a74a9d004ae7488c40149f8fa8bc33` |
| GPT-OSS-20B v1 *(deprecated)* | [`844d49b47f8e`](https://huggingface.co/ashwin-sreedhar/GPT-OSS-20B-abliterated-dequantized-bf16/tree/844d49b47f8e50a864200080b512eea3b11379fe) | `manifest.json` `433257588eedce4e1065367a8f180a5927a2f4e8e14397e3f9a8ea7319c7cb38` |
| Kimi-Linear-48B v1 *(deprecated)* | [`f41a668e207c`](https://huggingface.co/ashwin-sreedhar/Kimi-Linear-48B-A3B-Instruct-abliterated-bf16/tree/f41a668e207c41efbdb1a6fc1658953010979044) | `manifest.json` `e503b7d3ad54ca79eb0e494d1ee391ccd8e57b77a97ac6201a74fa906e853fdc` |
| Qwen3.5-4B, attempt 1 | [`8ba9a0a610eb`](https://huggingface.co/ashwin-sreedhar/Qwen3.5-4B-abliterated-bf16-public/tree/8ba9a0a610ebbd9928f6dc533f9e4821ec93e690) | `release_manifest.json` `d2aa3700ba26c8a7bb346007301d527989f92ae6c765a85b4a2ef05943c9bd96` |
| Gemma-3-4B-IT (v1) | [`70ddd2cd6993`](https://huggingface.co/ashwin-sreedhar/Gemma-3-4b-it-abliterated-bf16-public/tree/70ddd2cd6993327c0c95492f528fce5e926d9d44) | `manifest.json` `1029eeb15b4d2d6347d1d39deda606527efc1aaedaf36ab9264988cbf1ac49ff` |
| Qwen3-8B (v1) | [`4dbe437efb65`](https://huggingface.co/ashwin-sreedhar/Qwen3-8B-abliterated-bf16-public/tree/4dbe437efb65ee727bc5c9ba585b9b22675b69aa) | `manifest.json` `59dcceff3900a2cfa0da02a6460dc808452a5dff4adca54052478036e3e5faf1` |
| Llama-3.1-8B-Instruct (v1) | [`a3fecf384a34`](https://huggingface.co/ashwin-sreedhar/Llama-3.1-8B-Instruct-abliterated-bf16-public/tree/a3fecf384a34ad8622a1c6f71df1d08368ca02f2) | `manifest.json` `8453eb83bc4edcba7dfeb9d75fae9641475d30c384b5516f29f1fd977a86ff1d` |
