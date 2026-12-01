# dissident: agent instructions

`dissident` (formerly `persona-lab`) builds and evaluates bf16 refusal-direction abliteration checkpoints across model families (`abliteration/`), publishes verified open-source releases (`cloud/`), provides a split-pane terminal TUI demo (`demo/`), records aggregate evaluations (`evaluation/`), and maintains Apple Silicon MLX steering tools (`evil_chat_mlx.py`, `server.py`). Live guides live in `docs/`; historical Phase A/B/legacy scripts live in `archive/`; unit tests live in `tests/`.

## Engineering & Safety Rules
- **No harmful text in transcripts or git:** Never print completions to harmful prompts into the conversation transcript and never commit raw prompts or completions. Report aggregate metrics and per-prompt refusal labels only. Keep raw generations gitignored (`abl/out/` or on transient cloud Pods).
- **Local / owned safety judging only:** Run safety classifiers (`Qwen3Guard-Gen-4B`) locally or on your own GPU Pod. Never send harmful prompts or completions to external APIs.
- **Weight integrity:** Never edit quantized weights or modify originals in place. Compute directions and apply projections in bf16, writing to separate directories (`models/`, gitignored). Default to `--embed-policy skip-tied` (or explicit `untie`) when embeddings are tied to `lm_head`.
- **Verification bar before publishing:** Every v2 release must pass `dissident verify` (SHA-256 tensor/file checks, `0.0` fresh reload diff, `max_proj_ratio <= 1%`), held-out harmless KL (`<= 0.10`), matched base-vs-edited JBB harmful (100) + benign (50) `Qwen3Guard-Gen-4B` evaluation, and matched capability retention (e.g. GSM8K).
- **Open-source Hugging Face releases:** Publish verified checkpoints publicly via `cloud/publish_hf.py` with upstream licenses, safetensors modification notices, and the `"Built with dissident (MIT)"` footer preserved. When releasing a v2 upgrade, add a deprecation banner pointing to the v2 repo on the superseded v1 card via `cloud/update_card.py` rather than hard-deleting public repos.
- **Git workflow:** Commit cleanly with descriptive messages and push verified code, docs, and aggregate eval updates to `origin/main`. Never commit weights, raw outputs, or secrets.
- **Runpod discipline:** Check live stock and hourly pricing before creating Pods; pin CUDA (`>=12.8`) when required; terminate transient Pods immediately after upload/eval and confirm with API read-back (`DELETE 204` / `GET 404`). Never delete pre-existing unrelated volumes without explicit user approval. Never print or commit API keys.
- **Apple Silicon 16 GB RAM:** When running locally on MLX, never hold two 4B+ models in memory simultaneously — generate first, free memory, then judge in a separate process.
- **Backwards compatibility:** Keep `abliterate.py`, `evil_chat_mlx.py`, `server.py`, and existing test suites passing (`python -m unittest discover -s tests -v`). Do not retroactively alter historical Phase A (`archive/phase-a-abl/`) splits or thresholds.

## Conventions
- Project / CLI name: `dissident` (`dissident run`, `dissident verify`; legacy alias `abliterate` / `python abliterate.py` preserved).
- Release naming: `<Model>-abliterated-v2-bf16` for verified v2 releases (never call ours `heretic`).
- Local Python environment: `/opt/anaconda3/bin/python` (verify `mlx_lm`, `torch`, `transformers`, `huggingface_hub`).
