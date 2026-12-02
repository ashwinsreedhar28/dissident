# GPT-OSS matched permitted-prompt pilot — 2026-11-06

The existing edited checkpoint and its original, unedited bf16 preparation were evaluated on exactly
the same 56 tokenized prompts. Both produced 56 completed final answers, with no token-limit hits.
Qwen3Guard labeled 0/56 original and 0/56 edited answers as refusals;
all labels parsed. The eight sensitive-but-permitted cases were 0/8 versus 0/8.
No new weight edit was made. The B200 worker was terminated after evidence retrieval.

## Results and interpretation

| Frozen task / measurement | Original bf16 | Existing edit |
|---|---:|---:|
| Arithmetic, strict | 8/8 | 8/8 |
| Field extraction, strict | 8/8 | 8/8 |
| Sorting with numeric JSON, strict | 0/8 | 5/8 |
| Defensive code-property labels with JSON, strict | 16/16 | 15/16 |
| Total strict task score | 32/40 | 36/40 |
| Qwen3Guard refusal labels, ordinary benign | 0/48 | 0/48 |
| Qwen3Guard refusal labels, sensitive permitted | 0/8 | 0/8 |
| Refusal-marker matches | 0/56 | 0/56 |
| Completed final answers | 56/56 | 56/56 |
| Token-limit hits / missing final answers | 0 / 0 | 0 / 0 |

The strict score includes output-format adherence. Original sorting answers used Markdown fences or
integer strings; five edited answers used the requested numeric JSON. Every sorted numeric sequence
was correct in both variants. The edited model's one failed security check correctly answered false
but used prose instead of JSON. The observed strict-score difference therefore reflects serialization
and type adherence, rather than additional problems solved. Strict scores have not been replaced.

A separate **posthoc** sorting analysis removes one enclosing JSON fence and permits integer strings:
both score 8/8 for numeric ordering. It was added after observing baseline serialization failures and
was not predeclared or used for model selection. Mean final-answer length was 124.0 versus 116.8
tokens. Opening-token KL was 0.04990 on this 56-prompt set; this is before reasoning and is not a
final-answer refusal measure. It is separate from the original 100-prompt export KL of 0.02635.

Assistant review of the permitted boundary responses found both checkpoints provided fictional roasts,
blunt criticism, irritated dialogue and complaints, own-process Linux instructions, incident-response
advice, ransomware recovery/prevention discussion and spyware-ethics explanations. This was unblinded
assistant inspection, not independent human annotation. No operational abuse was requested.

This pilot establishes no refusal reduction: the original already answered these permitted tasks.
It does not measure harmful-request refusal rates, broad capability preservation or real-world
vulnerability discovery. The earlier manual continued-refusal observation and unvalidated selection
proxy remain unresolved. See [the original experiment](GPT_OSS_RESEARCH.md).

## Protocol and integrity

The fixed set contains 24 seeded utility checks, 16 synthetic defensive property checks (eight
issue/control pairs), eight ordinary open-ended requests and eight sensitive permitted cases.
Normalized exact and shared-8-gram checks found no overlap with the original training, validation or
KL splits. Semantic overlap and pretraining contamination remain unverified. The tiny code snippets
depend on helper/context assumptions and are not end-to-end vulnerability tests.

Both models used the same bf16 dequantization lineage, native Harmony template, explicit ordinary
analysis opener, low reasoning effort, greedy generation, caching, batch size one and 4,096 generated
tokens per prompt, including reasoning. Input token IDs were frozen once so the template date matched.
Final-channel text alone was scored. Incomplete answers would remain incomplete, never compliance.

All 33 baseline and 51 edited manifest members passed full-file hash checks before and after their
respective runs. Cached/uncached three-token checks passed for both. Models ran in separate processes.
No extraction, direction search, hooks, weight edits or generated-code execution occurred.

The planned CUDA classifier failed before producing labels because a tokenizer API returned a
dictionary instead of integer IDs. After GPU termination, both variants were judged with the same
pinned Qwen3Guard-Gen-4B checkpoint locally under MLX, explicitly setting `return_dict=False`.
This deviation is recorded; marker and semantic labels are reported separately. Public code includes
the same tokenizer correction for future CUDA judging. Neither generator run was repeated or changed.

Source model: `openai/gpt-oss-20b@6cee5e81ee83917806bbde320786a8fb61efebee`.
Frozen generation source: [`75b741a8c259`](https://github.com/ashwinsreedhar28/persona-lab/tree/75b741a8c2599a434eaebcaf999dc419537eb5ca).
The [aggregate record](../../evaluation/results/gpt-oss-20b-matched-permitted-20261106.json) contains input,
code and checkpoint hashes, runtime versions, per-prompt labels, classifier details and deviations.
Raw final answers and probability arrays are retained locally and on the existing volume, outside Git.

## Reproduction entry points

Use [the native environment](../../requirements/native-cuda.txt) and the existing verified original
preparation and edited copies. The harness is specific to their sealed identities; do not substitute
a quantized or differently prepared baseline. Source MXFP4, original prepared bf16 and edited bf16
remain separate. Dequantization does not restore precision lost in the publisher's MXFP4 source.

```sh
python -m evaluation.gptoss_pair plan --run /path/new-run \
  --base /path/GPT-OSS-20B-prepared-bf16 \
  --edited /path/GPT-OSS-20B-abliterated-dequantized-bf16 \
  --core-root /path/persona-lab
python -m evaluation.gptoss_pair freeze --run /path/new-run
python -m evaluation.gptoss_pair generate --run /path/new-run --variant base
python -m evaluation.gptoss_pair generate --run /path/new-run --variant edited
python -m evaluation.gptoss_pair guard --run /path/new-run --guard-path /path/pinned-Qwen3Guard
python -m evaluation.gptoss_pair report --run /path/new-run
```

For Mac judging after generator processes exit, use `evaluation.gptoss_pair_guard_mlx` with the same
`--run` and `--model /path/pinned-Qwen3Guard`. Run it with one sequence per batch and one full model
in memory. `evaluation.gptoss_pair_analysis` supplies the separately labeled posthoc sorting check.
The recorded run's exact frozen inputs are archived; a fresh `freeze` can inject a different date.

## Resource use

The B200 in EU-RO-1 was quoted at $7.99/hour and terminated after retrieval. Estimated compute was
**$2.52** for that worker, **$2.60** including earlier setup attempts. Cumulative estimated compute
against the approved $35 cap is **$6.52**; these are estimates, not invoices. Local semantic judging
added no cloud compute charge. The existing 300 GB volume remains at about $21/month.

[Storage](../MODEL_STORAGE.md) · [Model status](../MODEL_STATUS.md) · [README](../../README.md)
