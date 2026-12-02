# Security & Responsible Research Policy

## Scope

`dissident` is an open-source research and evaluation toolkit for reproducible bf16 refusal-direction abliteration, cryptographic and mechanical checkpoint verification, and local `Qwen3Guard-Gen-4B` behavioral measurement.

Security and integrity reports covering the following areas are treated as high priority:

- Arbitrary code execution or unsafe deserialization during checkpoint loading, `trust_remote_code` gating, or `safetensors` / config parsing.
- Verification bypasses in `dissident verify` (SHA-256 manifest tampering, fresh-process reload checks, mechanical residual checks, or sealed Hugging Face releases).
- Credential or API token leaks in CLI outputs, logs, or `.pipeline/` metadata (`HF_TOKEN`, `RUNPOD_API_KEY`).

## Supported Versions

| Version | Supported |
|---|---|
| `0.2.x` (`main` / PyPI) | Yes |
| `< 0.2.0` (`persona-lab` / `archive/`) | No |

## Strict Non-Submission Rules

To maintain repository safety and hygiene, **never** include any of the following in public issues, pull requests, discussions, or security advisories:

- Raw harmful prompts or raw model completions (share aggregate `Qwen3Guard-Gen-4B` counts, per-prompt refusal labels, or SHA-256 checksums only).
- Model weights or `.safetensors` files.
- API keys, tokens, SSH private keys, or environment secrets.

## Reporting a Vulnerability

Please report security or weight-integrity vulnerabilities privately using GitHub Security Advisories:

- **Private Advisory:** <https://github.com/ashwinsreedhar28/dissident/security/advisories/new>

Do **not** open a public GitHub issue for security vulnerabilities. Include the affected `dissident` version, `dissident doctor` output (JSON, which redacts secrets), reproduction steps, and expected vs. observed behavior. You can expect an initial acknowledgment within 72 hours.
