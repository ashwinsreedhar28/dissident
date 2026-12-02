## Summary

<!-- Describe what this PR changes and why. -->

## Related Issue

<!-- Link any related issue or discussion (e.g. Closes #123). -->

## Verification & Safety Checklist

- [ ] Ran `python -m unittest discover -s tests -v` (or the 16-module non-MLX CPU suite on Linux) and all tests pass.
- [ ] Zero raw harmful prompts or completions, model weights, or API keys/secrets committed.
- [ ] Original weights unmodified; edits computed in bf16 with `--embed-policy skip-tied` (or `untie`) preserved.
- [ ] If `skills/dissident/SKILL.md` changed, `abliteration/SKILL.md` is byte-identical (`cmp -s skills/dissident/SKILL.md abliteration/SKILL.md`).
- [ ] Updated relevant documentation (`README.md`, `docs/`, `CHANGELOG.md`, `llms.txt`) if CLI flags or layout changed.
