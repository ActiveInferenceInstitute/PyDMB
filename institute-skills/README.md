# Institute skill supplements

Use the portable procedures below to inspect public evidence and work with approved inputs. Start with the linked instructions and follow the prerequisites for the task. The repository's own guides govern its data and execution.

- [Author a reusable Institute skill](skills/aii-author-skill/SKILL.md)
- [Audit citation integrity](skills/aii-cogsec-citation-integrity/SKILL.md)
- [Trace a research claim to its evidence](skills/aii-trace-research-claim/SKILL.md)

## Source and verification

This package comes from [Active Inference Skills at the reviewed revision](https://github.com/ActiveInferenceInstitute/aii-active-inference-skills/tree/bf2042e70430b9ec5787559c7fca26b87d3c15aa). The selection uses explicit public skill identifiers and includes their declared prerequisites. [Bundle receipt](bundle-receipt.json) identifies the source revision and file digests. [Install manifest](skills/.aii-skills-install.json) binds each skill and reference to SHA-256. Each skill directory carries its applicable license.

To preview the same selection for Codex, run this command from the Skills checkout pinned to the source revision. Use a scratch project to compare with your existing installation. For Claude Code, substitute `claude` for `codex`.

```sh
uv run --locked aii-skills export --target codex --out PATH_TO_PROJECT --skill aii-author-skill --skill aii-cogsec-citation-integrity --skill aii-trace-research-claim --dry-run --json
```

Inspect the preview, then rerun without `--dry-run` in the chosen project. These public procedure selections carry file-integrity verification. Each use of a skill needs evidence scoped to its own source revision, inputs, and runtime.
