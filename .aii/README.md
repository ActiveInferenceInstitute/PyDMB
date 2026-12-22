# .aii — InstituteOS sidecar

This folder is the committed InstituteOS sidecar for **`ActiveInferenceInstitute/PyDMB`**.
It records curated institutional metadata that the GitHub
API cannot provide — identity, category, maturity, ecosystem relations, key artifacts,
provenance, and portable tasks — so InstituteOS can federate a unified view across
Institute repositories without touching this project's own content. The schema is
`aii-sidecar/v1`.

## Contents

| File | Purpose |
| --- | --- |
| [`config.yaml`](config.yaml) | Machine-readable metadata; the single source of truth. |
| [`readiness.json`](readiness.json) | Declared tier, baseline commit, and waivers for the AII readiness standard. |
| [`docs/`](docs/README.md) | Sidecar documents: the [`README.md`](docs/README.md) · [`AGENTS.md`](docs/AGENTS.md) folder guides, and [`INTEGRATION.md`](docs/INTEGRATION.md) — how this repository is federated, validated, and operated through InstituteOS. |
| [`README.md`](README.md) · [`AGENTS.md`](AGENTS.md) | Human and agent guidance for this folder. |

## Repository profile

| Field | Value |
| --- | --- |
| Repository | `ActiveInferenceInstitute/PyDMB` |
| Category | `research-software` |
| Status | `active` |
| Maturity | `wip` |
| License | `MIT` |
| Default branch | `main` |
| Homepage | — |
| Tags | `markov-blankets`, `complex-systems`, `python`, `information-flow` |

## Capabilities

- documentation
- python-scripts
- research

## Portable tasks

| Task | Command | Working directory | Description |
| --- | --- | --- | --- |
| `install` | `pip install -r requirements.txt` | `.` | Install dependencies. |
| `compile` | `python3 -m compileall -q Methods Network-Dynamics Stuck-State-Landscape` | `.` | Byte-compile the source trees; this does not replace the bounded real-input tests. |
| `test` | `env PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg BURN_IN_STEPS=10 TOTAL_STEPS=200 ANALYSIS_STEPS=190 python -B -m pytest -q -p no:cacheprovider tests/test_pipeline_execution.py tests/test_process_streaming.py tests/test_burn_in_contract.py tests/test_math_api.py tests/test_temporal_admission.py tests/test_landscape_artifacts.py` | `.` | Run bounded engineering regressions; no production sweep or scientific qualification. |
| `inventory` | `git ls-files` | `.` | List tracked files. |

## Links

- **github:** <https://github.com/ActiveInferenceInstitute/PyDMB>
- **website:** <https://www.activeinference.org>

## Validate

The authoritative validator ships in the private `aii-platform` kernel:

```bash
python -m aii_platform.aii_sidecar.validate <repo> --completeness
python -m aii_platform.aii_sidecar docs <repo> --overwrite
python -m aii_platform.aii_sidecar.run <repo> --list
```

If the private environment is unavailable, review `config.yaml` as plain YAML and
check that every declared path exists in the repository.
