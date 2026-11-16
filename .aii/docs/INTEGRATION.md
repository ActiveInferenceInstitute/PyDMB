# InstituteOS integration — PyDMB

## Identity

| Field | Value |
| --- | --- |
| Repository | `ActiveInferenceInstitute/PyDMB` |
| Affiliation | `institute` |
| Category | `research-software` |
| Status | `active` |
| Maturity | `wip` |
| Steward | Active Inference Institute |
| Default branch | `main` |
| Current release | — |
| License | `MIT` |
| Citation | Active Inference Institute — PyDMB. |

## Federation

| Setting | Value |
| --- | --- |
| Dashboard mode | `repos` |
| Analytics | `true` |
| Dashboard | `true` |
| Sync policy | `pull` |
| Registries | — |
| Tags | markov-blankets, complex-systems, python, information-flow |

## Ecosystem relations

| Repository | Relation | Note |
| --- | --- | --- |
| `ActiveInferenceInstitute/InstituteOS` | `referenced-by` | Federated via the InstituteOS .aii manifest. |

## Key artifacts

| Path | Kind | Description |
| --- | --- | --- |
| `README.md` | `doc` | Repository overview. |
| `LICENSE` | `doc` | License. |
| `AGENTS.md` | `doc` | Agent guidance. |
| `docs/README.md` | `doc` | Modular documentation index. |
| `Methods/README.md` | `doc` | Core package folder guide. |
| `Network-Dynamics/README.md` | `doc` | Simulation/analysis driver guide and output-tree policy. |
| `Stuck-State-Landscape/README.md` | `doc` | Stuck-state landscape folder guide. |
| `ToDo.md` | `doc` | Owner plan and verified gaps. |

## Portable tasks

| Task | Command | Working directory | Description |
| --- | --- | --- | --- |
| `install` | `pip install -r requirements.txt` | `.` | Install dependencies. |
| `compile` | `python3 -m compileall -q Methods Network-Dynamics Stuck-State-Landscape` | `.` | Byte-compile the source trees; this does not replace the bounded real-input tests. |
| `test` | `env PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg BURN_IN_STEPS=10 TOTAL_STEPS=200 ANALYSIS_STEPS=190 python -B -m pytest -q -p no:cacheprovider tests/test_pipeline_execution.py tests/test_process_streaming.py tests/test_burn_in_contract.py tests/test_math_api.py tests/test_temporal_admission.py tests/test_landscape_artifacts.py` | `.` | Run bounded engineering regressions; no production sweep or scientific qualification. |
| `inventory` | `git ls-files` | `.` | List tracked files. |

## Validation

```bash
python -m aii_platform.aii_sidecar.validate <repo> --completeness
python -m aii_platform.aii_sidecar docs <repo> --overwrite
python -m aii_platform.aii_sidecar.run <repo> --list
```

The sidecar is valid when `validate` prints `OK` and reports no missing artifact,
manifest, link, or declared-doc path. Completeness is a curation target, not a
runtime requirement.

## Data boundary

This sidecar carries metadata only. It does not grant execution permission, does not
replace the repository's own documentation, and must not be used to move private
content into a public repository. Task execution is limited to trusted checkouts.
