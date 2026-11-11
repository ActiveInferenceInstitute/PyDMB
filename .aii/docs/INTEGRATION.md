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
| `compile` | `python3 -m compileall -q Methods Network-Dynamics Stuck-State-Landscape` | `.` | Byte-compile the source trees; the only offline check. |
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
