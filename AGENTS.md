# Agent guide — PyDMB

Python framework for understanding complex systems through dynamic information boundaries, with boundary detection, dynamic analysis, and information-flow tools.

## Working notes

- Repository: `ActiveInferenceInstitute/PyDMB` (default branch `main`).
- InstituteOS classification: category `research-software`, maturity `wip`, status `active`.
- License: `MIT`.
- Keep private content in private repositories; never commit credentials,
  personal data, or unverified claims.
- Read [`README.md`](README.md) first, then the nearest nested `AGENTS.md`.
- Modular documentation lives in [`docs/`](docs/README.md); open work and verified
  defects are in [`ToDo.md`](ToDo.md).
- Prefer small, verified changes; run the declared tasks before handing work back.

## Layout

- `Methods/` — importable core modules (`analysis/`, `information_theory/`,
  `visualization/`, and the markov blanket, MI, network, perturbation, and
  selectability modules). See [`Methods/README.md`](Methods/README.md).
- `Network-Dynamics/` — standalone simulation and analysis driver scripts
  (`Run_All.py` runs the six stages in order). See
  [`Network-Dynamics/README.md`](Network-Dynamics/README.md).
- `Stuck-State-Landscape/` — stuck-state landscape experiments. See
  [`Stuck-State-Landscape/README.md`](Stuck-State-Landscape/README.md).
- `docs/` — modular documentation; start at [`docs/README.md`](docs/README.md).
- `Technical_README.md` — older per-pipeline technical notes.

## Tasks

| Task | Command | Working directory |
| --- | --- | --- |
| `install` | `pip install -r requirements.txt` | `.` |
| `install-dev` | `pip install -r requirements-dev.txt` | `.` |
| `compile` | `python3 -m compileall -q Methods Network-Dynamics Stuck-State-Landscape` | `.` |
| `run-drivers` | `python Network-Dynamics/Run_All.py --output-root /path/to/new-output-root` — explicit experiment authorization required | `.` |
| `test` | `scripts/gate.sh` — the focused engineering suite from [`docs/testing.md`](docs/testing.md) | `.` |
| `inventory` | `git ls-files` | `.` |

Use the focused real-input suite in [`docs/testing.md`](docs/testing.md), with
an explicitly selected Python environment and private directories outside the
checkout for test output and caches. Run the suite for runtime verification.
Install dependencies explicitly and use the bounded suite for engineering
verification.
Drivers require external output roots and fresh receipts; preserve the historical
`Outputs/` examples unchanged. `simulation_outputs/` is in the tree; the
`analysis_outputs/<run>/` trees live in GitHub releases `outputs-<run>`, listed by each
run's `release-manifest.tsv` and restored by `scripts/fetch_release_assets.sh`. Engineering acceptance does not settle scientific contracts.

## InstituteOS sidecar

This repository carries a committed [`.aii/`](.aii/README.md) sidecar with curated
InstituteOS metadata (`aii-sidecar/v1`): category, maturity, ecosystem relations,
key artifacts, provenance, and portable tasks. It is read by
[InstituteOS](https://github.com/ActiveInferenceInstitute/InstituteOS) tooling and
does not affect the project's build or runtime. Regenerating the sidecar docs
rewrites only `.aii/README.md`, `.aii/AGENTS.md`, `.aii/docs/README.md`,
`.aii/docs/AGENTS.md`, and `.aii/docs/INTEGRATION.md`.
