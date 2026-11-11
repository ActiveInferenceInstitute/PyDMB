# Agent guide — PyDMB

Python framework for understanding complex systems through dynamic information boundaries, with boundary detection, dynamic analysis, and information-flow tools.

## Working notes

- Repository: `ActiveInferenceInstitute/PyDMB` (default branch `main`).
- InstituteOS classification: category `research-software`, maturity `wip`, status `active`.
- License: `MIT`.
- Keep private content in private repositories; never commit credentials,
  personal data, or unverified claims.
- Read [`README.md`](README.md) first, then the nearest nested `AGENTS.md`.
- Prefer small, verified changes; run the declared tasks before handing work back.

## Layout

- `Methods/` — importable core modules (`analysis/`, `information_theory/`,
  `visualization/`, and the markov blanket, MI, network, perturbation, and
  selectability modules).
- `Network-Dynamics/` — standalone simulation and analysis driver scripts.
- `Stuck-State-Landscape/` — stuck-state landscape experiments.

## Tasks

| Task | Command | Working directory |
| --- | --- | --- |
| `install` | `pip install -r requirements.txt` | `.` |
| `install-dev` | `pip install -r requirements-dev.txt` | `.` |
| `run-drivers` | `python Network-Dynamics/Run_All.py` | `.` |
| `inventory` | `git ls-files` | `.` |

There is no automated test suite in this repository; validate changes by running
the driver scripts and reviewing their outputs.

## InstituteOS sidecar

This repository carries a committed [`.aii/`](.aii/README.md) sidecar with curated
InstituteOS metadata (`aii-sidecar/v1`): category, maturity, ecosystem relations,
key artifacts, provenance, and portable tasks. It is read by
[InstituteOS](https://github.com/ActiveInferenceInstitute/InstituteOS) tooling and
does not affect the project's build or runtime. Regenerating the sidecar docs
rewrites only `.aii/README.md`, `.aii/AGENTS.md`, `.aii/docs/README.md`,
`.aii/docs/AGENTS.md`, and `.aii/docs/INTEGRATION.md`.
