# PyDMB documentation

PyDMB is a Python framework for studying complex systems through dynamic
information boundaries ("Markov blankets"): detecting boundaries, tracking how
they change, measuring information flow, and flagging when a system's boundaries
break down.

The repository has two halves:

- **`Methods/`** — the importable core package (information-theoretic estimators,
  Markov-blanket detection, network simulation, dysfunction and selectability
  analysis, visualization).
- **`Network-Dynamics/`** and **`Stuck-State-Landscape/`** — standalone driver
  scripts that exercise the package and write result trees.

## Index

| Document | Contents |
| --- | --- |
| [`overview.md`](overview.md) | The concepts PyDMB implements (Markov blankets, information flow, dysfunction, selectability). |
| [`architecture.md`](architecture.md) | The `Methods/` package: subpackages and the modules that make up each area. |
| [`pipeline.md`](pipeline.md) | The `Network-Dynamics/` six-stage analysis pipeline and `Run_All.py`. |
| [`stuck-state-landscape.md`](stuck-state-landscape.md) | The standalone stuck-state landscape experiments. |
| [`installation.md`](installation.md) | Dependencies (including undeclared imports) and how to install them. |
| [`configuration.md`](configuration.md) | Environment variables and the configuration dataclasses. |
| [`testing.md`](testing.md) | The offline checks that exist (there is no test suite). |

## Folder guides

- [`../Methods/README.md`](../Methods/README.md) — the importable core package.
- [`../Network-Dynamics/README.md`](../Network-Dynamics/README.md) — the six
  simulation/analysis drivers and their generated `Outputs/` trees.
- [`../Stuck-State-Landscape/README.md`](../Stuck-State-Landscape/README.md) —
  the standalone stuck-state landscape experiments.

## Related documents

- [`../README.md`](../README.md) — repository overview and quick start.
- [`../Technical_README.md`](../Technical_README.md) — pipeline-by-pipeline
  technical notes (kept as-is; this `docs/` tree is the modular reference).
- [`../AGENTS.md`](../AGENTS.md) — agent guidance and declared tasks.
- [`../ToDo.md`](../ToDo.md) — owner/implementation plan and verified gaps.
