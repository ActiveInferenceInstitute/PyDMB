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
| [`installation.md`](installation.md) | Runtime and development dependencies and how to install them. |
| [`configuration.md`](configuration.md) | Environment variables and the configuration dataclasses. |
| [`testing.md`](testing.md) | Bounded real-input engineering tests and the limits of their coverage. |

## Folder guides

- [`../Methods/README.md`](../Methods/README.md) — the importable core package.
- [`../Network-Dynamics/README.md`](../Network-Dynamics/README.md) — the six
  simulation/analysis drivers and their historical `Outputs/` trees (analysis outputs
  restored from GitHub releases by `scripts/fetch_release_assets.sh`).
- [`../Stuck-State-Landscape/README.md`](../Stuck-State-Landscape/README.md) —
  the standalone stuck-state landscape experiments.

## Related documents

- [`../README.md`](../README.md) — repository overview and quick start.
- [`../Technical_README.md`](../Technical_README.md) — older scientific and
  pipeline notes. This `docs/` tree describes current execution behavior.
- [`../AGENTS.md`](../AGENTS.md) — agent guidance and declared tasks.
- [`../ToDo.md`](../ToDo.md) — owner/implementation plan and verified gaps.

## Institute skill supplements

[Portable skill supplement](../institute-skills/README.md) lists the selected procedures, their public source, and receipt.
