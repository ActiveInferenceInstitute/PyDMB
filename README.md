# PyDMB: Python Dynamic Markov Blankets

A framework for understanding complex systems through the lens of dynamic information boundaries.

## Contents

- [Overview](#overview)
- [What are Markov Blankets?](#what-are-markov-blankets)
- [Core Features](#core-features)
- [Applications](#applications)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Testing](#testing)
- [Documentation](#documentation)

## Overview

PyDMB helps researchers understand how complex systems organize themselves and maintain their boundaries over time. By analyzing how information flows between different parts of a system, we can better understand how networks of neurons, cells, or social agents maintain their identity while interacting with their environment.

## What are Markov Blankets?

Imagine a cell in your body. To function properly, it needs to:
- Respond to signals from nearby cells
- Maintain its internal processes
- Shield itself from irrelevant external noise

A Markov blanket is like the cell's membrane - it creates a boundary that helps the cell maintain its identity while still allowing meaningful interactions with its environment. In complex systems, these boundaries aren't always physical - they can be patterns of information flow that emerge naturally as the system organizes itself.

## Core Features

The following describes research scope, not scientific certification. The
[bounded engineering tests](docs/testing.md) qualify execution custody, selected
matrix/temporal boundaries and seeded artifact consistency. Estimator mathematics,
partition/direction semantics, recovery, intervention and aggregation contracts
remain open; explicit unsupported APIs are not completed capabilities.

1. **Boundary Detection**: Identify natural boundaries in complex systems
   - Information-theoretic measures
   - Graph-theoretic algorithms
   - Dynamic coupling analysis
   - Multi-scale detection

2. **Dynamic Analysis**: Track how these boundaries change over time
   - Temporal stability analysis
   - Evolution tracking
   - State transition analysis
   - Perturbation response

3. **Information Flow**: Measure how information moves within and between boundaries
   - Transfer entropy calculation
   - Mutual information networks
   - Causal network inference
   - Information decomposition

4. **Dysfunction Analysis**: Detect when boundaries start to break down
   - Dysfunction indices
   - Recovery metrics
   - Stability assessment
   - Perturbation recovery

5. **Visualization**: See how systems organize themselves and evolve
   - Network structure visualization
   - Dynamic evolution plots
   - Information flow diagrams
   - Selectability landscapes

## Applications

### Neuroscience
- Map functional boundaries in brain networks
- Study information integration in consciousness
- Analyze neural development and plasticity

### Systems Biology
- Study cellular organization
- Analyze protein interaction networks
- Investigate developmental processes

### Social Networks
- Examine community formation
- Track information spread
- Analyze organizational structures

### Complex Systems
- Study emergence of organization
- Investigate self-maintaining systems
- Research collective behaviors

## Project Structure

```
PyDMB/
├── Methods/                    # Core implementation
│   ├── analysis/              # Analysis utilities
│   ├── information_theory/    # Information metrics
│   ├── visualization/         # Plotting utilities
│   ├── network_metrics.py     # Network metrics
│   └── markov_blanket_methods.py  # Markov blanket estimation
├── Network-Dynamics/          # Network simulation drivers
├── Stuck-State-Landscape/     # Stuck-state landscape experiments
├── requirements.txt           # Production dependencies
└── requirements-dev.txt       # Development dependencies
```

## Installation

Install the runtime dependencies:

```bash
pip install -r requirements.txt
```

For development dependencies (testing, linting, notebooks):

```bash
pip install -r requirements-dev.txt
```

See [`docs/installation.md`](docs/installation.md) for the runtime package
roles.

## Usage

Core methods live under `Methods/` and can be imported into your own analysis
scripts. The simulation drivers are standalone scripts:

```bash
python Network-Dynamics/Run_All.py --output-root /path/to/new-pipeline-output
```

Run the stuck-state landscape experiment from the repository root as well:

```bash
python Stuck-State-Landscape/stuck_state_dynamic_landscape.py --output-root /path/to/new-landscape-output
```

## Testing

Use the [focused real-input suite](docs/testing.md), not a production driver sweep,
for bounded engineering acceptance. It covers pipeline receipts and failures,
process/pipe cleanup, burn-in interfaces, matrix and temporal boundaries, and
seeded PNG/GIF trace identity. Compilation alone is not runtime proof.

Output roots must be external; runs create fresh directories and preserve the
committed examples. A successful engineering test is not scientific or release
qualification.

## Documentation

Modular documentation lives in [`docs/`](docs/README.md):

- [`docs/overview.md`](docs/overview.md) — concepts and vocabulary.
- [`docs/architecture.md`](docs/architecture.md) — `Methods/` package layout.
- [`docs/pipeline.md`](docs/pipeline.md) — the six `Network-Dynamics/` stages.
- [`docs/stuck-state-landscape.md`](docs/stuck-state-landscape.md) — the two
  landscape experiments.
- [`docs/installation.md`](docs/installation.md) — dependencies and Python version.
- [`docs/configuration.md`](docs/configuration.md) — environment variables and
  configuration dataclasses.
- [`docs/testing.md`](docs/testing.md) — offline checks and how to run the drivers.

Folder guides: [`Methods/README.md`](Methods/README.md),
[`Network-Dynamics/README.md`](Network-Dynamics/README.md), and
[`Stuck-State-Landscape/README.md`](Stuck-State-Landscape/README.md). Open work is
tracked in [`ToDo.md`](ToDo.md) (the original owner plan plus a verified-gaps
section).

## Contributing

Contribution requirements, real-input regression commands, private-evidence
handling and scientific boundaries are in [testing](docs/testing.md).
Keep owner-held dependency and scientific decisions explicit in [ToDo.md](ToDo.md).

## Citation

If you use PyDMB in your research, please cite:

```bibtex
@software{pydmb2024,
  title = {PyDMB: Python Dynamic Markov Blankets},
  year = {2024},
  url = {https://github.com/ActiveInferenceInstitute/PyDMB}
}
```

[`CITATION.cff`](CITATION.cff) holds the machine-readable record.

## License

This project is licensed under the [MIT License](LICENSE).

If you use PyDMB in a publication, please [cite it](#citation). This is a request, not a
license condition.

## Acknowledgments

PyDMB builds on foundational work in:
- Complex systems theory
- Information theory
- Network science
- Active inference
- Dynamical systems

Special thanks to our contributors and the broader research community.

---

For current execution and configuration, see the [documentation index](docs/README.md).
Earlier scientific and implementation notes are in the [technical summary](Technical_README.md).

## InstituteOS sidecar

This repository carries a committed [`.aii/`](.aii/README.md) sidecar with curated
InstituteOS metadata (`aii-sidecar/v1`): category, maturity, ecosystem relations,
key artifacts, provenance, and portable tasks. It is read by
InstituteOS tooling and does not affect the project's build or runtime.

## Institute skill supplements

[Portable skill supplement](institute-skills/README.md) provides source-pinned procedures, their prerequisites, and verification instructions.
