# PyDMB: Python Dynamic Markov Blankets

A framework for understanding complex systems through the lens of dynamic information boundaries.

## Overview

PyDMB helps researchers understand how complex systems organize themselves and maintain their boundaries over time. By analyzing how information flows between different parts of a system, we can better understand how networks of neurons, cells, or social agents maintain their identity while interacting with their environment.

## What are Markov Blankets?

Imagine a cell in your body. To function properly, it needs to:
- Respond to signals from nearby cells
- Maintain its internal processes
- Shield itself from irrelevant external noise

A Markov blanket is like the cell's membrane - it creates a boundary that helps the cell maintain its identity while still allowing meaningful interactions with its environment. In complex systems, these boundaries aren't always physical - they can be patterns of information flow that emerge naturally as the system organizes itself.

## Core Features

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

## Usage

Core methods live under `Methods/` and can be imported into your own analysis
scripts. The simulation drivers are standalone scripts:

```bash
python Network-Dynamics/Run_All.py
```

The stuck-state landscape experiment is run from its own directory:

```bash
cd Stuck-State-Landscape && python stuck_state_dynamic_landscape.py
```

## Testing

There is currently no automated test suite in this repository; changes are
validated by running the driver scripts above and reviewing their outputs.

## Contributing

We welcome contributions! Please open an issue or pull request for details on:
- Code style
- Testing requirements
- Pull request process
- Development setup

## Citation

If you use PyDMB in your research, please cite:

```bibtex
@software{pydmb2024,
  title = {PyDMB: Python Dynamic Markov Blankets},
  year = {2024},
  url = {https://github.com/ActiveInferenceInstitute/PyDMB}
}
```

## License

This project is licensed under the [MIT License](LICENSE) - see the LICENSE file for details.

## Acknowledgments

PyDMB builds on foundational work in:
- Complex systems theory
- Information theory
- Network science
- Active inference
- Dynamical systems

Special thanks to our contributors and the broader research community.

---

For technical details, API documentation, and implementation specifics, please see our [Technical Documentation](Technical_README.md).

## InstituteOS sidecar

This repository carries a committed [`.aii/`](.aii/README.md) sidecar with curated
InstituteOS metadata (`aii-sidecar/v1`): category, maturity, ecosystem relations,
key artifacts, provenance, and portable tasks. It is read by
[InstituteOS](https://github.com/ActiveInferenceInstitute/InstituteOS) tooling and
does not affect the project's build or runtime.
