# PyDMB: Python Dynamic Markov Blankets

A Python framework for analyzing dynamic Markov blankets in complex networks, with comprehensive analysis of information flow, dysfunction patterns, and selectability characteristics.

## Overview

PyDMB provides sophisticated tools for:
- Network dynamics simulation and visualization
- Information-theoretic analysis of node relationships
- Markov blanket identification and analysis
- Comprehensive dysfunction detection and analysis
- Multi-scale selectability analysis
- Perturbation and recovery dynamics

## Core Features

### 1. Network Dynamics
- Configurable network generation
- Dynamic state evolution simulation
- Interactive visualizations and animations
- Comprehensive network metrics

### 2. Information Analysis
- Multiple MI estimation methods (Kraskov, Gaussian)
- Temporal information flow analysis
- Transfer entropy calculations
- Information closure metrics

### 3. Markov Blanket Analysis
- Automated blanket identification
- Structural and dynamic analysis
- Information flow within blankets
- Hierarchical organization metrics

### 4. Dysfunction Analysis
- Network-level dysfunction patterns
- Blanket-specific dysfunction metrics
- Temporal evolution of dysfunction
- Multi-scale structural analysis
- Information-theoretic dysfunction measures
- Node-blanket relationship dysfunction

### 5. Selectability Analysis
- Internal selectability metrics
- Node-blanket coupling analysis
- Temporal selectivity patterns
- Hierarchical organization
- Information closure calculations
- Causal decoupling measures

### 6. Perturbation Recovery
- Network resilience testing
- Recovery dynamics analysis
- Perturbation impact assessment
- Stability metrics

## Project Structure

```
PyDMB/
├── Methods/
│   ├── analysis/
│   │   ├── core.py
│   │   └── markov_blanket.py
│   ├── information_theory/
│   │   ├── analysis.py
│   │   ├── estimators.py
│   │   ├── time_series.py
│   │   └── visualization.py
│   ├── visualization/
│   │   ├── network_viz.py
│   │   └── markov_blanket_viz.py
│   ├── dysfunction_methods.py
│   ├── selectability_methods.py
│   └── utilities.py
└── Simulation_2_Network_Dynamics/
    ├── 1_Network_Dynamics_Run.py
    ├── 2_Network_Information_Analysis.py
    ├── 3_Markov_Blanket_Analysis.py
    ├── 4_Dysfunction_Analysis.py
    ├── 5_Selectability_Analysis.py
    └── 6_Perturbation_Recovery.py
```

## Analysis Pipeline

1. **Network Dynamics** (`1_Network_Dynamics_Run.py`)
   - Network generation and simulation
   - Dynamic state evolution
   - Basic network metrics
   - Visualization generation

2. **Information Analysis** (`2_Network_Information_Analysis.py`)
   - MI calculation using multiple estimators
   - Temporal information flow analysis
   - Network-wide information patterns
   - Method comparison and validation

3. **Markov Blanket Analysis** (`3_Markov_Blanket_Analysis.py`)
   - Blanket identification
   - Structure and dynamics analysis
   - Information flow patterns
   - Blanket relationship mapping

4. **Dysfunction Analysis** (`4_Dysfunction_Analysis.py`)
   - Network-level dysfunction metrics
   - Blanket-specific dysfunction patterns
   - Temporal dysfunction evolution
   - Information-theoretic dysfunction measures
   - Node-blanket relationship analysis
   - Structural dysfunction assessment

5. **Selectability Analysis** (`5_Selectability_Analysis.py`)
   - Internal selectability metrics
   - Node-blanket coupling analysis
   - Temporal selectivity patterns
   - Hierarchical organization
   - Information closure
   - Causal decoupling

6. **Perturbation Recovery** (`6_Perturbation_Recovery.py`)
   - Network perturbation testing
   - Recovery dynamics analysis
   - Stability assessment
   - Resilience metrics

## Installation

```bash
git clone https://github.com/yourusername/PyDMB.git
cd PyDMB
pip install -r requirements.txt
```

## Usage

Run the complete analysis pipeline:
```bash
python Simulation_2_Network_Dynamics/Run_All.py
```

Or run individual analyses:
```bash
python Simulation_2_Network_Dynamics/4_Dysfunction_Analysis.py
python Simulation_2_Network_Dynamics/5_Selectability_Analysis.py
```

## Output Structure

```
Simulation_2_Network_Dynamics/
└── Outputs/
    ├── simulation_outputs/
    │   └── simulation_results_*.json
    └── analysis_outputs/
        ├── network_dynamics/
        ├── information_analysis/
        ├── markov_blankets/
        ├── dysfunction_analysis/
        │   ├── network/
        │   ├── blankets/
        │   ├── temporal/
        │   └── structural/
        ├── selectability_analysis/
        │   ├── internal/
        │   ├── relationships/
        │   ├── temporal/
        │   └── hierarchical/
        └── perturbation_recovery/
```

## Dependencies

- NumPy
- NetworkX
- Matplotlib
- SciPy
- Pandas
- Seaborn
- tqdm

## Contributing

Contributions are welcome! Please read our contributing guidelines and submit pull requests.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

```bibtex
@software{PyDMB2024,
  author = {Your Name},
  title = {PyDMB: Python Dynamic Markov Blankets},
  year = {2024},
  url = {https://github.com/yourusername/PyDMB}
}
```
