# PyDMB: Dysfunctional Markov Blankets Framework

## Overview
PyDMB is a Python framework for analyzing Dysfunctional Markov Blankets (DMBs) in complex adaptive systems. It implements analysis pipelines for studying dysfunction through free energy principles and information flow across networks.

## Current Implementation Status

### ✓ Core Framework
- Network simulation engine
- Multi-threaded execution
- Burn-in analysis and validation
- Comprehensive logging system
- Robust error handling

### ✓ Analysis Pipeline
1. Network dynamics simulation
2. Information flow analysis
3. Markov blanket identification
4. Dysfunction analysis
5. Perturbation studies

### ✓ Visualization Suite
- Network structure plots
- Time series analysis
- Burn-in visualization
- Selectability analysis
- Perturbation effects

### 🔄 In Development
- Advanced MI estimators
- Extended recovery metrics
- Hierarchical MB analysis
- Advanced visualization tools

### ❌ Planned Features
- GPU acceleration
- Interactive dashboards
- Advanced statistical tools
- Clinical applications

## Quick Start

### Installation
```bash
git clone https://github.com/ActiveInferenceInstitute/pydmb.git
cd pydmb
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Running Simulations

#### Complete Pipeline
```python
python Simulation_2_Network_Dynamics/Run_All.py
```

#### Individual Components
1. **Network Dynamics** (`1_Network_Dynamics_Run.py`)
   - Generates network structures
   - Simulates node dynamics
   - Handles custom burn-in periods

2. **Information Analysis** (`2_Network_Information_Analysis.py`)
   - Calculates mutual information
   - Analyzes information flow
   - Generates MI visualizations
   - Features:
     - Multiple MI estimators
     - Time-series analysis
     - Network-wide mapping

3. **Markov Blanket Analysis** (`3_Markov_Blanket_Analysis.py`)
   - Identifies Markov blankets
   - Analyzes blanket structure
   - Computes information metrics
   - Blanket components:
     - Parents (causal inputs)
     - Children (outputs)
     - Co-parents (shared influences)

4. **Dysfunction Analysis** (`4_Dysfunction_Analysis.py`)
   - Calculates dysfunction indices
   - Analyzes network patterns
   - Tracks temporal evolution
   - Metrics:
     - Node dysfunction scores
     - Network-wide patterns
     - Temporal dynamics

5. **Perturbation Recovery** (`5_Perturbation_Recovery.py`)
   - Implements perturbation studies
   - Analyzes recovery patterns
   - Measures system resilience
   - Features:
     - Topology changes
     - State perturbations
     - Recovery tracking

## Output Structure
```
project_root/
├── Simulation_2_Network_Dynamics/
│   └── Outputs/
│       ├── simulation_outputs/
│       │   └── simulation_results_{p}_{n}.json
│       ├── analysis_outputs/
│       │   ├── information_flow/
│       │   ├── markov_blankets/
│       │   ├── dysfunction/
│       │   └── perturbation/
│       └── burn_in_analysis/
```

## Key Features

### Multi-threaded Execution
- Parallel processing of simulations
- Configurable thread count
- Progress tracking
- Resource management

### Burn-in Analysis
- Automated burn-in detection
- Validation metrics
- Visualization tools

### Comprehensive Logging
- Detailed execution logs
- Error tracking
- Progress monitoring
- Performance metrics

### Error Handling
- Robust exception handling
- Graceful failure recovery
- Detailed error reporting
- Data validation

## Dependencies
- NumPy: Numerical computations
- NetworkX: Graph operations
- Matplotlib: Visualization
- SciPy: Scientific computing
- tqdm: Progress tracking
- logging: Debug information

## Contributing
See our [Contributing Guidelines](CONTRIBUTING.md) for details on:
- Code style
- Testing requirements
- Pull request process
- Development workflow

## License
[MIT License](LICENSE)

## Citation
```bibtex
@article{pydmb2024,
    title={Dysfunctional Markov Blankets: From Stuck States to Adaptive Perturbations},
    journal={x},
    year={2024},
    doi={x}
}
```
