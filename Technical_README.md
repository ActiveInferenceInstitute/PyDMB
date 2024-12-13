# PyDMB: Python Dynamic Markov Blankets

A Python framework for analyzing dynamic Markov blankets in complex networks, with comprehensive analysis of information flow, dysfunction patterns, and selectability characteristics.

## Overview

PyDMB provides sophisticated tools for analyzing complex networks through the lens of dynamic Markov blankets. It combines information theory, network science, and dynamical systems approaches to provide deep insights into network behavior, organization, and dysfunction.

## Core Features

### 1. Network Dynamics
- Configurable network generation with customizable topologies
- Dynamic state evolution simulation with adjustable parameters
- Interactive visualizations and animations of network evolution
- Comprehensive network metrics including synchronization and stability measures
- Support for both discrete and continuous state dynamics

### 2. Information Analysis
- Multiple MI estimation methods (Kraskov, Gaussian)
- Temporal information flow analysis with sliding window approach
- Transfer entropy calculations for causal relationship detection
- Information closure metrics for system boundaries
- Multi-scale information decomposition

### 3. Markov Blanket Analysis
- Automated blanket identification using multiple criteria
- Structural and dynamic analysis of blanket relationships
- Information flow analysis within and between blankets
- Hierarchical organization metrics
- Temporal stability of blanket structures

#### Visualization Functions
The framework provides specialized visualization functions for Markov blanket analysis:

```python
# Structure visualization
plot_blanket_structure(
    graph: nx.Graph,          # Network structure
    node: int,                # Target node
    blanket: Dict[str, set],  # Blanket structure
    results: Dict,            # Analysis results
    output_dir: Path         # Output directory
)

# Dynamics visualization
plot_blanket_dynamics(
    node_values: np.ndarray,  # Time series data
    node: int,                # Target node
    blanket: Dict[str, set],  # Blanket structure
    filename: str            # Output file path
)

# Information flow visualization
plot_blanket_information_flow(
    node_values: np.ndarray,  # Time series data
    node: int,                # Target node
    blanket: Dict[str, set],  # Blanket structure
    metrics: Dict,           # Information metrics
    output_dir: Path         # Output directory
)
```

#### Output Structure for Markov Blanket Analysis
```
markov_blankets/
├── node_0/
│   ├── structure/
│   │   └── blanket_structure.png
│   ├── dynamics/
│   │   └── blanket_dynamics.png
│   ├── information/
│   │   ├── flow_metrics.png
│   │   └── temporal_patterns.png
│   └── metrics.json
├── node_1/
│   └── ...
└── global/
    ├── network_structure.png
    └── hierarchy_analysis.png
```

#### Metrics and Results
The analysis produces several key metrics stored in `metrics.json`:
- Information flow measures between blanket components
- Temporal stability metrics
- Structural relationship measures
- Hierarchical organization indices

### 4. Dysfunction Analysis
- Network-level dysfunction pattern detection
- Blanket-specific dysfunction metrics
- Temporal evolution of dysfunction states
- Multi-scale structural analysis
- Information-theoretic dysfunction measures
- Node-blanket relationship dysfunction quantification
- Early warning signals for system breakdown

### 5. Selectability Analysis
- Internal selectability metrics for subsystem autonomy
- Node-blanket coupling analysis
- Temporal selectivity patterns
- Hierarchical organization measures
- Information closure calculations
- Causal decoupling measures
- Stability of selective structures

### 6. Perturbation Recovery
- Network resilience testing under various perturbation types
- Recovery dynamics analysis
- Perturbation impact assessment
- Stability metrics
- Critical transition detection
- Recovery prediction models

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager
- Virtual environment (recommended)

### Basic Installation
```bash
# Clone the repository
git clone https://github.com/ActiveInferenceInstitute/pydmb.git
cd pydmb

# Create and activate virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Development Installation
```bash
# Install additional development dependencies
pip install -r requirements-dev.txt

# Install pre-commit hooks
pre-commit install
```

## Configuration

PyDMB can be configured through environment variables or a configuration file:

### Environment Variables
- `BURN_IN_STEPS`: Number of initial simulation steps to discard (default: 10)
- `TOTAL_STEPS`: Total simulation duration (default: 200)
- `ANALYSIS_STEPS`: Number of steps to analyze (default: 190)
- `LOG_LEVEL`: Logging verbosity (default: INFO)

### Configuration File
Create a `config.yaml` in the project root:
```yaml
simulation:
  burn_in_steps: 10
  total_steps: 200
  analysis_steps: 190
network:
  node_counts: [3, 5, 10]
  connection_density: 0.3
analysis:
  mi_estimator: "kraskov"
  window_size: 50
  overlap: 25
```

## Usage

### Running the Complete Pipeline
```bash
# Run all analyses in sequence
python Simulation_2_Network_Dynamics/Run_All.py

# Run with custom configuration
BURN_IN_STEPS=20 TOTAL_STEPS=300 python Simulation_2_Network_Dynamics/Run_All.py
```

### Running Individual Analyses
```bash
# Network dynamics simulation
python Simulation_2_Network_Dynamics/1_Network_Dynamics_Run.py

# Information analysis
python Simulation_2_Network_Dynamics/2_Network_Information_Analysis.py

# Markov blanket analysis
python Simulation_2_Network_Dynamics/3_Markov_Blanket_Analysis.py

# Dysfunction analysis
python Simulation_2_Network_Dynamics/4_Dysfunction_Analysis.py

# Selectability analysis
python Simulation_2_Network_Dynamics/5_Selectability_Analysis.py

# Perturbation recovery analysis
python Simulation_2_Network_Dynamics/6_Perturbation_Recovery.py
```

## Output Structure

```
Simulation_2_Network_Dynamics/
└── Outputs/
    ├── simulation_outputs/
    │   ├── network_states_*.npy
    │   ├── network_params_*.json
    │   └── simulation_metadata.json
    ├── information_analysis/
    │   ├── mi_matrices/
    │   ├── te_matrices/
    │   └── temporal_analysis/
    ├── markov_blanket_analysis/
    │   ├── blanket_structures/
    │   ├── blanket_dynamics/
    │   └── hierarchy_analysis/
    ├── dysfunction_analysis/
    │   ├── network_dysfunction/
    │   ├── blanket_dysfunction/
    │   ├── temporal_patterns/
    │   └── warning_signals/
    ├── selectability_analysis/
    │   ├── internal_metrics/
    │   ├── coupling_analysis/
    │   └── temporal_stability/
    ├── perturbation_analysis/
    │   ├── perturbation_responses/
    │   ├── recovery_trajectories/
    │   └── stability_metrics/
    └── execution_report.json
```

## Advanced Usage

### Custom Network Topologies
```python
from Methods.network_methods import create_custom_network

# Create custom network topology
network = create_custom_network(
    n_nodes=10,
    connection_type="small-world",
    rewiring_prob=0.1
)
```

### Custom Analysis Pipeline
```python
from Methods.analysis import NetworkAnalyzer

analyzer = NetworkAnalyzer(
    network_data="path/to/data",
    analysis_params={
        "window_size": 50,
        "mi_estimator": "kraskov"
    }
)
results = analyzer.run_pipeline([
    "information_analysis",
    "markov_blankets",
    "dysfunction"
])
```

## Troubleshooting

### Common Issues

1. **Memory Errors**
   - Reduce `TOTAL_STEPS` or node count
   - Use batch processing for large networks
   - Enable garbage collection between analyses

2. **Performance Issues**
   - Use PyPy for faster execution
   - Enable parallel processing where available
   - Optimize window sizes for temporal analyses

## Development Guidelines

### Code Style
- Follow PEP 8 guidelines
- Use type hints
- Document all functions and classes

### Contributing
1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## Dependencies

### Core Dependencies
- NumPy >= 1.21.0
- NetworkX >= 2.6.3
- Matplotlib >= 3.4.3
- SciPy >= 1.7.1
- Pandas >= 1.3.3
- Seaborn >= 0.11.2
- tqdm >= 4.62.3

### Optional Dependencies
- PyPy (for performance)
- Jupyter (for interactive analysis)
- Plotly (for interactive visualizations)

## License

See the LICENSE file for details.

## Citation

```bibtex
@software{PyDMB2024,
  author = {Hipólito, Inês and Albarracin, Mahault and Kiefer, Alex and Friedman, Daniel},
  title = {PyDMB: Python Dynamic Markov Blankets},
  year = {2024},
  publisher = {Self},
  url = {https://github.com/ActiveInferenceInstitute/PyDMB},
  version = {1.0.0}
}
```