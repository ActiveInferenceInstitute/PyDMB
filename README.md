# PyDMB: Dysfunctional Markov Blankets Framework

## Overview
PyDMB is a Python package designed for analyzing Dysfunctional Markov Blankets (DMBs) as described in the accompanying paper "Dysfunctional Markov Blankets: From Stuck States to Adaptive Perturbations". The framework investigates dysfunction in complex adaptive systems through the lens of free energy principles and information flow across networks, with particular emphasis on understanding "stuck states" as sharp free energy minima.

## Core Features
- **Network Dynamics Analysis**
  - Multi-threaded simulation engine for complex network dynamics
  - Configurable network sizes and connectivity patterns
  - Comprehensive logging and result tracking
  - Robust error handling and simulation recovery

- **Markov Blanket Analysis**
  - Basic Markov blanket identification
  - Dynamic blanket tracking (in development)
  - Blanket stability metrics
  - Nested Markov blanket analysis tools

- **Information Flow Analysis**
  - Transfer entropy calculations
  - Mutual information metrics
  - Network resilience measures
  - Statistical validation methods

- **Free Energy Landscape Analysis**
  - Minima detection and characterization
  - Landscape curvature analysis
  - Escape path prediction
  - Intervention strategy design

## Theoretical Foundations & Implementation

### Free Energy Landscape Analysis
The package implements a sophisticated approach to analyzing free energy landscapes in complex systems:

- **Landscape Characterization**
  - Multi-well potential energy functions with configurable parameters
  - Dynamic landscape evolution with environmental coupling
  - Adaptive noise injection for escape path exploration
  - Curvature analysis for stability assessment

- **Stuck State Analysis**
  - Identification of sharp vs. flat minima
  - Quantification of escape probabilities
  - Analysis of noise-induced transitions
  - Measurement of basin stability

### Network Dynamics Implementation
The framework provides detailed analysis of network dynamics through multiple lenses:

#### Base Network Simulation
- **Network Generation**
  - Configurable connectivity patterns (0.05-0.20 density)
  - Scale-dependent node counts (10-100 nodes)
  - Temporal evolution (up to 200 timesteps)
  - Multi-threaded simulation engine (8 parallel threads)

- **State Evolution**
  - Coupled differential equations for node dynamics
  - Neighbor influence weighting (0.2 default)
  - Self-memory components (0.8 default)
  - Stochastic noise injection (0.01 base level)

#### Information Flow Analysis
Implements multiple mutual information estimation techniques:

- **Kraskov Estimator**
  - K-nearest neighbor statistics
  - Adaptive bandwidth selection
  - Bias correction for finite samples
  - Handles continuous-valued data

- **Histogram-Based Method**
  - Adaptive bin selection
  - Entropy estimation
  - Joint probability calculation
  - Handles discrete data

- **Correlation-Based Approximation**
  - Fast computation for large networks
  - Linear relationship detection
  - Robust to outliers
  - Suitable for real-time analysis

### Markov Blanket Analysis
Comprehensive implementation of Markov blanket theory:

- **Blanket Identification**
  - Parent node detection
  - Child node identification
  - Co-parent analysis
  - Nested structure detection

- **Dysfunction Analysis**
  - Information flow disruption detection
  - Blanket boundary permeability measurement
  - Temporal stability analysis
  - Cross-scale dysfunction propagation

### Perturbation Studies
Detailed analysis of system responses to perturbations:

- **Topology Modifications**
  - Edge flip probability: 0.5
  - Targeted node perturbations
  - Cascading failure analysis
  - Network resilience metrics

- **Dynamic Perturbations**
  - Noise amplitude: 0.1 std
  - Recovery rate: 0.05
  - Minimum effect threshold: 0.01
  - Adaptation tracking

### Output Analysis
Comprehensive output generation and analysis:

- **Network Metrics**
  ```python
  {
    "topology_changes": {
      "edge_difference": float,
      "target_node_degree_changes": dict
    },
    "dynamics_changes": {
      "mean_difference": float,
      "temporal_statistics": dict
    },
    "information_flow": {
      "global_changes": dict,
      "target_node_mi": dict
    }
  }
  ```

- **Visualization Suite**
  - Network evolution animations
  - MI heatmaps and timeseries
  - Dysfunction pattern visualization
  - Recovery trajectory plots

### Key Applications

#### Complex Systems Analysis
- Social network dynamics
- Neural network adaptation
- Ecosystem stability
- Organizational resilience

#### Clinical Applications
- Psychiatric disorder modeling
- Intervention strategy design
- Treatment response prediction
- Network-based diagnostics

## Simulation Framework

### Simulation 1: Free Energy Landscapes and Stuck States
This simulation suite explores the dynamics of systems trapped in local minima through two key components:

#### Static Landscape Analysis (`1_stuck_state.py`)
- Implements a double-well potential energy landscape
- Tracks particle trajectories with configurable parameters:
  - Learning rate (descent speed)
  - Wiggle amplitude (random perturbations)
  - Number of iterations
- Generates visualizations:
  - Animated GIFs of particle descent
  - Time series plots of free energy values
- Key metrics:
  - Escape probability from local minima
  - Convergence time to stable states
  - Effect of noise on state transitions

#### Dynamic Landscape Analysis (`2_stuck_state_dynamic_landscape.py`)
- Models time-varying free energy landscapes
- Features:
  - Temporally evolving potential wells
  - Adaptive particle behavior
  - Environmental change tracking
- Analysis tools:
  - Dynamic stability assessment
  - Adaptation rate measurement
  - State transition visualization
- Applications:
  - Models environmental adaptation
  - Studies resilience to change
  - Explores escape mechanisms

### Simulation 2: Network Dynamics
This simulation suite provides a comprehensive framework for analyzing network dynamics, information flow, and dysfunction patterns:

#### 1. Network Dynamics Runner (`1_Network_Dynamics_Run.py`)
Primary simulation engine that:
- Generates and simulates networks with configurable parameters:
  - Node counts: 10-100 nodes
  - Connectivity fractions: 0.05-0.20
  - Time steps: Up to 200
- Features:
  - Multi-threaded execution (8 parallel threads)
  - Automated error recovery
  - Comprehensive logging
  - Result persistence in JSON format
- Draws on:
  - `network_methods.py` for core simulation functions
  - `config.py` for simulation parameters
  - `math_methods.py` for numerical operations

#### 2. Information Analysis (`2_Network_Information_Analysis.py`)
Analyzes information flow patterns using:
- Multiple MI estimation methods:
  - Kraskov estimator
  - Histogram-based calculation
  - Correlation-based approximation
- Features:
  - Time-series MI calculation
  - Network-wide information flow mapping
  - Faceted visualization generation
- Utilizes:
  - `mi_methods.py` for MI calculations
  - `math_methods.py` for statistical operations
  - Generates comprehensive visualizations:
    - MI timeseries plots
    - Network heatmaps
    - Dyad trace analysis

#### 3. Markov Blanket Analysis (`3_Markov_Blanket_Analysis.py`)
Identifies and analyzes Markov blankets:
- Core functionality:
  - Blanket identification
  - Information flow analysis within/across blankets
  - Dysfunction pattern detection
- Features:
  - Dynamic blanket tracking
  - Nested structure analysis
  - Validation against theoretical requirements
- Leverages:
  - `markov_blanket_methods.py` for core algorithms
  - `mi_methods.py` for information metrics
  - Generates visualizations:
    - Blanket structure plots
    - Information flow diagrams
    - Relationship heatmaps

#### 4. Dysfunction Analysis (`4_Dysfunction_Analysis.py`)
Analyzes network dysfunction patterns:
- Key metrics:
  - Node-level dysfunction indices
  - Network-wide dysfunction patterns
  - Temporal evolution of dysfunction
- Features:
  - Multi-scale analysis
  - Temporal pattern detection
  - Correlation with network structure
- Utilizes:
  - `markov_blanket_methods.py` for blanket-based analysis
  - `mi_methods.py` for information metrics
  - Generates visualizations:
    - Dysfunction heatmaps
    - Temporal evolution plots
    - Network structure correlations

#### 5. Perturbation Recovery (`5_Perturbation_Recovery.py`)
Studies network response to perturbations:
- Perturbation types:
  - Topology modifications
  - Dynamic state perturbations
  - Combined interventions
- Analysis features:
  - Recovery trajectory tracking
  - Resilience measurement
  - Adaptation pattern analysis
- Draws on:
  - All previous analysis modules
  - `config.py` for perturbation parameters
  - Generates visualizations:
    - Recovery trajectories
    - Network state comparisons
    - Adaptation pattern analysis

### Supporting Modules

#### Configuration (`config.py`)
- Defines core configuration classes
- Manages simulation parameters
- Provides type hints and validation

#### Markov Blanket Methods (`markov_blanket_methods.py`)
- Implements blanket identification algorithms
- Provides validation methods
- Calculates dysfunction indices

#### Mathematical Methods (`math_methods.py`)
- Provides matrix operations
- Implements statistical calculations
- Handles numerical stability

#### Mutual Information Methods (`mi_methods.py`)
- Implements multiple MI estimators
- Provides time-series analysis tools
- Handles edge cases and validation

### Integration Flow
1. Network Dynamics Runner generates base simulations
2. Information Analysis processes raw simulation data
3. Markov Blanket Analysis identifies structure
4. Dysfunction Analysis identifies problems
5. Perturbation Recovery studies interventions

### Output Structure
```
Simulation_2_Network_Dynamics/
├── Outputs/
│   ├── simulation_outputs/
│   │   └── simulation_results_{p}_{n}.json
│   └── analysis_outputs/
│       ├── information_flow/
│       ├── markov_blankets/
│       ├── dysfunction/
│       └── perturbation/
```

## Usage Examples

### Running Stuck State Analysis
```python
from pydmb.stuck_state import analyze_landscape

# Static landscape analysis
results_static = analyze_landscape(
    learning_rate=0.01,
    wiggle_amplitude=0.1,
    num_iterations=100
)

# Dynamic landscape analysis
results_dynamic = analyze_landscape(
    learning_rate=0.01,
    wiggle_amplitude=0.1,
    num_iterations=100,
    dynamic=True
)
```

### Running Network Dynamics
```python
from pydmb.network_dynamics import run_simulation
from pydmb.analysis import analyze_markov_blankets

# Configure and run network simulation
results = run_simulation(
    nodes=100,
    connectivity=0.2,
    time_steps=200,
    seed=2024
)

# Analyze network dynamics
blankets = analyze_markov_blankets(results)
```

## Output Structure
```
project_root/
├── Simulation_1_Stuck_State_Landscape/
│   ├── Outputs/
│   │   ├── static_landscape_analysis/
│   │   └── dynamic_landscape_analysis/
└── Simulation_2_Network_Dynamics/
    ├── Outputs/
    │   ├── simulation_outputs/
    │   │   └── simulation_results_{p}_{n}.json
    │   └── analysis_outputs/
│       ├── information_flow/
│       ├── markov_blankets/
│       ├── dysfunction/
│       └── perturbation/
```

## Theoretical Framework
The package implements several key theoretical perspectives:
- Free Energy Principle (Friston)
- Selection for Selectability (Kaufman)
- Flat vs Sharp Minima (Schmidhuber)
- Psychopathology and Belief Updating (Carhart-Harris)
- Adaptive Learning Rates (Joffily & Coricelli)

## System Components

### Core Analysis Tools
1. **Network Dynamics Runner** (`1_Network_Dynamics_Run.py`)
   - Configurable simulation parameters
   - Multi-threaded execution
   - Comprehensive logging
   - Result persistence

2. **Perturbation Analysis**
   - Targeted node perturbations
   - Cascading failure scenarios
   - Temporal perturbation patterns
   - Recovery tracking

3. **Markov Blanket Analysis**
   - Dynamic tracking
   - Stability metrics
   - Nested structure analysis
   - Flexibility/rigidity measures

### Integration Features
- **PyMDP Compatibility**
  - Wrapper classes for PyMDP integration
  - Belief updating mechanisms
  - Precision-weighted prediction error computation
  - Message passing interfaces

### Visualization Tools
- Interactive network visualizations
- Time series analysis plots
- Perturbation response visualizations
- Statistical analysis dashboards

## Installation
```bash
git clone https://github.com/ActiveInferenceInstitute/pydmb.git
cd pydmb
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Development Status
- ✓ Basic network dynamics implementation
- ✓ Fundamental perturbation analysis
- ✓ Basic Markov blanket identification
- ✓ Network topology analysis
- 🔄 Active development of free energy landscape tools
- 🔄 Integration of theoretical frameworks
- 🔄 Enhanced visualization capabilities

## Future Directions
- Advanced free energy landscape analysis
- Dynamic learning rate adaptation
- Cross-domain intervention strategies
- Clinical application tools
- Enhanced system adaptability metrics

## Contributing
We welcome contributions! Please see our contributing guidelines and code of conduct in the repository.

## License
[MIT License](LICENSE)

## Citation
If you use PyDMB in your research, please cite:
```bibtex
@article{pydmb2024,
    title={Dysfunctional Markov Blankets: From Stuck States to Adaptive Perturbations},
    journal={x},
    year={2024},
    doi={x}
}
```

## Performance Considerations
- Multi-threaded execution for network simulations
- Efficient numpy-based landscape calculations
- Automated memory management
- Progress tracking with tqdm
- Configurable logging levels

## Dependencies
- NumPy: Numerical computations
- NetworkX: Graph operations
- Matplotlib: Visualization
- PIL: GIF creation
- tqdm: Progress tracking
- logging: Debug information

## Performance Benchmarks
Typical performance metrics on standard hardware (Intel i7, 32GB RAM):
- Network simulation (100 nodes): ~2s per timestep
- MI calculation (full network): ~5s per analysis
- Markov blanket identification: ~1s per node
- Perturbation analysis: ~10s per configuration

## Implementation Notes
- Efficient sparse matrix operations for large networks
- Vectorized calculations for MI estimation
- Parallel processing for independent analyses
- Automated memory management for long simulations
- Robust error handling and recovery mechanisms