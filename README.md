# PyDMB: Dysfunctional Markov Blankets Framework

## Overview
PyDMB is a Python package designed for analyzing Dysfunctional Markov Blankets (DMBs) as described in the accompanying paper "Dysfunctional Markov Blankets: From Stuck States to Adaptive Perturbations". The framework investigates dysfunction in complex adaptive systems through the lens of free energy principles and information flow across networks.

## Core Simulations

### Simulation 1: Free Energy Landscapes
Explores stuck states and escape dynamics in free energy landscapes:

#### Static Landscapes (`1_stuck_state.py`)
- **Implementation**
  - Double-well potential energy landscape
  - Configurable particle dynamics:
    - Learning rate: 0.01-0.1
    - Wiggle amplitude: 0.1-0.5
    - Iterations: Up to 1000
  - Visualization of escape trajectories

#### Dynamic Landscapes (`2_stuck_state_dynamic_landscape.py`)
- **Features**
  - Time-varying potential wells
  - Environmental coupling
  - Adaptive noise injection
  - Escape path exploration

- **Analysis Tools**
  - Basin stability measurement
  - Transition probability calculation
  - Adaptation rate tracking
  - Escape time statistics

### Simulation 2: Network Dynamics
Analyzes information flow and dysfunction in complex networks:

#### Network Generation (`1_Network_Dynamics_Run.py`)
- **Parameters**
  - Nodes: 10-100
  - Connectivity: 0.05-0.20
  - Timesteps: Up to 200
  - Multi-threaded (8 threads)

#### Analysis Pipeline
1. **Information Flow** (`2_Network_Information_Analysis.py`)
   - Multiple MI estimators:
     - Kraskov (KNN-based)
     - Histogram (binned)
     - Correlation (fast)
   - Time-series analysis
   - Network-wide mapping

2. **Markov Blankets** (`3_Markov_Blanket_Analysis.py`)
   - Structure identification:
     - Parents (causal inputs)
     - Children (outputs)
     - Co-parents (shared influences)
   - Information metrics:
     - Internal-Blanket MI
     - Blanket-External MI
     - Cross-boundary flow

3. **Dysfunction Analysis** (`4_Dysfunction_Analysis.py`)
   - Metrics:
     - Node dysfunction indices
     - Network-wide patterns
     - Temporal evolution
   - Features:
     - Multi-scale analysis
     - Pattern detection
     - Structure correlation

4. **Perturbation Studies** (`5_Perturbation_Recovery.py`)
   - Interventions:
     - Topology changes (p=0.5)
     - State perturbations (σ=0.1)
     - Combined effects
   - Recovery tracking:
     - Trajectory analysis
     - Resilience metrics
     - Adaptation patterns

## Methods Implementation

### Core Methods
- **Markov Blanket Methods** (`markov_blanket_methods.py`)
  ```python
  class MarkovBlanket:
      def define_blankets(self) -> Dict[int, List[int]]
      def compute_dysfunction_indices(self) -> Dict[int, float]
      def identify_dmbs(self) -> Dict[int, float]
  ```

- **Information Theory** (`mi_methods.py`)
  ```python
  def kraskov_mi(x: np.ndarray, y: np.ndarray, k: int = 3) -> float
  def mutual_information_histogram(x: np.ndarray, y: np.ndarray) -> float
  def correlation_based_mi(x: np.ndarray, y: np.ndarray) -> float
  ```

- **Mathematical Tools** (`math_methods.py`)
  - Matrix operations
  - Statistical calculations
  - Numerical stability

### Configuration
- **Parameters** (`config.py`)
  ```python
  @dataclass
  class PerturbationConfig:
      p: float  # Connection probability
      n: int    # Number of nodes
      target_nodes: List[int]
      type: str  # 'topology', 'dynamics', 'combined'
      magnitude: float
  ```

## Output Structure
```
project_root/
├── Simulation_1_Stuck_State_Landscape/
│   └── Outputs/
│       ├── static_landscape/
│       └── dynamic_landscape/
└── Simulation_2_Network_Dynamics/
    └── Outputs/
        ├── simulation_outputs/
        │   └── simulation_results_{p}_{n}.json
        └── analysis_outputs/
            ├── information_flow/
            ├── markov_blankets/
            ├── dysfunction/
            └── perturbation/
```

## Usage Examples

### Simulation 1: Landscape Analysis
```python
from pydmb.stuck_state import analyze_landscape

results = analyze_landscape(
    learning_rate=0.01,
    wiggle_amplitude=0.1,
    num_iterations=100,
    dynamic=False  # True for dynamic landscape
)
```

### Simulation 2: Network Analysis
```python
from pydmb.network_dynamics import run_simulation
from pydmb.analysis import analyze_network

# Run simulation
results = run_simulation(
    nodes=100,
    connectivity=0.2,
    time_steps=200
)

# Analyze results
analysis = analyze_network(results)
```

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