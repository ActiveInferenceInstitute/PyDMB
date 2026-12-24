# PyDMB: Python Dynamic Markov Blankets - Technical Documentation

These older scientific descriptions are research scope, not a complete API or
scientific qualification. The current [pipeline contract](docs/pipeline.md) and
[bounded tests](docs/testing.md) define verified execution/status behavior.
Information factories and aggregation without settled scientific contracts
remain explicitly unsupported; estimator, partition, recovery and intervention
decisions are still open.

## Core Analysis Pipeline

### Run All Scripts (`Run_All.py`)

Script that executes the full analysis pipeline in sequence:

* Runs all 6 core analysis scripts in order:
  1. Network Dynamics Simulation
  2. Network Information Analysis  
  3. Markov Blanket Analysis
  4. Dysfunction Analysis
  5. Selectability Analysis
  6. Perturbation Recovery Analysis

### 1. Network Dynamics Simulation (`1_Network_Dynamics_Run.py`)

Foundational simulation engine for generating complex network dynamics:

```python
# Key Parameters
NODE_COUNTS = [10, 20]  # Network sizes to simulate
CONNECT_FRAC = [0.1, 0.2]  # Connection probabilities
SEED = 2024  # Random seed for reproducibility
NUM_THREADS = 8  # Retained setting; the current sweep loops are serial.

# Environment Variables
BURN_IN_STEPS = int(os.getenv('BURN_IN_STEPS', 10))
TOTAL_STEPS = int(os.getenv('TOTAL_STEPS', 200))
ANALYSIS_STEPS = int(os.getenv('ANALYSIS_STEPS', 190))
```

### 2. Network Information Analysis (`2_Network_Information_Analysis.py`)

Information-theoretic analysis framework implementing:

* Multiple estimator types:
  - Kraskov estimator (continuous)
  - Gaussian estimator (normal)
  - Discrete estimator (categorical)
* Advanced estimation features:
  - Adaptive binning
  - Bias correction
  - Multi-dimensional calculations
  - Transfer entropy estimation
  - Information decomposition
* Analysis capabilities:
  - Mutual information networks
  - Transfer entropy matrices
  - Causal network inference
  - Information flow mapping
  - Temporal dependencies

Output artifacts:
* MI matrices
* TE networks
* Information flow diagrams
* Temporal analysis plots

### 3. Markov Blanket Analysis (`3_Markov_Blanket_Analysis.py`)

Core Markov blanket detection and analysis:

```python
from Methods.markov_blanket_methods import MarkovBlanket, analyze_blanket_information

# Initialize analyzer
mb = MarkovBlanket(adjacency_matrix)

# Get blankets for all nodes
blankets = mb.get_all_blankets()

# Estimate the information one node shares with its blanket
metrics = analyze_blanket_information(
    node_values=node_values,
    node=node,
    blanket=mb.get_blanket(node)
)
```

`metrics` holds pairwise mutual information in nats: `member_mi` for each blanket node,
their `mean_mi` and `max_mi`, and `temporal_mi` for consecutive windows. Invalid input
raises `ValueError`. The pipeline stage uses its own function of the same name, which
returns different metrics.

### 4. Dysfunction Analysis (`4_Dysfunction_Analysis.py`)

Dysfunction analysis using the VFE framework:

* Dysfunction Index ψ(t):
  ```
  ψ(t) = I(X(t); S\(X(t)∪B(t))) / H(X(t))
  ```
  where:
  - X(t): Node state at time t
  - B(t): Markov blanket state
  - S: System state
  - I(·;·): Mutual information
  - H(·): Entropy

### 5. Selectability Analysis (`5_Selectability_Analysis.py`)

Analysis of system autonomy and organization:

* Network-Level Analysis:
  - Global selectability measures
  - Network-wide free energy
  - Complexity metrics
  - Landscape analysis

* Node-Level Analysis:
  - Individual node selectability
  - Markov blanket patterns
  - Local complexity measures
  - Dysfunction indices

### 6. Perturbation Recovery Analysis (`6_Perturbation_Recovery.py`)

Network resilience analysis framework.

## Core Methods Implementation

### Markov Blanket Methods (`Methods/markov_blanket_methods.py`)

Use the actual module's public signatures. Comprehensive blanket APIs and their
partition/direction semantics remain owner-held; no placeholder implementation
is an executable example.

### Information Theory (`Methods/information_theory/`)

* Estimators:
  - `kraskov_estimator`: KSG estimator for continuous variables
  - `gaussian_estimator`: Gaussian assumption-based estimator
  - `calculate_transfer_entropy`: Transfer entropy calculation

### Network Analysis (`Methods/network_methods.py`)

Core network analysis utilities:

```python
def calculate_network_metrics(graph_matrix):
    """Calculate key network metrics."""
    metrics = {
        'density': nx.density(G),
        'clustering': nx.average_clustering(G),
        'efficiency': nx.global_efficiency(G),
        'assortativity': nx.degree_assortativity_coefficient(G),
        'modularity': calculate_modularity(G)
    }
    return metrics
```

### Visualization (`Methods/visualization/`)

Comprehensive visualization tools:
- Network structure plots
- Dynamic evolution animations
- Information flow diagrams
- Selectability landscapes

## Configuration

### Environment Variables

* `BURN_IN_STEPS`: Initial simulation steps to discard
* `TOTAL_STEPS`: Total simulation duration
* `ANALYSIS_STEPS`: Analysis window size
* `LOG_LEVEL`: Logging verbosity control

### Configuration Files

* `config.py`: Core configuration parameters
* `requirements.txt`: Production dependencies
* `requirements-dev.txt`: Development dependencies

## Output Organization

### Current-run custody

Supply an external output root. Each invocation records fresh artifacts and an
`execution.json` receipt; only current producer artifacts flow to later stages.
Corrected analysis values are in `Network-Dynamics/Outputs/corrected_outputs/`; see
[`docs/pipeline.md`](docs/pipeline.md#outputs).

The historical `Network-Dynamics/Outputs/` trees are examples and are not
overwritten by the new driver contract: the four `analysis_outputs/<run>/` trees (about 545 MB) live in GitHub releases `outputs-<run>`; each run keeps its `release-manifest.tsv` (asset, bytes, sha256, path) and `scripts/fetch_release_assets.sh` restores the files with their SHA-256 checked. See [pipeline](docs/pipeline.md).

## Development Guidelines

### Code Style

* PEP 8 compliant
* Type hints for function arguments
* Comprehensive docstrings
* Exception handling with logging

### Performance Considerations

* Current sweep execution is serial; `NUM_THREADS` is not parallelism evidence.
* Performance, caching and memory improvements require an admitted workload and
  measurements, not inferred speedups.

## API Documentation

See individual module docstrings for detailed API documentation.
