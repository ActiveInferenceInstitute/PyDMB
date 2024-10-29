# PyDMB Technical Specification

## Core Simulations

### Simulation 1: Free Energy Landscapes
Implements analysis of stuck states in both static and dynamic landscapes.

#### Static Landscape Analysis
```python
def free_energy_landscape(x: np.ndarray) -> np.ndarray:
    """
    Define continuous free energy landscape with two local minima.
    Returns: Free energy values for given positions
    """

def gradient_descent_step(x: float, learning_rate: float, 
                         wiggle_amplitude: float) -> float:
    """
    Perform single gradient descent step with stochastic wiggle.
    Returns: New position after step
    """

def create_gif(output_dir: Path, initial_positions: List[float],
              learning_rate: float, wiggle_amplitude: float) -> None:
    """
    Create animation of optimization paths through landscape.
    Saves: GIF visualization of trajectories
    """
```

#### Dynamic Landscape Analysis
```python
def free_energy_landscape(x: np.ndarray, t: int) -> np.ndarray:
    """
    Define time-varying free energy landscape.
    Returns: Free energy values at position x and time t
    """

def gradient(x: float, t: int) -> float:
    """
    Compute gradient of time-varying landscape.
    Returns: Gradient at position x and time t
    """

def create_time_series_plot(traces: List[np.ndarray], 
                          output_path: Path) -> None:
    """
    Plot temporal evolution of particle positions.
    Saves: Time series visualization
    """
```

### Simulation 2: Network Dynamics

#### Network Generation
```python
def run_simulation(p: float, n: int, time_steps: int, 
                  seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run network simulation with given parameters.
    Returns: (graph_matrix, node_values)
    """

def save_simulation_results(node_values: np.ndarray,
                          graph: np.ndarray,
                          p: float, n: int,
                          output_dir: Path) -> None:
    """
    Save simulation results to JSON.
    Saves: Simulation data and parameters
    """
```

#### Information Analysis
```python
def kraskov_mi(x: np.ndarray, y: np.ndarray, k: int = 3) -> float:
    """
    Calculate MI using Kraskov estimator.
    Returns: Mutual information value
    """

def calculate_mi_timeseries(node_states: np.ndarray,
                          mi_methods: Dict) -> Dict[str, np.ndarray]:
    """
    Calculate MI between all nodes over time.
    Returns: MI values for each method and timestep
    """

def plot_faceted_mi_timeseries(all_mi_scores: Dict,
                              output_path: Path) -> None:
    """
    Create faceted plot of MI evolution.
    Saves: Visualization of MI patterns
    """
```

#### Markov Blanket Analysis
```python
class MarkovBlanket:
    def define_blankets(self) -> Dict[int, List[int]]:
        """
        Define Markov blankets for each node.
        Returns: Mapping of nodes to their blanket nodes
        """
    
    def compute_dysfunction_indices(self,
                                  blankets: Dict[int, List[int]],
                                  state_data: np.ndarray) -> Dict[int, float]:
        """
        Compute dysfunction indices based on MI.
        Returns: Node dysfunction scores
        """

def analyze_blanket_information(interaction_matrix: np.ndarray,
                              state_data: np.ndarray,
                              blankets: Dict) -> Dict:
    """
    Analyze information flow within/across blankets.
    Returns: Detailed information analysis
    """
```

#### Dysfunction Analysis
```python
class DysfunctionAnalyzer:
    def calculate_dysfunction_index(self,
                                  node: int,
                                  network: np.ndarray,
                                  markov_blanket: np.ndarray) -> float:
        """
        Calculate node dysfunction index ψ(t).
        Returns: Dysfunction score [0,1]
        """
    
    def analyze_network_dysfunction(self,
                                  network: np.ndarray,
                                  markov_blankets: Dict) -> Dict:
        """
        Analyze dysfunction patterns across network.
        Returns: Network-wide dysfunction analysis
        """

def plot_dysfunction_summary(node_values: np.ndarray,
                           dysfunction_indices: Dict,
                           blankets: Dict,
                           output_path: Path) -> None:
    """
    Create comprehensive dysfunction visualization.
    Saves: Multi-panel dysfunction analysis plot
    """
```

#### Perturbation Analysis
```python
def run_counterfactual_simulation(config: PerturbationConfig,
                                original_graph: np.ndarray,
                                original_values: np.ndarray
                                ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run simulation with perturbation.
    Returns: (perturbed_graph, perturbed_values)
    """

def analyze_perturbation_effects(original_graph: np.ndarray,
                               original_values: np.ndarray,
                               perturbed_graph: np.ndarray,
                               perturbed_values: np.ndarray,
                               config: PerturbationConfig) -> Dict:
    """
    Analyze effects of perturbation.
    Returns: Comprehensive perturbation analysis
    """

def plot_perturbation_analysis(results: Dict,
                             config: PerturbationConfig,
                             original_values: np.ndarray,
                             perturbed_values: np.ndarray,
                             output_dir: Path) -> None:
    """
    Create visualization of perturbation effects.
    Saves: Multi-panel perturbation analysis plots
    """
```

## Performance Considerations

### Parallel Processing
- Network simulations use ThreadPoolExecutor
- MI calculations vectorized where possible
- Independent analyses run in parallel

### Memory Management
- Sparse matrix operations for large networks
- Efficient data structures for time series
- Automated cleanup of intermediate results

### Error Handling
- Comprehensive logging system
- Graceful failure recovery
- Result validation at each step

## Output Structure
Organized hierarchical output with:
- Raw simulation data
- Analysis results
- Visualizations
- Performance metrics

## Dependencies
- NumPy: Core numerical operations
- NetworkX: Graph manipulation
- Matplotlib/Seaborn: Visualization
- SciPy: Scientific computing
- tqdm: Progress tracking