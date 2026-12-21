"""Perturbation Recovery Analysis based on DMB Framework"""
import sys
from pathlib import Path
import numpy as np
import logging
import json
import matplotlib.pyplot as plt
from scipy.stats import entropy
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import traceback
import networkx as nx

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from Methods.selectability_methods import (
    SelectabilityAnalyzer,
    analyze_network_selectability
)
from Methods.information_theory.estimators import calculate_mutual_information
from Methods.network_methods import calculate_network_metrics
from Methods.execution import run_stage, simulation_inputs, completed_artifacts, stage_cli

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class PerturbationConfig:
    """Configuration for perturbation analysis"""
    p: float  # Connection probability
    n: int    # Number of nodes
    target_nodes: List[int]
    type: str  # 'topology', 'dynamics', or 'combined'
    magnitude: float
    T: float = 1.0  # Temperature parameter
    beta: float = 1.0  # Exploration-exploitation trade-off
    gamma: float = 1.0  # Complexity scaling
    eta: float = 0.1  # Adaptation rate
    sigma: float = 0.01  # Environmental fluctuation scale
    window_size: int = 20  # Analysis window size
    seed: int = 773

def calculate_selectability_metric(node_values: np.ndarray, 
                                 free_energy: np.ndarray,
                                 analyzer: SelectabilityAnalyzer) -> np.ndarray:
    """Calculate selectability metric S(t) based on the paper's formulation.
    
    S(t) = -∫_X q(x,t) ln[G(x,t)]dx + β D_KL[q(x,t)||p(x|m)]
    """
    try:
        # Calculate empirical distribution q(x,t)
        q = np.histogram(node_values, bins='auto', density=True)[0]
        q = q + 1e-10  # Add small constant to avoid log(0)
        q = q / np.sum(q)  # Normalize
        
        # Calculate expected free energy G(x,t)
        G = np.mean(free_energy) + 1e-10
        
        # Calculate prior distribution p(x|m) (use uniform prior)
        p_prior = np.ones_like(q) / len(q)
        
        # Calculate KL divergence term
        kl_div = entropy(q, p_prior)
        
        # Calculate selectability using analyzer
        S = analyzer.calculate_optimal_selectability(
            F=G,
            C=1.0  # Base complexity
        )
        
        return S
        
    except Exception as e:
        logger.error(f"Error calculating selectability metric: {str(e)}")
        return 0.0

def calculate_recovery_metric(node_values: np.ndarray,
                            free_energy: np.ndarray,
                            config: PerturbationConfig,
                            analyzer: SelectabilityAnalyzer) -> Tuple[np.ndarray, float, float]:
    """Calculate adaptive recovery metric A(t) and recovery index R(t).
    
    A(t) = ∫exp(-G(x_t)/G_0)D[q(x_t)||p(x_t|o_t,m)]dt
    R(t) = A(t)/(A(t) + NA(t))
    """
    try:
        n_windows = len(node_values) - config.window_size + 1
        recovery_metric = np.zeros(n_windows)
        selectability = np.zeros(n_windows)
        
        for t in range(n_windows):
            window = node_values[t:t+config.window_size]
            window_energy = free_energy[t:t+config.window_size]
            
            # Calculate expected free energy for window
            G = np.sum(np.abs(np.diff(window, axis=0)), axis=1)
            G_0 = np.mean(G) + 1e-10  # Reference scale
            
            # Calculate belief updating term (KL divergence proxy)
            D = calculate_mutual_information(window[:-1], window[1:])
            
            # Calculate recovery metric for this window
            recovery_metric[t] = np.mean(np.exp(-G/G_0)) * D
            
            # Calculate selectability for this window using analyzer
            selectability[t] = calculate_selectability_metric(
                node_values=window,
                free_energy=window_energy,
                analyzer=analyzer
            )
        
        # Calculate recovery index
        non_adaptive = 1 - recovery_metric
        R = np.mean(recovery_metric / (recovery_metric + non_adaptive + 1e-10))
        
        return recovery_metric, selectability, R
        
    except Exception as e:
        logger.error(f"Error calculating recovery metric: {str(e)}")
        return np.zeros(len(node_values) - config.window_size + 1), np.zeros(len(node_values) - config.window_size + 1), 0.0

def calculate_adaptive_perturbation(current_state: np.ndarray,
                                  optimal_state: np.ndarray,
                                  selectability: float,
                                  config: PerturbationConfig,
                                  analyzer: SelectabilityAnalyzer) -> np.ndarray:
    """Calculate adaptive perturbation using the extended framework.
    
    u(t) = -K(t)∇F(x(t)) - γ(t)H(x(t)) + σ(t)S(x(t))
    """
    try:
        # Ensure arrays have compatible shapes
        current_state = np.asarray(current_state)
        optimal_state = np.asarray(optimal_state)
        
        if current_state.shape != optimal_state.shape:
            logger.warning(f"Shape mismatch: current_state {current_state.shape} vs optimal_state {optimal_state.shape}")
            # Pad shorter array or truncate longer array to match
            min_length = min(len(current_state), len(optimal_state))
            current_state = current_state[:min_length]
            optimal_state = optimal_state[:min_length]
        
        # Calculate free energy gradient
        delta_F = current_state - optimal_state
        
        # Calculate Hessian term (using finite differences)
        # Use np.gradient twice to handle edge cases properly
        H = np.gradient(np.gradient(delta_F))
        
        # Get selectability derivatives from analyzer
        derivatives = analyzer.calculate_selectability_derivatives(
            delta_F=np.abs(delta_F),
            C=config.p,  # Use connection probability as complexity
            node_dynamics=current_state
        )
        
        if not derivatives or 'components' not in derivatives:
            return np.zeros_like(current_state)
            
        # Extract components and ensure proper shape
        dS_dF = np.array(derivatives['components']['free_energy']['weighted'])
        if len(dS_dF) != len(current_state):
            dS_dF = np.resize(dS_dF, current_state.shape)
        
        # Adaptive gains
        K = config.eta * (1 - np.mean(delta_F)**2)
        gamma = config.eta * (1 - np.exp(-config.beta * np.mean(np.abs(H))))
        sigma = config.sigma * (1 - np.exp(-config.beta * np.abs(np.mean(dS_dF))))
        
        # Combine terms with selectability enhancement
        u = -K * delta_F - gamma * H + sigma * dS_dF
        
        return u
        
    except Exception as e:
        logger.error(f"Error calculating adaptive perturbation: {str(e)}")
        return np.zeros_like(current_state)

def analyze_perturbation_recovery(original_values: np.ndarray,
                                perturbed_values: np.ndarray,
                                graph_matrix: np.ndarray,
                                config: PerturbationConfig) -> Dict:
    """Analyze recovery from perturbation using selectability framework."""
    try:
        results = {}
        
        # Initialize analyzer with config parameters
        analyzer = SelectabilityAnalyzer(
            beta=config.beta,
            gamma=config.gamma,
            temperature=config.T,
            learning_rate=config.eta,
            noise_scale=config.sigma
        )
        
        # Calculate network complexity
        C = np.mean(np.sum(graph_matrix, axis=1))  # Average degree as complexity
        
        # Calculate free energy for both trajectories
        F_original = np.sum(np.abs(np.diff(original_values, axis=0)), axis=1)
        F_perturbed = np.sum(np.abs(np.diff(perturbed_values, axis=0)), axis=1)
        
        # Calculate recovery metrics
        recovery_metric, selectability, R = calculate_recovery_metric(
            perturbed_values,
            F_perturbed,
            config,
            analyzer
        )
        
        # Calculate optimal selectability
        S_optimal = analyzer.calculate_optimal_selectability(
            F=np.mean(F_perturbed),
            C=C
        )
        
        # Calculate steady-state distribution
        P_steady = analyzer.calculate_steady_state_distribution(
            S=selectability,
            S_optimal=np.full_like(selectability, S_optimal)
        )
        
        # Convert steady state distribution to serializable format
        if isinstance(P_steady, dict):
            P_steady_serializable = {
                'distribution': P_steady['distribution'].tolist() if isinstance(P_steady['distribution'], np.ndarray) else P_steady['distribution'],
                'bin_edges': P_steady['bin_edges'].tolist() if isinstance(P_steady['bin_edges'], np.ndarray) else P_steady['bin_edges'],
                'statistics': {
                    k: float(v) if isinstance(v, np.number) else v 
                    for k, v in P_steady['statistics'].items()
                } if 'statistics' in P_steady else {}
            }
        else:
            P_steady_serializable = {'distribution': [], 'bin_edges': [], 'statistics': {}}
        
        # Store results
        results['selectability'] = {
            'time_series': selectability.tolist(),
            'optimal': float(S_optimal),
            'steady_state': P_steady_serializable,
            'mean': float(np.mean(selectability)),
            'variance': float(np.var(selectability)),
            'max_achieved': float(np.max(selectability)),
            'theoretical_max': float(analyzer.beta * np.power(C, analyzer.gamma))
        }
        
        results['recovery'] = {
            'metric': recovery_metric.tolist(),
            'index': float(R),
            'final': float(recovery_metric[-1])
        }
        
        results['free_energy'] = {
            'original': F_original.tolist(),
            'perturbed': F_perturbed.tolist(),
            'difference': float(np.mean(np.abs(F_perturbed - F_original)))
        }
        
        return results
        
    except Exception as e:
        logger.error(f"Error analyzing perturbation recovery: {str(e)}")
        return {}

def plot_recovery_analysis(results: Dict, output_path: Path):
    """Create visualization of recovery analysis with selectability."""
    try:
        plt.figure(figsize=(15, 10))
        
        # Plot selectability evolution
        plt.subplot(221)
        plt.plot(results['selectability']['time_series'], 
                label='Actual', alpha=0.6, color='blue')
        plt.axhline(y=results['selectability']['optimal'], 
                   color='r', linestyle='--', 
                   label='Optimal')
        plt.title('Selectability Evolution')
        plt.xlabel('Time Steps')
        plt.ylabel('Selectability')
        plt.legend(loc='best')
        
        # Plot recovery metric
        plt.subplot(222)
        plt.plot(results['recovery']['metric'], color='g', 
                label='Recovery Metric', alpha=0.6)
        plt.axhline(y=results['recovery']['index'], 
                   color='r', linestyle='--',
                   label=f"Recovery Index: {results['recovery']['index']:.3f}")
        plt.title('Recovery Metric')
        plt.xlabel('Time Steps')
        plt.ylabel('Recovery')
        plt.legend(loc='best')
        
        # Plot free energy difference
        plt.subplot(223)
        plt.plot(np.array(results['free_energy']['perturbed']) - 
                np.array(results['free_energy']['original']),
                label='ΔF', color='purple', alpha=0.6)
        plt.title('Free Energy Difference\n(Perturbed - Original)')
        plt.xlabel('Time Steps')
        plt.ylabel('ΔF')
        plt.legend(loc='best')
        
        # Plot steady-state distribution
        plt.subplot(224)
        steady_state = results['selectability']['steady_state']
        legend_elements = []
        
        if isinstance(steady_state, dict) and 'distribution' in steady_state and 'bin_edges' in steady_state:
            # Get distribution and bin edges
            dist = np.array(steady_state['distribution'])
            edges = np.array(steady_state['bin_edges'])
            
            # Plot as histogram-like data
            centers = (edges[:-1] + edges[1:]) / 2
            plt.bar(centers, dist, width=np.diff(edges)[0], alpha=0.6,
                   color='blue', label='Distribution')
            legend_elements.append(('Distribution', 'blue', '-'))
            
            # Add statistics if available
            if 'statistics' in steady_state:
                stats = steady_state['statistics']
                if 'mean' in stats:
                    plt.axvline(stats['mean'], color='r', linestyle='--')
                    legend_elements.append((f"Mean: {stats['mean']:.3f}", 'red', '--'))
                if 'variance' in stats:
                    std = np.sqrt(stats['variance'])
                    plt.axvline(stats['mean'] + std, color='g', linestyle=':')
                    plt.axvline(stats['mean'] - std, color='g', linestyle=':')
                    legend_elements.append((f"±σ: {std:.3f}", 'green', ':'))
            
            # Create legend with collected elements
            if legend_elements:
                labels, colors, linestyles = zip(*legend_elements)
                custom_lines = [plt.Line2D([0], [0], color=c, linestyle=ls) 
                              for c, ls in zip(colors, linestyles)]
                plt.legend(custom_lines, labels, loc='best')
        else:
            plt.text(0.5, 0.5, 'No steady state distribution data available',
                    ha='center', va='center', transform=plt.gca().transAxes)
            
        plt.title('Steady-State Distribution')
        plt.xlabel('State Value')
        plt.ylabel('Probability')
        
        # Adjust layout and save
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        logger.error(f"Error plotting recovery analysis: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

def _neighbor_weights(graph_matrix: np.ndarray) -> np.ndarray:
    neighbors = graph_matrix > 0
    degree = neighbors.sum(axis=1, keepdims=True)
    # An isolated node retains its state in the deterministic transition.
    return np.divide(neighbors, degree, out=np.eye(len(neighbors)), where=degree > 0)


def _replay_topology(graph_matrix: np.ndarray, perturbed_graph: np.ndarray,
                     node_values: np.ndarray) -> np.ndarray:
    """Reuse the producer's transition with observed step residuals held fixed."""
    original_weights = _neighbor_weights(graph_matrix)
    perturbed_weights = _neighbor_weights(perturbed_graph)
    original_drift = 0.8 * node_values[:-1] + 0.2 * (node_values[:-1] @ original_weights.T)
    residuals = node_values[1:] - original_drift
    replay = np.empty_like(node_values, dtype=float)
    replay[0] = node_values[0]
    for step, residual in enumerate(residuals, start=1):
        previous = replay[step - 1]
        drift = 0.8 * previous + 0.2 * (perturbed_weights @ previous)
        replay[step] = np.clip(drift + residual, 0.0, 1.0)
    return replay


def run_counterfactual_simulation(config: PerturbationConfig,
                                graph_matrix: np.ndarray,
                                node_values: np.ndarray,
                                rng: Optional[np.random.Generator] = None) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Run counterfactual simulation with selectability-enhanced perturbation."""
    try:
        # Initialize analyzer
        analyzer = SelectabilityAnalyzer(
            beta=config.beta,
            gamma=config.gamma,
            temperature=config.T,
            learning_rate=config.eta,
            noise_scale=config.sigma
        )
        
        # Make copies to avoid modifying originals
        rng = rng if rng is not None else np.random.default_rng(config.seed)
        perturbed_graph = graph_matrix.copy()
        perturbed_values = node_values.astype(float, copy=True)
        
        # Calculate initial selectability
        F_initial = np.sum(np.abs(np.diff(node_values, axis=0)), axis=1)
        S_initial = calculate_selectability_metric(
            node_values=node_values,
            free_energy=F_initial,
            analyzer=analyzer
        )
        
        # Apply perturbation based on type
        if config.type == 'topology' or config.type == 'combined':
            # Visit each undirected edge once, including edges between two targets.
            rows, cols = np.triu_indices(len(perturbed_graph), k=1)
            eligible = np.isin(rows, config.target_nodes) | np.isin(cols, config.target_nodes)
            rows, cols = rows[eligible], cols[eligible]
            changed = rng.random(len(rows)) < config.magnitude
            rows, cols = rows[changed], cols[changed]
            perturbed_graph[rows, cols] = perturbed_graph[rows, cols] <= 0
            perturbed_graph[cols, rows] = perturbed_graph[rows, cols]
            if rows.size:
                perturbed_values = _replay_topology(graph_matrix, perturbed_graph, node_values)
                
        if config.type == 'dynamics' or config.type == 'combined':
            # Add noise to node dynamics
            for node in config.target_nodes:
                noise = config.magnitude * rng.standard_normal(len(perturbed_values))
                perturbed_values[:, node] += noise
                
        if not np.array_equal(perturbed_values[-1], node_values[-1]):
            perturbed_values[-1] += calculate_adaptive_perturbation(
                current_state=perturbed_values[-1],
                optimal_state=node_values[-1],
                selectability=S_initial,
                config=config,
                analyzer=analyzer
            )
        
        return perturbed_graph, perturbed_values
        
    except Exception as e:
        logger.error(f"Error in counterfactual simulation: {str(e)}")
        return None, None

def validate_simulation_data(data: dict) -> tuple[bool, str]:
    """Validate simulation data structure."""
    if not isinstance(data, dict):
        return False, "Data is not a dictionary"
    
    # Check if data is nested
    if 'simulation_data' in data:
        data = data['simulation_data']
    if not isinstance(data, dict):
        return False, "simulation_data is not a dictionary"
    
    # Check required fields with alternative names
    required_fields = {
        'node_values': ['node_values'],
        'adjacency_matrix': ['adjacency_matrix', 'graph_matrix']  # Accept either name
    }
    
    missing = []
    for field, alternatives in required_fields.items():
        if not any(alt in data for alt in alternatives):
            missing.append(field)
    
    if missing:
        return False, f"Missing required fields: {missing}"
    
    # Validate data types
    try:
        node_values = np.array(data['node_values'])
        # Get matrix using either name
        matrix_key = 'graph_matrix' if 'graph_matrix' in data else 'adjacency_matrix'
        adj_matrix = np.array(data[matrix_key])
        
        if len(node_values.shape) != 2:
            return False, f"Invalid node_values shape: {node_values.shape}"
            
        if len(adj_matrix.shape) != 2 or adj_matrix.shape[0] != adj_matrix.shape[1]:
            return False, f"Invalid {matrix_key} shape: {adj_matrix.shape}"
        if not node_values.size or not adj_matrix.size or node_values.shape[1] != adj_matrix.shape[0]:
            return False, "Empty or mismatched node/graph dimensions"
        if not np.issubdtype(node_values.dtype, np.number) or not np.issubdtype(adj_matrix.dtype, np.number):
            return False, "Simulation arrays must be numeric"
        if not np.isfinite(node_values).all() or not np.isfinite(adj_matrix).all():
            return False, "Simulation arrays must be finite"
            
    except Exception as e:
        return False, f"Error converting data to arrays: {str(e)}"
    
    return True, "Data valid"

def extract_simulation_params(filename: Path) -> Dict:
    """Extract simulation parameters from filename."""
    try:
        # Initialize parameters
        params = {'p': None, 'n': None}
        
        # Extract base filename without extension and path
        base_name = filename.stem
        
        # Split into parts and look for parameters
        parts = base_name.split('_')
        for part in parts:
            # Extract probability parameter
            if part.startswith('p'):
                try:
                    p_val = float(part[1:])
                    if 0 <= p_val <= 1:
                        params['p'] = p_val
                except ValueError:
                    continue
            
            # Extract node count parameter
            elif part.startswith('n'):
                try:
                    n_val = int(part[1:])
                    if n_val > 0:
                        params['n'] = n_val
                except ValueError:
                    continue
        
        # Validate parameters
        if params['p'] is None:
            raise ValueError(f"Could not extract valid probability from filename: {base_name}")
        if params['n'] is None:
            raise ValueError(f"Could not extract valid node count from filename: {base_name}")
            
        return params
        
    except Exception as e:
        raise ValueError(f"Error extracting parameters from {filename}: {str(e)}")

def load_network_data(simulation_files) -> Dict:
    """Load explicitly selected simulation inputs without silently dropping failures."""
    try:
        network_data = {}
        
        if not simulation_files:
            raise ValueError("No simulation files selected")
            
        for sim_file in simulation_files:
            try:
                # Load data
                with open(sim_file, 'r') as f:
                    raw_data = json.load(f)
                
                # Validate data structure
                valid, message = validate_simulation_data(raw_data)
                if not valid:
                    raise ValueError(f"Invalid data in {sim_file}: {message}")
                
                # Extract data from nested structure if necessary
                if 'simulation_data' in raw_data:
                    raw_data = raw_data['simulation_data']
                
                # Get matrix key
                matrix_key = 'graph_matrix' if 'graph_matrix' in raw_data else 'adjacency_matrix'
                logger.info(f"Using {matrix_key} from {sim_file}")
                
                # Convert data to numpy arrays
                try:
                    node_values = np.array(raw_data['node_values'])
                    graph_matrix = np.array(raw_data[matrix_key])
                    
                    # Validate array dimensions
                    if len(node_values.shape) != 2:
                        raise ValueError(f"Invalid node_values shape: {node_values.shape}")
                        
                    if len(graph_matrix.shape) != 2 or graph_matrix.shape[0] != graph_matrix.shape[1]:
                        raise ValueError(f"Invalid {matrix_key} shape: {graph_matrix.shape}")
                        
                except Exception as e:
                    logger.error(f"Error converting data to arrays: {str(e)}")
                    raise
                
                # Extract parameters from filename
                try:
                    params = extract_simulation_params(sim_file)
                except ValueError as e:
                    logger.error(str(e))
                    raise
                
                # Calculate network properties
                G = nx.from_numpy_array(graph_matrix)
                avg_degree = np.mean(np.sum(graph_matrix, axis=1))
                clustering = nx.average_clustering(G)
                
                # Store data with enhanced network metrics
                key = f"p{params['p']:.2f}_n{params['n']}"
                network_data[key] = {
                    'node_values': node_values,
                    'graph_matrix': graph_matrix,
                    'p': params['p'],
                    'n': params['n'],
                    'avg_degree': float(avg_degree),
                    'clustering': float(clustering),
                    'density': nx.density(G),
                    'components': nx.number_connected_components(G)
                }
                
                logger.info(f"Successfully loaded data from {sim_file}")
                logger.info(f"Network properties: avg_degree={avg_degree:.2f}, clustering={clustering:.2f}")
                
            except Exception as e:
                logger.error(f"Error processing {sim_file}: {str(e)}")
                logger.error(f"Traceback: {traceback.format_exc()}")
                raise
                
        if not network_data:
            logger.error("No valid network data could be loaded")
        else:
            logger.info(f"Successfully loaded {len(network_data)} network configurations")
            
        return network_data
        
    except Exception as e:
        logger.error(f"Error loading network data: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        raise

def analyze_network_data(network_data: Dict, base_output_dir: Path) -> list:
    """Run the existing sweep in a fresh item's directory; preserve science choices."""
    try:
        # Define parameter sweeps
        perturbation_types = ['topology', 'dynamics', 'combined']
        perturbation_magnitudes = [0.05, 0.1]
        temperatures = [0.5, 1.0]
        betas = [0.5, 1.0]
        gammas = [0.5, 1.0]
        
        # Store results for comparative analysis
        comparative_results = {
            'type_comparison': {},
            'magnitude_comparison': {},
            'parameter_sensitivity': {}
        }
            
        # Run analysis for each network configuration and parameter combination
        for key, data in network_data.items():
            logger.info(f"\nAnalyzing network configuration: {key}")
            
            try:
                # Create config-specific output directory
                base_config_dir = base_output_dir / key / "perturbation_analysis"
                base_config_dir.mkdir(parents=True, exist_ok=True)
                logger.info(f"Base output directory for {key}: {base_config_dir}")
                
                # Sweep over perturbation types
                for p_type in perturbation_types:
                    type_results = []
                    logger.info(f"\nAnalyzing perturbation type: {p_type}")
                    
                    # Sweep over magnitudes
                    for magnitude in perturbation_magnitudes:
                        logger.info(f"Testing magnitude: {magnitude}")
                        
                        # Sweep over temperatures
                        for T in temperatures:
                            # Sweep over exploration-exploitation trade-off
                            for beta in betas:
                                # Sweep over complexity scaling
                                for gamma in gammas:
                                    # Create parameter-specific directory
                                    param_str = f"type_{p_type}_mag_{magnitude}_T_{T}_beta_{beta}_gamma_{gamma}"
                                    output_dir = base_config_dir / param_str
                                    output_dir.mkdir(parents=True, exist_ok=True)
                                    
                                    # Create config
                                    config = PerturbationConfig(
                                        p=data['p'],
                                        n=data['n'],
                                        target_nodes=list(range(data['n'])),
                                        type=p_type,
                                        magnitude=magnitude,
                                        T=T,
                                        beta=beta,
                                        gamma=gamma,
                                        eta=0.1,
                                        sigma=0.01
                                    )
                                    
                                    # Run multiple trials for statistical significance
                                    n_trials = 3
                                    trial_results = []
                                    rng = np.random.default_rng(config.seed)
                                    
                                    for trial in range(n_trials):
                                        logger.info(f"Running trial {trial + 1}/{n_trials} for {param_str}")
                                        
                                        # Run counterfactual simulation
                                        perturbed_graph, perturbed_values = run_counterfactual_simulation(
                                            config,
                                            data['graph_matrix'],
                                            data['node_values'],
                                            rng=rng
                                        )
                                        
                                        if perturbed_graph is None or perturbed_values is None:
                                            raise RuntimeError(f"Failed trial {trial + 1} for {param_str}")
                                            
                                        # Analyze recovery
                                        results = analyze_perturbation_recovery(
                                            data['node_values'],
                                            perturbed_values,
                                            perturbed_graph,
                                            config
                                        )
                                        
                                        if results:
                                            trial_results.append(results)
                                        else:
                                            raise ValueError(f"No recovery results for trial {trial + 1}")
                                    
                                    if trial_results:
                                        # Average results across trials
                                        avg_results = {
                                            'selectability': {
                                                'mean': np.mean([r['selectability']['mean'] for r in trial_results]),
                                                'variance': np.mean([r['selectability']['variance'] for r in trial_results]),
                                                'max_achieved': np.mean([r['selectability']['max_achieved'] for r in trial_results]),
                                                'time_series': np.mean([r['selectability']['time_series'] for r in trial_results], axis=0).tolist(),
                                                'optimal': np.mean([r['selectability']['optimal'] for r in trial_results])
                                            },
                                            'recovery': {
                                                'index': np.mean([r['recovery']['index'] for r in trial_results]),
                                                'final': np.mean([r['recovery']['final'] for r in trial_results]),
                                                'metric': np.mean([r['recovery']['metric'] for r in trial_results], axis=0).tolist()
                                            },
                                            'free_energy': {
                                                'difference': np.mean([r['free_energy']['difference'] for r in trial_results]),
                                                'original': np.mean([r['free_energy']['original'] for r in trial_results], axis=0).tolist(),
                                                'perturbed': np.mean([r['free_energy']['perturbed'] for r in trial_results], axis=0).tolist()
                                            },
                                            'parameters': {
                                                'type': p_type,
                                                'magnitude': magnitude,
                                                'T': T,
                                                'beta': beta,
                                                'gamma': gamma
                                            }
                                        }
                                        
                                        # Add steady state distribution if available
                                        if all('steady_state' in r['selectability'] for r in trial_results):
                                            # Average the distributions if they exist
                                            distributions = []
                                            bin_edges = None
                                            stats = {'mean': [], 'variance': []}
                                            
                                            for r in trial_results:
                                                ss = r['selectability']['steady_state']
                                                if isinstance(ss, dict) and 'distribution' in ss:
                                                    distributions.append(ss['distribution'])
                                                    if bin_edges is None:
                                                        bin_edges = ss['bin_edges']
                                                    if 'statistics' in ss:
                                                        stats['mean'].append(ss['statistics'].get('mean', 0))
                                                        stats['variance'].append(ss['statistics'].get('variance', 0))
                                            
                                            if distributions:
                                                avg_results['selectability']['steady_state'] = {
                                                    'distribution': np.mean(distributions, axis=0).tolist(),
                                                    'bin_edges': bin_edges,
                                                    'statistics': {
                                                        'mean': float(np.mean(stats['mean'])) if stats['mean'] else 0.0,
                                                        'variance': float(np.mean(stats['variance'])) if stats['variance'] else 0.0
                                                    }
                                                }
                                        
                                        # Save averaged results
                                        results_dir = output_dir / "results"
                                        results_dir.mkdir(exist_ok=True)
                                        
                                        output_path = results_dir / "averaged_recovery_analysis.json"
                                        with open(output_path, 'w') as f:
                                            json.dump(avg_results, f, indent=2)
                                        
                                        # Create visualization of averaged results
                                        plots_dir = output_dir / "plots"
                                        plots_dir.mkdir(exist_ok=True)
                                        plot_path = plots_dir / "averaged_recovery_plot.png"
                                        plot_recovery_analysis(avg_results, plot_path)
                                        
                                        # Store for comparative analysis
                                        type_results.append(avg_results)
                                        
                                        # Update comparative results
                                        if p_type not in comparative_results['type_comparison']:
                                            comparative_results['type_comparison'][p_type] = []
                                        comparative_results['type_comparison'][p_type].append(avg_results)
                                        
                                        if magnitude not in comparative_results['magnitude_comparison']:
                                            comparative_results['magnitude_comparison'][magnitude] = []
                                        comparative_results['magnitude_comparison'][magnitude].append(avg_results)
                                        
                                        param_key = f"T_{T}_beta_{beta}_gamma_{gamma}"
                                        if param_key not in comparative_results['parameter_sensitivity']:
                                            comparative_results['parameter_sensitivity'][param_key] = []
                                        comparative_results['parameter_sensitivity'][param_key].append(avg_results)
                
                # Save comparative analysis
                comparative_dir = base_config_dir / "comparative_analysis"
                comparative_dir.mkdir(exist_ok=True)
                
                with open(comparative_dir / "comparative_results.json", 'w') as f:
                    json.dump(comparative_results, f, indent=2)
                
                # Create comparative visualizations
                plot_comparative_analysis(comparative_results, comparative_dir)
                
            except Exception as e:
                logger.error(f"Error analyzing network {key}: {str(e)}")
                logger.error(f"Traceback: {traceback.format_exc()}")
                raise
        
        return completed_artifacts(base_output_dir)
        
    except Exception as e:
        logger.error(f"Fatal error in perturbation recovery analysis: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        raise

def plot_comparative_analysis(results: Dict, output_dir: Path):
    """Create comparative visualizations across different conditions."""
    try:
        # Plot comparison across perturbation types
        plt.figure(figsize=(15, 10))
        
        # Recovery index by perturbation type
        plt.subplot(221)
        by_type = results['type_comparison']
        for position, trials in enumerate(by_type.values()):
            recovery_indices = [r['recovery']['index'] for r in trials]
            plt.boxplot(recovery_indices, positions=[position])
        plt.xticks(range(len(by_type)), list(by_type))
        plt.title('Recovery Index by Perturbation Type')
        plt.ylabel('Recovery Index')
        
        # Selectability by magnitude
        plt.subplot(222)
        by_magnitude = results['magnitude_comparison']
        for position, trials in enumerate(by_magnitude.values()):
            selectabilities = [r['selectability']['max_achieved'] for r in trials]
            plt.boxplot(selectabilities, positions=[position])
        plt.xticks(range(len(by_magnitude)), [str(magnitude) for magnitude in by_magnitude])
        plt.title('Max Achieved Selectability by Perturbation Magnitude')
        plt.ylabel('Max Selectability')
        
        # Parameter sensitivity
        plt.subplot(223)
        param_keys = list(results['parameter_sensitivity'].keys())
        recovery_by_param = [
            [r['recovery']['index'] for r in results['parameter_sensitivity'][key]]
            for key in param_keys
        ]
        plt.boxplot(recovery_by_param)
        plt.title('Recovery Index Sensitivity to Parameters')
        plt.xticks(range(1, len(param_keys) + 1), [k.replace('_', '\n') for k in param_keys], rotation=45)
        plt.ylabel('Recovery Index')
        
        # Free energy differences
        plt.subplot(224)
        for position, trials in enumerate(by_type.values()):
            energy_diffs = [r['free_energy']['difference'] for r in trials]
            plt.boxplot(energy_diffs, positions=[position])
        plt.xticks(range(len(by_type)), list(by_type))
        plt.title('Free Energy Differences by Perturbation Type')
        plt.ylabel('ΔF')
        
        plt.tight_layout()
        plt.savefig(output_dir / "comparative_analysis.png", dpi=300, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        logger.error(f"Error creating comparative analysis plots: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

def main(output_root=None, input_files=None):
    def process(sim_file, directory):
        data = load_network_data([sim_file])
        if not data:
            raise ValueError(f"No valid network data in {sim_file}")
        return analyze_network_data(data, directory)

    return run_stage(
        "recovery", lambda: simulation_inputs(input_files), process,
        output_root, ("P1", "P2", "P4", "P5", "P6"),
    )


if __name__ == "__main__":
    sys.exit(stage_cli(main))
