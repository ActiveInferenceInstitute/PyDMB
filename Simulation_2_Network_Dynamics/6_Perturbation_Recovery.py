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
    calculate_selectability_derivative,
    calculate_optimal_selectability,
    calculate_steady_state_distribution
)
from Methods.information_theory.estimators import calculate_mutual_information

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
                                 beta: float = 1.0,
                                 T: float = 1.0,
                                 C: float = 1.0,
                                 gamma: float = 1.0) -> np.ndarray:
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
        
        # Calculate selectability
        S = -np.sum(q * np.log(G)) + beta * kl_div
        
        # Scale by complexity
        S = S * np.power(C, gamma)
        
        # Ensure bounds
        S = np.clip(S, 0, beta)
        
        return S
        
    except Exception as e:
        logger.error(f"Error calculating selectability metric: {str(e)}")
        return 0.0

def calculate_recovery_metric(node_values: np.ndarray,
                            free_energy: np.ndarray,
                            config: PerturbationConfig) -> Tuple[np.ndarray, float]:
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
            
            # Calculate selectability for this window
            selectability[t] = calculate_selectability_metric(
                node_values=window,
                free_energy=window_energy,
                beta=config.beta,
                T=config.T,
                C=config.p,  # Use connection probability as complexity
                gamma=config.gamma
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
                                  config: PerturbationConfig) -> np.ndarray:
    """Calculate adaptive perturbation using the extended framework.
    
    u(t) = -K(t)∇F(x(t)) - γ(t)H(x(t)) + σ(t)S(x(t))
    """
    try:
        # Calculate free energy gradient
        delta_F = current_state - optimal_state
        
        # Calculate Hessian term (using finite differences)
        H = np.gradient(np.gradient(delta_F))
        
        # Calculate selectability term
        S = calculate_selectability_derivative(
            delta_F=np.mean(delta_F),
            T=config.T,
            C=config.p,  # Use connection probability as complexity
            beta=config.beta,
            gamma=config.gamma
        )
        
        # Adaptive gains
        K = config.eta * (1 - np.mean(delta_F)**2)
        gamma = config.eta * (1 - np.exp(-config.beta * np.mean(np.abs(H))))
        sigma = config.sigma * (1 - np.exp(-config.beta * np.abs(S)))
        
        # Combine terms with selectability enhancement
        u = -K * delta_F - gamma * H + sigma * S
        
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
        
        # Calculate network complexity
        C = np.mean(np.sum(graph_matrix, axis=1))  # Average degree as complexity
        
        # Calculate free energy for both trajectories
        F_original = np.sum(np.abs(np.diff(original_values, axis=0)), axis=1)
        F_perturbed = np.sum(np.abs(np.diff(perturbed_values, axis=0)), axis=1)
        
        # Calculate recovery metrics
        recovery_metric, selectability, R = calculate_recovery_metric(
            perturbed_values,
            F_perturbed,
            config
        )
        
        # Calculate steady-state distribution
        S_optimal = calculate_optimal_selectability(
            F=np.mean(F_perturbed),
            T=config.T,
            C=C,
            beta=config.beta,
            gamma=config.gamma
        )
        P_steady = calculate_steady_state_distribution(
            S=selectability,
            S_optimal=np.full_like(selectability, S_optimal),
            eta=config.eta,
            sigma=config.sigma
        )
        
        # Store results
        results['selectability'] = {
            'time_series': selectability.tolist(),
            'optimal': float(S_optimal),
            'steady_state': P_steady.tolist()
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
                label='Actual', alpha=0.6)
        plt.axhline(y=results['selectability']['optimal'], 
                   color='r', linestyle='--', 
                   label='Optimal')
        plt.title('Selectability Evolution')
        plt.xlabel('Time')
        plt.ylabel('Selectability')
        plt.legend()
        
        # Plot recovery metric
        plt.subplot(222)
        plt.plot(results['recovery']['metric'], color='g')
        plt.axhline(y=results['recovery']['index'], 
                   color='g', linestyle='--',
                   label=f"Recovery Index: {results['recovery']['index']:.3f}")
        plt.title('Recovery Metric')
        plt.xlabel('Time')
        plt.ylabel('Recovery')
        plt.legend()
        
        # Plot free energy difference
        plt.subplot(223)
        plt.plot(np.array(results['free_energy']['perturbed']) - 
                np.array(results['free_energy']['original']))
        plt.title('Free Energy Difference\n(Perturbed - Original)')
        plt.xlabel('Time')
        plt.ylabel('ΔF')
        
        # Plot steady-state distribution
        plt.subplot(224)
        plt.plot(results['selectability']['steady_state'])
        plt.title('Steady-State Distribution')
        plt.xlabel('State')
        plt.ylabel('Probability')
        
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()
        
    except Exception as e:
        logger.error(f"Error plotting recovery analysis: {str(e)}")

def run_counterfactual_simulation(config: PerturbationConfig,
                                graph_matrix: np.ndarray,
                                node_values: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Run counterfactual simulation with selectability-enhanced perturbation."""
    try:
        # Make copies to avoid modifying originals
        perturbed_graph = graph_matrix.copy()
        perturbed_values = node_values.copy()
        
        # Calculate initial selectability
        F_initial = np.sum(np.abs(np.diff(node_values, axis=0)), axis=1)
        S_initial = calculate_selectability_metric(
            node_values=node_values,
            free_energy=F_initial,
            beta=config.beta,
            T=config.T,
            C=config.p,
            gamma=config.gamma
        )
        
        # Apply perturbation based on type
        if config.type == 'topology' or config.type == 'combined':
            # Randomly modify connections for target nodes
            for node in config.target_nodes:
                mask = np.random.random(len(perturbed_graph)) < config.magnitude
                perturbed_graph[node, mask] = 1 - perturbed_graph[node, mask]
                perturbed_graph[mask, node] = perturbed_graph[node, mask]  # Maintain symmetry
                
        if config.type == 'dynamics' or config.type == 'combined':
            # Add noise to node dynamics
            for node in config.target_nodes:
                noise = config.magnitude * np.random.randn(len(perturbed_values))
                perturbed_values[:, node] += noise
                
        # Calculate adaptive perturbation with selectability
        u = calculate_adaptive_perturbation(
            current_state=perturbed_values[-1],
            optimal_state=node_values[-1],
            selectability=S_initial,
            config=config
        )
        
        # Apply adaptive correction
        perturbed_values[-1] += u
        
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

def load_network_data(input_dir: Path) -> Dict:
    """Load network data from simulation outputs."""
    try:
        network_data = {}
        simulation_files = list(input_dir.glob("simulation_results_*.json"))
        
        if not simulation_files:
            logger.error("No simulation files found")
            return {}
            
        for sim_file in simulation_files:
            try:
                # Load data
                with open(sim_file, 'r') as f:
                    raw_data = json.load(f)
                
                # Validate data structure
                valid, message = validate_simulation_data(raw_data)
                if not valid:
                    logger.error(f"Invalid data in {sim_file}: {message}")
                    continue
                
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
                        logger.error(f"Invalid node_values shape: {node_values.shape}")
                        continue
                        
                    if len(graph_matrix.shape) != 2 or graph_matrix.shape[0] != graph_matrix.shape[1]:
                        logger.error(f"Invalid {matrix_key} shape: {graph_matrix.shape}")
                        continue
                        
                except Exception as e:
                    logger.error(f"Error converting data to arrays: {str(e)}")
                    continue
                
                # Extract parameters from filename
                try:
                    params = extract_simulation_params(sim_file)
                except ValueError as e:
                    logger.error(str(e))
                    continue
                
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
                continue
                
        if not network_data:
            logger.error("No valid network data could be loaded")
        else:
            logger.info(f"Successfully loaded {len(network_data)} network configurations")
            
        return network_data
        
    except Exception as e:
        logger.error(f"Error loading network data: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return {}

def main():
    """Main function to run perturbation recovery analysis."""
    try:
        # Set up directories
        input_dir = Path(__file__).parent / "Outputs" / "simulation_outputs"
        base_output_dir = Path(__file__).parent / "Outputs" / "analysis_outputs"
        
        # Validate input directory
        if not input_dir.exists():
            logger.error(f"Input directory not found: {input_dir}")
            return 1
            
        # Load network data
        logger.info(f"Loading network data from {input_dir}")
        network_data = load_network_data(input_dir)
        
        if not network_data:
            logger.error("Failed to load any valid network data")
            return 1
            
        # Run analysis for each network configuration
        for key, data in network_data.items():
            logger.info(f"\nAnalyzing network configuration: {key}")
            
            try:
                # Create config-specific output directory
                output_dir = base_output_dir / key / "perturbation_analysis"
                output_dir.mkdir(parents=True, exist_ok=True)
                logger.info(f"Output directory for {key}: {output_dir}")
                
                # Create config
                config = PerturbationConfig(
                    p=data['p'],
                    n=data['n'],
                    target_nodes=list(range(data['n'])),
                    type='combined',
                    magnitude=0.1,
                    T=1.0,
                    beta=1.0,
                    gamma=1.0,
                    eta=0.1,
                    sigma=0.01
                )
                
                # Run counterfactual simulation
                logger.info("Running counterfactual simulation...")
                perturbed_graph, perturbed_values = run_counterfactual_simulation(
                    config,
                    data['graph_matrix'],
                    data['node_values']
                )
                
                if perturbed_graph is None or perturbed_values is None:
                    logger.error(f"Failed to run simulation for {key}")
                    continue
                    
                # Analyze recovery
                logger.info("Analyzing recovery patterns...")
                results = analyze_perturbation_recovery(
                    data['node_values'],
                    perturbed_values,
                    data['graph_matrix'],
                    config
                )
                
                if not results:
                    logger.error(f"Failed to analyze recovery for {key}")
                    continue
                    
                # Save results with updated paths
                results_dir = output_dir / "results"
                plots_dir = output_dir / "plots"
                results_dir.mkdir(exist_ok=True)
                plots_dir.mkdir(exist_ok=True)
                
                # Save analysis results
                output_path = results_dir / "recovery_analysis.json"
                with open(output_path, 'w') as f:
                    json.dump(results, f, indent=2)
                logger.info(f"Saved analysis results to {output_path}")
                
                # Create visualization
                plot_path = plots_dir / "recovery_plot.png"
                plot_recovery_analysis(results, plot_path)
                logger.info(f"Saved visualization to {plot_path}")
                
            except Exception as e:
                logger.error(f"Error analyzing network {key}: {str(e)}")
                continue
        
        logger.info("\nPerturbation recovery analysis complete")
        return 0
        
    except Exception as e:
        logger.error(f"Fatal error in perturbation recovery analysis: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return 1

if __name__ == "__main__":
    sys.exit(main())
