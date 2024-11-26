"""Selectability Analysis Script"""
import sys
from pathlib import Path
import numpy as np
import logging
import json
import time
import traceback
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Set

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from Methods.markov_blanket_methods import MarkovBlanket
from Methods.data_loading import load_and_validate_data, extract_simulation_params
from Methods.analysis_utils import convert_to_serializable

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Define directories
INPUT_DIR = Path(__file__).parent / "Outputs" / "simulation_outputs"
OUTPUT_DIR = Path(__file__).parent / "Outputs" / "analysis_outputs"

def calculate_optimal_selectability(F: float, T: float, C: float, 
                                  beta: float, gamma: float) -> float:
    """Calculate optimal selectability value."""
    try:
        # Optimal selectability based on free energy and complexity
        S_opt = beta * np.power(C, gamma) * np.exp(-F / (T + 1e-10))
        return float(np.clip(S_opt, 0, beta))
    except Exception as e:
        logger.error(f"Error calculating optimal selectability: {str(e)}")
        return 0.0

def calculate_selectability_evolution(S_current: float, F: float, T: float,
                                    C: float, beta: float, gamma: float) -> float:
    """Calculate evolution of selectability."""
    try:
        # Calculate target selectability
        S_target = calculate_optimal_selectability(F, T, C, beta, gamma)
        
        # Relaxation parameter (can be adjusted)
        alpha = 0.1
        
        # Evolution equation with relaxation
        S_new = S_current + alpha * (S_target - S_current)
        
        return float(np.clip(S_new, 0, beta))
    except Exception as e:
        logger.error(f"Error calculating selectability evolution: {str(e)}")
        return 0.0

def calculate_selectability_derivative(dF: float, T: float, C: float,
                                     beta: float, gamma: float) -> float:
    """Calculate derivative of selectability with respect to free energy."""
    try:
        # Derivative of selectability with respect to free energy
        dS = -beta * np.power(C, gamma) * np.exp(-dF / (T + 1e-10)) / (T + 1e-10)
        return float(dS)
    except Exception as e:
        logger.error(f"Error calculating selectability derivative: {str(e)}")
        return 0.0

def calculate_steady_state_distribution(S: np.ndarray, S_optimal: np.ndarray,
                                      eta: float = 0.1, sigma: float = 0.01) -> np.ndarray:
    """Calculate steady-state distribution of selectability states."""
    try:
        # Number of bins for distribution
        n_bins = min(len(S) // 10, 50)
        
        # Calculate histogram of actual vs optimal selectability
        hist, _ = np.histogram(np.abs(S - S_optimal), bins=n_bins, density=True)
        
        # Add noise for numerical stability
        P = hist + sigma
        P = P / np.sum(P)  # Normalize
        
        # Iterate to find steady state (simple fixed point iteration)
        for _ in range(100):
            P_new = P + eta * (P - np.roll(P, 1))
            P_new = P_new / np.sum(P_new)
            if np.allclose(P, P_new, rtol=1e-6):
                break
            P = P_new
            
        return P
    except Exception as e:
        logger.error(f"Error calculating steady state distribution: {str(e)}")
        return np.array([])

def analyze_node_selectability(node_values: np.ndarray,
                             graph_matrix: np.ndarray, 
                             node: int,
                             blanket: Dict[str, Set[int]],
                             T: float = 1.0,
                             beta: float = 1.0, 
                             gamma: float = 1.0) -> Dict:
    """Analyze selectability for a specific node and its blanket using VFE framework."""
    try:
        results = {}
        min_points = 10
        
        # Validate inputs
        if not isinstance(node_values, np.ndarray) or not isinstance(graph_matrix, np.ndarray):
            raise ValueError("node_values and graph_matrix must be numpy arrays")
            
        if node < 0 or node >= node_values.shape[1]:
            raise ValueError(f"Invalid node index {node}")
            
        # Get node dynamics
        node_dynamics = node_values[:, node]
        if len(node_dynamics) < min_points:
            logger.warning(f"Insufficient data points for node {node}")
            return {}
            
        # Get blanket nodes (combine internal and external)
        blanket_nodes = list(blanket.get('internal', set()) | blanket.get('external', set()))
        
        # Calculate free energy proxy (using local prediction error)
        delta_F = np.abs(np.diff(node_dynamics))
        F = np.cumsum(delta_F)  # Accumulate free energy changes
        
        # Calculate complexity measure C (using local network structure)
        k = np.sum(graph_matrix[node])  # node degree
        C = k / len(graph_matrix)  # normalized complexity
        
        # Initialize selectability arrays
        S = np.zeros(len(node_dynamics))
        S_optimal = np.zeros(len(node_dynamics))
        
        # Calculate initial selectability
        S[0] = calculate_optimal_selectability(F[0], T, C, beta, gamma)
        
        # Evolution of selectability
        for t in range(1, len(node_dynamics)):
            S[t] = calculate_selectability_evolution(
                S_current=S[t-1],
                F=F[t-1],
                T=T,
                C=C,
                beta=beta,
                gamma=gamma
            )
            S_optimal[t] = calculate_optimal_selectability(F[t-1], T, C, beta, gamma)
        
        # Calculate steady-state distribution
        P_steady = calculate_steady_state_distribution(S, S_optimal, eta=0.1, sigma=0.01)
        
        # Store results
        results['selectability'] = {
            'time_series': S.tolist(),
            'optimal': S_optimal.tolist(),
            'steady_state': P_steady.tolist(),
            'mean': float(np.mean(S)),
            'variance': float(np.var(S)),
            'max_achieved': float(np.max(S)),
            'theoretical_max': float(beta * np.power(C, gamma))
        }
        
        # Calculate selectability derivative statistics
        derivatives = np.array([
            calculate_selectability_derivative(dF, T, C, beta, gamma)
            for dF in delta_F
        ])
        
        results['derivatives'] = {
            'mean': float(np.mean(derivatives)),
            'std': float(np.std(derivatives)),
            'max': float(np.max(derivatives)),
            'min': float(np.min(derivatives))
        }
        
        # Analyze blanket if available
        if blanket_nodes:
            try:
                blanket_dynamics = node_values[:, blanket_nodes]
                blanket_mean = np.mean(blanket_dynamics, axis=1)
                
                # Calculate blanket free energy and complexity
                blanket_dF = np.abs(np.diff(blanket_mean))
                blanket_F = np.cumsum(blanket_dF)
                blanket_C = len(blanket_nodes) / len(graph_matrix)
                
                # Calculate blanket selectability
                blanket_S = np.zeros(len(blanket_mean))
                blanket_S_optimal = np.zeros(len(blanket_mean))
                
                blanket_S[0] = calculate_optimal_selectability(
                    blanket_F[0], T, blanket_C, beta, gamma
                )
                
                for t in range(1, len(blanket_mean)):
                    blanket_S[t] = calculate_selectability_evolution(
                        S_current=blanket_S[t-1],
                        F=blanket_F[t-1],
                        T=T,
                        C=blanket_C,
                        beta=beta,
                        gamma=gamma
                    )
                    blanket_S_optimal[t] = calculate_optimal_selectability(
                        blanket_F[t-1], T, blanket_C, beta, gamma
                    )
                
                results['blanket_selectability'] = {
                    'time_series': blanket_S.tolist(),
                    'optimal': blanket_S_optimal.tolist(),
                    'mean': float(np.mean(blanket_S)),
                    'variance': float(np.var(blanket_S)),
                    'max_achieved': float(np.max(blanket_S)),
                    'theoretical_max': float(beta * np.power(blanket_C, gamma))
                }
            except Exception as e:
                logger.error(f"Error analyzing blanket for node {node}: {str(e)}")
        
        return results
        
    except Exception as e:
        logger.error(f"Error analyzing node {node} selectability: {str(e)}")
        return {}

def analyze_network_selectability(node_values: np.ndarray,
                                graph_matrix: np.ndarray,
                                T: float = 1.0,
                                beta: float = 1.0,
                                gamma: float = 1.0) -> Dict:
    """Analyze network-level selectability using VFE framework."""
    try:
        results = {}
        
        # Calculate network-wide free energy
        network_mean = np.mean(node_values, axis=1)
        delta_F_network = np.abs(np.diff(network_mean))
        F_network = np.cumsum(delta_F_network)
        
        # Calculate network complexity
        G = nx.from_numpy_array(graph_matrix)
        C_network = nx.density(G)  # Use network density as complexity measure
        
        # Calculate network selectability
        S_network = np.zeros(len(network_mean))
        S_optimal = np.zeros(len(network_mean))
        
        # Initialize
        S_network[0] = calculate_optimal_selectability(
            F_network[0], T, C_network, beta, gamma
        )
        
        # Evolution
        for t in range(1, len(network_mean)):
            S_network[t] = calculate_selectability_evolution(
                S_current=S_network[t-1],
                F=F_network[t-1],
                T=T,
                C=C_network,
                beta=beta,
                gamma=gamma
            )
            S_optimal[t] = calculate_optimal_selectability(
                F_network[t-1], T, C_network, beta, gamma
            )
        
        # Calculate steady-state distribution
        P_steady = calculate_steady_state_distribution(
            S_network, S_optimal, eta=0.1, sigma=0.01
        )
        
        results['network_selectability'] = {
            'time_series': S_network.tolist(),
            'optimal': S_optimal.tolist(),
            'steady_state': P_steady.tolist(),
            'mean': float(np.mean(S_network)),
            'variance': float(np.var(S_network)),
            'max_achieved': float(np.max(S_network)),
            'theoretical_max': float(beta * np.power(C_network, gamma))
        }
        
        return results
        
    except Exception as e:
        logger.error(f"Error analyzing network selectability: {str(e)}")
        return {}

def calculate_modularity(G: nx.Graph) -> float:
    """Calculate network modularity."""
    try:
        communities = nx.community.greedy_modularity_communities(G)
        return float(nx.community.modularity(G, communities))
    except Exception as e:
        logger.error(f"Error calculating modularity: {str(e)}")
        return 0.0

def calculate_hierarchy_score(G: nx.Graph) -> float:
    """Calculate hierarchical organization score."""
    try:
        # Calculate using flow hierarchy
        if nx.is_directed(G):
            return float(nx.flow_hierarchy(G))
        else:
            # For undirected graphs, use alternative measure
            return float(calculate_undirected_hierarchy(G))
    except Exception as e:
        logger.error(f"Error calculating hierarchy score: {str(e)}")
        return 0.0

def calculate_undirected_hierarchy(G: nx.Graph) -> float:
    """Calculate hierarchy for undirected graphs."""
    try:
        # Use betweenness centrality as proxy for hierarchical position
        centrality = nx.betweenness_centrality(G)
        values = list(centrality.values())
        if not values:
            return 0.0
        # Calculate hierarchy as variation in centrality
        return float(np.std(values) / (np.mean(values) + 1e-10))
    except Exception as e:
        logger.error(f"Error calculating undirected hierarchy: {str(e)}")
        return 0.0

def generate_selectability_visualizations(results: Dict, output_dir: Path) -> None:
    """Generate comprehensive selectability visualizations."""
    try:
        # Create visualization directories
        vis_dir = output_dir / "visualizations"
        for subdir in ['network', 'nodes', 'temporal', 'multi_scale']:
            (vis_dir / subdir).mkdir(parents=True, exist_ok=True)
            logger.info(f"Created visualization directory: {vis_dir / subdir}")
            
        # 1. Network-level Selectability Evolution
        if 'temporal_metrics' in results.get('network', {}):
            temporal_metrics = results['network']['temporal_metrics']
            if temporal_metrics:
                plt.figure(figsize=(12, 6))
                times = [m['time'] for m in temporal_metrics]
                metrics = ['autonomy', 'adaptability', 'coherence', 'network_sync']
                
                for metric in metrics:
                    values = [m[metric] for m in temporal_metrics]
                    plt.plot(times, values, label=metric.capitalize(), alpha=0.8)
                    
                plt.title('Network Selectability Evolution')
                plt.xlabel('Time Step')
                plt.ylabel('Metric Value')
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.savefig(vis_dir / "network" / "selectability_evolution.png", 
                           dpi=300, bbox_inches='tight')
                plt.close()
                logger.info("Generated network selectability evolution plot")
                
        # 2. Node-level Selectability Distributions
        node_data = results.get('nodes', {})
        if node_data:
            metrics = ['autonomy', 'adaptability', 'coherence']
            for metric in metrics:
                plt.figure(figsize=(10, 6))
                values = []
                for node_results in node_data.values():
                    if 'internal' in node_results:
                        value = node_results['internal'].get(metric)
                        if isinstance(value, (int, float)) and not np.isnan(value):
                            values.append(value)
                
                if values:
                    sns.histplot(values, bins='auto', kde=True)
                    plt.axvline(np.mean(values), color='red', linestyle='--',
                               label=f'Mean: {np.mean(values):.3f}')
                    plt.title(f'Distribution of Node {metric.capitalize()}')
                    plt.xlabel(metric.capitalize())
                    plt.ylabel('Count')
                    plt.legend()
                    plt.savefig(vis_dir / "nodes" / f"{metric}_distribution.png",
                               dpi=300, bbox_inches='tight')
                    logger.info(f"Generated {metric} distribution plot")
                plt.close()
                
        # 3. Temporal Evolution of Network Metrics
        if 'temporal_evolution' in results.get('network', {}):
            temporal_data = results['network']['temporal_evolution']
            if temporal_data:
                plt.figure(figsize=(12, 6))
                for metric, values in temporal_data.items():
                    if values:  # Only plot if we have values
                        plt.plot(values, label=metric.replace('_', ' ').title(), alpha=0.8)
                
                plt.title('Temporal Evolution of Network Metrics')
                plt.xlabel('Time Window')
                plt.ylabel('Metric Value')
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.savefig(vis_dir / "temporal" / "network_evolution.png",
                           dpi=300, bbox_inches='tight')
                plt.close()
                logger.info("Generated temporal evolution plot")
                
        # 4. Multi-scale Analysis
        multi_scale_data = {}
        for node, data in results.get('nodes', {}).items():
            if 'multi_scale' in data:
                multi_scale_data[node] = data['multi_scale']
                
        if multi_scale_data:
            plt.figure(figsize=(10, 6))
            for node, data in multi_scale_data.items():
                if 'node' in data:
                    scales = range(1, len(data['node']) + 1)
                    plt.plot(scales, data['node'], 
                            label=f'Node {node}', alpha=0.5)
                    
            plt.title('Multi-scale Entropy Analysis')
            plt.xlabel('Scale')
            plt.ylabel('Sample Entropy')
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.grid(True, alpha=0.3)
            plt.savefig(vis_dir / "multi_scale" / "entropy_analysis.png",
                       dpi=300, bbox_inches='tight')
            plt.close()
            logger.info("Generated multi-scale entropy analysis plot")
            
        logger.info(f"Generated all selectability visualizations in {vis_dir}")
        
    except Exception as e:
        logger.error(f"Error generating selectability visualizations: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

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

def analyze_simulation_results(input_dir: Path, output_dir: Path) -> None:
    """Analyze simulation results for selectability patterns."""
    try:
        simulation_files = list(input_dir.glob("simulation_results_*.json"))
        if not simulation_files:
            logger.error("No simulation files found in directory: %s", input_dir)
            return
            
        logger.info(f"Found {len(simulation_files)} simulation files to analyze")
            
        for sim_file in simulation_files:
            try:
                logger.info(f"Processing: {sim_file.name}")
                
                # Load data with detailed error checking
                try:
                    with open(sim_file, 'r') as f:
                        raw_data = json.load(f)
                        logger.info(f"Data keys found: {list(raw_data.keys())}")
                except json.JSONDecodeError as e:
                    logger.error(f"JSON decode error in {sim_file.name}: {str(e)}")
                    continue
                except Exception as e:
                    logger.error(f"Error loading {sim_file.name}: {str(e)}")
                    continue

                # Validate data
                valid, message = validate_simulation_data(raw_data)
                if not valid:
                    logger.error(f"Invalid data in {sim_file.name}: {message}")
                    continue
                
                # Extract data from nested structure if necessary
                if 'simulation_data' in raw_data:
                    raw_data = raw_data['simulation_data']
                
                # Convert data to numpy arrays with flexible key names
                try:
                    node_values = np.array(raw_data['node_values'])
                    # Use graph_matrix if available, otherwise use adjacency_matrix
                    matrix_key = 'graph_matrix' if 'graph_matrix' in raw_data else 'adjacency_matrix'
                    graph_matrix = np.array(raw_data[matrix_key])
                    logger.info(f"Using {matrix_key} for network structure")
                except Exception as e:
                    logger.error(f"Error converting data to numpy arrays: {str(e)}")
                    continue

                # Extract parameters and create output directory
                params = extract_simulation_params(sim_file)
                analysis_dir = output_dir / f"p{params['p']:.2f}_n{params['n']}"
                select_dir = analysis_dir / "selectability"
                select_dir.mkdir(parents=True, exist_ok=True)
                
                logger.info(f"Analyzing network with {graph_matrix.shape[0]} nodes")

                # Get Markov blankets
                mb = MarkovBlanket(graph_matrix)
                blankets = mb.get_all_blankets()
                
                # Network-level Analysis
                network_results = analyze_network_selectability(node_values, graph_matrix)
                
                # Node-level Analysis
                node_results = {}
                n_nodes = graph_matrix.shape[0]
                
                for node in range(n_nodes):
                    try:
                        # Get blanket for this node
                        node_blanket = blankets.get(node, {'internal': set(), 'external': set()})
                        
                        node_results[str(node)] = analyze_node_selectability(
                            node_values=node_values,
                            graph_matrix=graph_matrix,
                            node=node,
                            blanket=node_blanket
                        )
                    except Exception as e:
                        logger.error(f"Error analyzing node {node}: {str(e)}")
                        node_results[str(node)] = {}
                    
                # Combine results
                results = {
                    'network': network_results,
                    'nodes': node_results,
                    'parameters': params
                }
                
                # Generate visualizations
                generate_selectability_visualizations(results, select_dir)
                
                # Save results
                results_file = select_dir / "selectability_analysis.json"
                with open(results_file, 'w') as f:
                    json.dump(convert_to_serializable(results), f, indent=2)
                logger.info(f"Results saved to {results_file}")
                
                logger.info(f"Analysis complete for {sim_file.name}")
                
            except Exception as e:
                logger.error(f"Error processing {sim_file.name}: {str(e)}")
                logger.error(f"Traceback: {traceback.format_exc()}")
                continue
                
    except Exception as e:
        logger.error(f"Fatal error in analysis: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

def main():
    """Main function to run selectability analysis."""
    logger.info("Starting Selectability Analysis")
    
    try:
        # Validate directories
        if not INPUT_DIR.exists():
            logger.error(f"Input directory does not exist: {INPUT_DIR}")
            return 1
            
        # Create output directory
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        logger.info(f"Output directory: {OUTPUT_DIR}")
        
        # Run analysis
        start_time = time.time()
        analyze_simulation_results(INPUT_DIR, OUTPUT_DIR)
        execution_time = time.time() - start_time
        
        logger.info(f"Analysis complete. Total execution time: {execution_time:.2f} seconds")
        
    except Exception as e:
        logger.error(f"Fatal error: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return 1
        
    return 0

if __name__ == "__main__":
    sys.exit(main())
