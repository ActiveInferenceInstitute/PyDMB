import os
import sys
from pathlib import Path
import numpy as np
import networkx as nx
import logging
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
import warnings
import json
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from scipy.stats import entropy, pearsonr
from typing import Dict, List, Tuple, Any
from dataclasses import dataclass

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from Methods.network_methods import process_p_value, save_simulation_results
from Methods.mi_methods import calculate_mi_timeseries, calculate_mi_relationships
from Methods.markov_blanket_methods import analyze_markov_blanket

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
    seed: int = 773

def load_network_data(sim_outputs_dir: Path) -> Dict:
    """Load original simulation data"""
    network_data = {}
    for file_path in sim_outputs_dir.glob("simulation_results_*.json"):
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
                p = data.get('connectivity_fraction')
                n = data.get('node_count')
                if p is not None and n is not None:
                    network_data[f"p{p:.2f}_n{n}"] = {
                        'graph_matrix': np.array(data['graph_matrix']),
                        'node_values': np.array(data['node_values']),
                        'p': p,
                        'n': n
                    }
                    logger.info(f"Loaded network data for p={p:.2f}, n={n}")
        except Exception as e:
            logger.error(f"Error loading {file_path}: {e}")
    return network_data

def apply_topology_perturbation(graph_matrix: np.ndarray, 
                              target_nodes: List[int],
                              magnitude: float) -> np.ndarray:
    """Modify network topology around target nodes"""
    perturbed_matrix = graph_matrix.copy()
    n_nodes = len(graph_matrix)
    
    for node in target_nodes:
        # Modify connection probabilities for target nodes
        for j in range(n_nodes):
            if j != node:
                if np.random.random() < magnitude:
                    # Flip connection state
                    perturbed_matrix[node, j] = 1 - perturbed_matrix[node, j]
                    perturbed_matrix[j, node] = perturbed_matrix[node, j]
    
    return perturbed_matrix

def apply_dynamics_perturbation(node_values: np.ndarray,
                              target_nodes: List[int],
                              magnitude: float) -> np.ndarray:
    """Modify node dynamics for target nodes"""
    perturbed_values = node_values.copy()
    
    # Add perturbation to target nodes
    for node in target_nodes:
        noise = np.random.normal(0, magnitude, size=len(node_values))
        perturbed_values[:, node] += noise
    
    return perturbed_values

def run_counterfactual_simulation(config: PerturbationConfig,
                                original_graph: np.ndarray,
                                original_values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Run simulation with perturbation"""
    if config.type == 'topology':
        new_graph = apply_topology_perturbation(
            original_graph, config.target_nodes, config.magnitude
        )
        # Run new simulation with perturbed topology
        _, node_values = simulate_network_dynamics(
            new_graph, len(original_values), config.seed
        )
        return new_graph, node_values
        
    elif config.type == 'dynamics':
        new_graph = original_graph
        node_values = apply_dynamics_perturbation(
            original_values, config.target_nodes, config.magnitude
        )
        return new_graph, node_values
        
    elif config.type == 'combined':
        new_graph = apply_topology_perturbation(
            original_graph, config.target_nodes, config.magnitude
        )
        node_values = apply_dynamics_perturbation(
            original_values, config.target_nodes, config.magnitude
        )
        return new_graph, node_values
    
    raise ValueError(f"Unknown perturbation type: {config.type}")

def simulate_network_dynamics(graph: np.ndarray, 
                            timesteps: int,
                            seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate network dynamics using the same approach as in script 1"""
    np.random.seed(seed)
    n_nodes = len(graph)
    
    # Initialize node values
    node_values = np.zeros((timesteps, n_nodes))
    node_values[0] = np.random.randn(n_nodes)
    
    # Simulate dynamics
    for t in range(1, timesteps):
        # Update each node based on its neighbors
        for i in range(n_nodes):
            neighbors = np.where(graph[i] > 0)[0]
            if len(neighbors) > 0:
                influence = np.mean(node_values[t-1, neighbors])
                node_values[t, i] = 0.8 * node_values[t-1, i] + 0.2 * influence
            else:
                node_values[t, i] = node_values[t-1, i]
        
        # Add small noise
        node_values[t] += np.random.normal(0, 0.01, n_nodes)
    
    return graph, node_values

def analyze_perturbation_effects(original_graph: np.ndarray,
                               original_values: np.ndarray,
                               perturbed_graph: np.ndarray,
                               perturbed_values: np.ndarray,
                               config: PerturbationConfig) -> Dict:
    """
    Analyze the effects of perturbation by comparing original and perturbed networks.
    
    This function performs a comprehensive counterfactual analysis by examining:
    1. Topological changes: How network connectivity is altered
    2. Dynamic changes: How node behavior patterns change
    3. Information flow changes: How mutual information between nodes is affected
    4. Markov blanket changes: How node neighborhoods and dysfunction patterns shift
    
    Args:
        original_graph: Adjacency matrix of original network
        original_values: Time series of original node states
        perturbed_graph: Adjacency matrix after perturbation
        perturbed_values: Time series of perturbed node states
        config: Configuration parameters for the perturbation
        
    Returns:
        Dict containing detailed comparison metrics between original and perturbed states
    """
    results = {
        'topology_changes': {},
        'dynamics_changes': {},
        'information_flow': {},
        'markov_blankets': {}
    }
    
    # Get Markov blankets for both original and perturbed networks
    logger.info("Analyzing Markov blanket structures...")
    original_mb = analyze_markov_blanket(original_graph, original_values)
    perturbed_mb = analyze_markov_blanket(perturbed_graph, perturbed_values)
    
    # Analyze topology changes
    logger.info("Quantifying topological changes...")
    edge_diff = np.sum(np.abs(perturbed_graph - original_graph))
    logger.info(f"Total edge changes: {edge_diff}")
    
    results['topology_changes'] = {
        'edge_difference': float(edge_diff),
        'target_node_degree_changes': {
            str(node): {
                'original': float(np.sum(original_graph[node])),
                'perturbed': float(np.sum(perturbed_graph[node])),
                'difference': float(np.sum(perturbed_graph[node] - original_graph[node]))
            }
            for node in config.target_nodes
        }
    }
    
    # Analyze dynamics changes
    logger.info("Analyzing dynamical changes...")
    dynamics_diff = np.mean(np.abs(perturbed_values - original_values))
    logger.info(f"Mean state difference: {dynamics_diff:.4f}")
    
    results['dynamics_changes'] = {
        'mean_difference': float(dynamics_diff),
        'target_node_changes': {
            str(node): {
                'correlation': float(pearsonr(original_values[:, node], 
                                           perturbed_values[:, node])[0]),
                'mean_difference': float(np.mean(np.abs(
                    perturbed_values[:, node] - original_values[:, node]
                )))
            }
            for node in config.target_nodes
        },
        'temporal_statistics': {
            'original_variance': float(np.var(original_values)),
            'perturbed_variance': float(np.var(perturbed_values)),
            'variance_ratio': float(np.var(perturbed_values) / (np.var(original_values) + 1e-10))
        }
    }
    
    # Analyze information flow changes
    logger.info("Computing information flow changes...")
    try:
        from Methods.mi_methods import (
            kraskov_mi, mutual_information_histogram, correlation_based_mi
        )
        
        mi_methods = {
            'kraskov': kraskov_mi,
            'histogram': mutual_information_histogram,
            'correlation': correlation_based_mi
        }
        
        # Calculate MI for both networks
        logger.info("Calculating MI for original network...")
        original_mi = calculate_mi_timeseries(
            original_values, 
            mi_methods=mi_methods,
            connect_frac=config.p,
            n=config.n
        )
        
        logger.info("Calculating MI for perturbed network...")
        perturbed_mi = calculate_mi_timeseries(
            perturbed_values,
            mi_methods=mi_methods,
            connect_frac=config.p,
            n=config.n
        )
        
        # Process MI results
        original_mi_array = np.array([v for v in original_mi.values()])
        perturbed_mi_array = np.array([v for v in perturbed_mi.values()])
        
        # Calculate detailed MI metrics
        results['information_flow'] = {
            'global_changes': {
                'mean_mi_change': float(np.mean(perturbed_mi_array - original_mi_array)),
                'max_mi_change': float(np.max(np.abs(perturbed_mi_array - original_mi_array))),
                'mi_variance_change': float(np.var(perturbed_mi_array) - np.var(original_mi_array))
            },
            'target_node_mi': {
                str(node): {
                    'original_mean_mi': float(np.mean([original_mi[f"{node}-{j}"] 
                                                     for j in range(config.n) if j != node])),
                    'perturbed_mean_mi': float(np.mean([perturbed_mi[f"{node}-{j}"] 
                                                      for j in range(config.n) if j != node])),
                    'mi_change': float(np.mean([
                        perturbed_mi[f"{node}-{j}"] - original_mi[f"{node}-{j}"]
                        for j in range(config.n) if j != node
                    ]))
                }
                for node in config.target_nodes
            }
        }
        
    except Exception as e:
        logger.warning(f"Could not calculate MI relationships: {str(e)}")
        results['information_flow'] = {
            'global_changes': {
                'mean_mi_change': 0.0,
                'max_mi_change': 0.0,
                'mi_variance_change': 0.0
            },
            'target_node_mi': {
                str(node): {
                    'original_mean_mi': 0.0,
                    'perturbed_mean_mi': 0.0,
                    'mi_change': 0.0
                }
                for node in config.target_nodes
            }
        }
    
    # Analyze Markov blanket changes
    logger.info("Analyzing Markov blanket changes...")
    results['markov_blankets'] = {
        'target_node_changes': {
            str(node): {
                'original_blanket_size': len(original_mb[0].get(node, [])),
                'perturbed_blanket_size': len(perturbed_mb[0].get(node, [])),
                'size_change': len(perturbed_mb[0].get(node, [])) - len(original_mb[0].get(node, [])),
                'original_dysfunction': float(original_mb[1].get(node, 0.0)),
                'perturbed_dysfunction': float(perturbed_mb[1].get(node, 0.0)),
                'dysfunction_change': float(perturbed_mb[1].get(node, 0.0) - original_mb[1].get(node, 0.0))
            }
            for node in config.target_nodes
        },
        'global_changes': {
            'mean_blanket_size_change': float(np.mean([
                len(perturbed_mb[0].get(node, [])) - len(original_mb[0].get(node, []))
                for node in range(config.n)
            ])),
            'mean_dysfunction_change': float(np.mean([
                perturbed_mb[1].get(node, 0.0) - original_mb[1].get(node, 0.0)
                for node in range(config.n)
            ]))
        }
    }
    
    # Add comprehensive summary statistics
    logger.info("Computing summary statistics...")
    results['summary'] = {
        'topology_change_magnitude': float(results['topology_changes']['edge_difference']),
        'dynamics_change_magnitude': float(results['dynamics_changes']['mean_difference']),
        'information_flow_change': float(results['information_flow']['global_changes']['mean_mi_change']),
        'markov_blanket_changes': float(results['markov_blankets']['global_changes']['mean_blanket_size_change']),
        'overall_impact_score': float(np.mean([
            results['topology_changes']['edge_difference'] / config.n,
            results['dynamics_changes']['mean_difference'],
            abs(results['information_flow']['global_changes']['mean_mi_change']),
            abs(results['markov_blankets']['global_changes']['mean_blanket_size_change']) / config.n
        ]))
    }
    
    logger.info("Perturbation analysis complete")
    return results

def plot_perturbation_analysis(results: Dict, 
                             config: PerturbationConfig,
                             output_dir: Path):
    """Generate comprehensive visualization of perturbation analysis"""
    fig = plt.figure(figsize=(20, 15))
    gs = plt.GridSpec(3, 2)
    
    # Plot topology changes
    ax1 = fig.add_subplot(gs[0, 0])
    topology_data = pd.DataFrame({
        'Node': list(results['topology_changes']['target_node_degree_changes'].keys()),
        'Original': [d['original'] for d in results['topology_changes']['target_node_degree_changes'].values()],
        'Perturbed': [d['perturbed'] for d in results['topology_changes']['target_node_degree_changes'].values()]
    })
    topology_data.plot(x='Node', y=['Original', 'Perturbed'], kind='bar', ax=ax1)
    ax1.set_title('Topology Changes')
    ax1.set_ylabel('Node Degree')
    
    # Plot dynamics changes
    ax2 = fig.add_subplot(gs[0, 1])
    dynamics_data = pd.DataFrame({
        'Node': list(results['dynamics_changes']['target_node_changes'].keys()),
        'Correlation': [d['correlation'] for d in results['dynamics_changes']['target_node_changes'].values()]
    })
    sns.barplot(data=dynamics_data, x='Node', y='Correlation', ax=ax2)
    ax2.set_title('Dynamics Changes')
    
    # Plot information flow changes
    ax3 = fig.add_subplot(gs[1, :])
    mi_data = pd.DataFrame({
        'Node': list(results['information_flow']['target_node_mi'].keys()),
        'Original MI': [d['original_mean_mi'] for d in results['information_flow']['target_node_mi'].values()],
        'Perturbed MI': [d['perturbed_mean_mi'] for d in results['information_flow']['target_node_mi'].values()]
    })
    mi_data.plot(x='Node', y=['Original MI', 'Perturbed MI'], kind='bar', ax=ax3)
    ax3.set_title('Information Flow Changes')
    
    # Plot Markov blanket changes
    ax4 = fig.add_subplot(gs[2, :])
    mb_data = pd.DataFrame({
        'Node': list(results['markov_blankets']['target_node_changes'].keys()),
        'Original Size': [d['original_blanket_size'] for d in results['markov_blankets']['target_node_changes'].values()],
        'Perturbed Size': [d['perturbed_blanket_size'] for d in results['markov_blankets']['target_node_changes'].values()],
        'Original Dysfunction': [d['original_dysfunction'] for d in results['markov_blankets']['target_node_changes'].values()],
        'Perturbed Dysfunction': [d['perturbed_dysfunction'] for d in results['markov_blankets']['target_node_changes'].values()]
    })
    mb_data.plot(x='Node', y=['Original Size', 'Perturbed Size', 
                             'Original Dysfunction', 'Perturbed Dysfunction'], 
                 kind='bar', ax=ax4)
    ax4.set_title('Markov Blanket Changes')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'perturbation_analysis.png', bbox_inches='tight', dpi=300)
    plt.close()

def main():
    """Main function to run perturbation analysis"""
    logger.info("Starting perturbation recovery analysis")
    
    # Set up directories
    sim_outputs_dir = Path(__file__).parent / "Outputs" / "simulation_outputs"
    analysis_dir = Path(__file__).parent / "Outputs" / "analysis_outputs"
    
    # Load original network data
    network_data = load_network_data(sim_outputs_dir)
    if not network_data:
        logger.error("No network data found. Run script 1 first.")
        return
    
    # Load dysfunction indices
    dysfunction_indices = {}
    for p_dir in analysis_dir.glob("p*_n*"):
        try:
            dysfunction_file = p_dir / "dysfunction" / "dysfunction_analysis.json"
            if dysfunction_file.exists():
                with open(dysfunction_file, 'r') as f:
                    data = json.load(f)
                    if 'dysfunction_results' in data and 'node_indices' in data['dysfunction_results']:
                        key = p_dir.name
                        dysfunction_indices[key] = data['dysfunction_results']['node_indices']
                        logger.info(f"Loaded dysfunction indices for {key}")
        except Exception as e:
            logger.error(f"Error loading dysfunction data from {p_dir}: {e}")
    
    # Define perturbation configurations
    perturbation_types = ['topology', 'dynamics', 'combined']
    magnitudes = [0.1, 0.2, 0.3]
    
    for network_key, network_info in network_data.items():
        logger.info(f"\nAnalyzing network: {network_key}")
        
        # Get dysfunction indices for this network
        network_dysfunction = dysfunction_indices.get(network_key, {})
        if not network_dysfunction:
            logger.warning(f"No dysfunction indices found for {network_key}")
            continue
        
        # Create network-specific output directory
        network_dir = analysis_dir / network_key
        perturbation_dir = network_dir / "perturbation"
        perturbation_dir.mkdir(parents=True, exist_ok=True)
        
        # Sort nodes by dysfunction
        sorted_nodes = sorted(network_dysfunction.items(), 
                            key=lambda x: float(x[1]), 
                            reverse=True)
        high_dysfunction_nodes = [int(node) for node, _ in sorted_nodes[:2]]
        low_dysfunction_nodes = [int(node) for node, _ in sorted_nodes[-2:]]
        
        logger.info(f"High dysfunction nodes: {high_dysfunction_nodes}")
        logger.info(f"Low dysfunction nodes: {low_dysfunction_nodes}")
        
        # Run perturbation analysis
        for p_type in perturbation_types:
            for magnitude in magnitudes:
                for target_nodes, node_type in [(high_dysfunction_nodes, "high"), 
                                              (low_dysfunction_nodes, "low")]:
                    
                    config = PerturbationConfig(
                        p=network_info['p'],
                        n=network_info['n'],
                        target_nodes=target_nodes,
                        type=p_type,
                        magnitude=magnitude
                    )
                    
                    logger.info(f"\nRunning {p_type} perturbation:")
                    logger.info(f"- Magnitude: {magnitude}")
                    logger.info(f"- Target nodes ({node_type} dysfunction): {target_nodes}")
                    
                    # Create perturbation-specific output directory
                    output_dir = perturbation_dir / f"{p_type}_m{magnitude}_{node_type}"
                    output_dir.mkdir(parents=True, exist_ok=True)
                    logger.info(f"Created output directory: {output_dir}")
                    
                    try:
                        # Run counterfactual simulation
                        new_graph, new_values = run_counterfactual_simulation(
                            config,
                            network_info['graph_matrix'],
                            network_info['node_values']
                        )
                        logger.info("Completed counterfactual simulation")
                        
                        # Analyze effects
                        results = analyze_perturbation_effects(
                            network_info['graph_matrix'],
                            network_info['node_values'],
                            new_graph,
                            new_values,
                            config
                        )
                        logger.info("Completed perturbation effects analysis")
                        
                        # Save results
                        results_file = output_dir / 'perturbation_analysis.json'
                        with open(results_file, 'w') as f:
                            json.dump(results, f, indent=2)
                        logger.info(f"Saved analysis results to: {results_file}")
                        
                        # Generate visualizations
                        plot_file = output_dir / 'perturbation_analysis.png'
                        plot_perturbation_analysis(results, config, output_dir)
                        logger.info(f"Generated visualization: {plot_file}")
                        
                    except Exception as e:
                        logger.error(f"Error in perturbation analysis: {str(e)}")
                        logger.exception("Full traceback:")
                        continue
    
    logger.info("\nPerturbation analysis complete")

if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
