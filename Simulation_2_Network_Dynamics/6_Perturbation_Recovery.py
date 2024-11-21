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
import time
import traceback
import matplotlib.gridspec as gridspec

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from Methods.network_methods import process_p_value, save_simulation_results
from Methods.mi_methods import calculate_mi_timeseries, calculate_mi_relationships
from Methods.markov_blanket_methods import analyze_markov_blanket
from Methods.selectability_methods import (
    calculate_selectability,
    calculate_selectability_dynamics,
    analyze_selectability_recovery
)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Perturbation Parameters
TOPOLOGY_PARAMETERS = {
    'edge_flip_probability': 0.5,  # Probability of flipping an edge in topology perturbation
    'neighbor_influence_weight': 0.2,  # Weight of neighbor influence in dynamics
    'self_memory_weight': 0.8,  # Weight of self-memory in dynamics (1 - neighbor_influence)
    'base_noise_level': 0.01  # Base noise level in dynamics
}

DYNAMICS_PARAMETERS = {
    'perturbation_noise_std': 0.1,  # Standard deviation of perturbation noise
    'recovery_rate': 0.05,  # Rate at which perturbation effect decays
    'minimum_effect': 0.01  # Minimum perturbation effect threshold
}

SIMULATION_PARAMETERS = {
    'default_seed': 773,
    'perturbation_types': ['topology', 'dynamics', 'combined'],
    'perturbation_magnitudes': [0.1, 0.6],
    'time_window': 300,  # Number of timesteps to analyze
    'min_correlation_threshold': 0.2  # Minimum correlation for considering recovery
}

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

def perturb_topology(graph_matrix: np.ndarray, 
                    target_nodes: List[int],
                    magnitude: float) -> np.ndarray:
    """Modify network topology around target nodes."""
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

def perturb_dynamics(graph_matrix: np.ndarray,
                    timesteps: int,
                    target_nodes: List[int],
                    magnitude: float,
                    burn_in: int = 10) -> np.ndarray:
    """Simulate perturbed dynamics."""
    n_nodes = len(graph_matrix)
    total_steps = timesteps + burn_in
    node_values = np.zeros((total_steps, n_nodes))
    
    # Initialize with random values
    node_values[0] = np.random.randn(n_nodes)
    
    # Simulate dynamics with perturbation
    for t in range(1, total_steps):
        # Update each node based on its neighbors
        for i in range(n_nodes):
            neighbors = np.where(graph_matrix[i] > 0)[0]
            if len(neighbors) > 0:
                influence = np.mean(node_values[t-1, neighbors])
                node_values[t, i] = 0.8 * node_values[t-1, i] + 0.2 * influence
            else:
                node_values[t, i] = node_values[t-1, i]
                
            # Add perturbation to target nodes
            if i in target_nodes:
                node_values[t, i] += np.random.normal(0, magnitude)
        
        # Add small noise to all nodes
        node_values[t] += np.random.normal(0, 0.01, n_nodes)
    
    # Remove burn-in period
    return node_values[burn_in:]

def run_counterfactual_simulation(config: PerturbationConfig,
                                original_graph: np.ndarray,
                                original_values: np.ndarray,
                                burn_in: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    """Run counterfactual simulation with perturbation."""
    try:
        # Run simulation with extra steps for burn-in
        total_steps = len(original_values) + burn_in
        
        # Create perturbed network and run simulation
        if config.type == 'topology':
            # Perturb network topology
            perturbed_graph = perturb_topology(
                original_graph, 
                config.target_nodes,
                config.magnitude
            )
            perturbed_values = perturb_dynamics(
                perturbed_graph, 
                total_steps,
                config.target_nodes,
                0.0,  # No dynamic perturbation
                burn_in
            )
            
        elif config.type == 'dynamics':
            # Perturb node dynamics
            perturbed_graph = original_graph.copy()
            perturbed_values = perturb_dynamics(
                perturbed_graph,
                total_steps,
                config.target_nodes,
                config.magnitude,
                burn_in
            )
            
        else:  # combined
            # Perturb both topology and dynamics
            perturbed_graph = perturb_topology(
                original_graph,
                config.target_nodes,
                config.magnitude
            )
            perturbed_values = perturb_dynamics(
                perturbed_graph,
                total_steps,
                config.target_nodes,
                config.magnitude,
                burn_in
            )
        
        return perturbed_graph, perturbed_values
        
    except Exception as e:
        logger.error(f"Error in counterfactual simulation: {str(e)}")
        return None, None

def analyze_perturbation_effects(original_graph: np.ndarray,
                               original_values: np.ndarray,
                               perturbed_graph: np.ndarray,
                               perturbed_values: np.ndarray,
                               config: PerturbationConfig) -> Dict:
    """Analyze perturbation effects with improved validation."""
    try:
        # Validate inputs
        if not all(isinstance(x, np.ndarray) for x in [original_graph, original_values, 
                                                      perturbed_graph, perturbed_values]):
            raise ValueError("All inputs must be numpy arrays")
            
        # Ensure consistent shapes
        if original_values.shape != perturbed_values.shape:
            logger.warning(f"Shape mismatch: original {original_values.shape} vs perturbed {perturbed_values.shape}")
            # Truncate to shorter length if needed
            min_length = min(len(original_values), len(perturbed_values))
            original_values = original_values[:min_length]
            perturbed_values = perturbed_values[:min_length]
            
        if original_graph.shape != perturbed_graph.shape:
            raise ValueError(f"Graph shape mismatch: original {original_graph.shape} vs perturbed {perturbed_graph.shape}")
            
        # Initialize results with default values
        results = {
            'topology_changes': {
                'edge_difference': 0.0,
                'target_node_degree_changes': {str(node): {
                    'original': float(np.sum(original_graph[node])),
                    'perturbed': float(np.sum(perturbed_graph[node])),
                    'difference': float(np.sum(perturbed_graph[node] - original_graph[node]))
                } for node in config.target_nodes}
            },
            'dynamics_changes': {
                'mean_difference': 0.0,
                'target_node_changes': {}
            }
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
            
            # Calculate MI for both networks with confirmation
            logger.info("Calculating MI for original network...")
            original_mi = calculate_mi_timeseries(
                original_values, 
                mi_methods=mi_methods
            )
            logger.info(f"Original MI calculation complete. Found {len(original_mi)} relationships")
            
            logger.info("Calculating MI for perturbed network...")
            perturbed_mi = calculate_mi_timeseries(
                perturbed_values,
                mi_methods=mi_methods
            )
            logger.info(f"Perturbed MI calculation complete. Found {len(perturbed_mi)} relationships")
            
            # Verify MI calculations
            if original_mi.size == 0 or perturbed_mi.size == 0:
                raise ValueError("Empty MI results detected")
            
            # Process MI results with verification
            original_mi_array = original_mi  # Already a numpy array
            perturbed_mi_array = perturbed_mi  # Already a numpy array
            
            logger.info(f"MI arrays created. Shapes - Original: {original_mi_array.shape}, Perturbed: {perturbed_mi_array.shape}")
            
            # Calculate detailed MI metrics
            results['information_flow'] = {
                'global_changes': {
                    'mean_mi_change': float(np.mean(perturbed_mi_array - original_mi_array)),
                    'max_mi_change': float(np.max(np.abs(perturbed_mi_array - original_mi_array))),
                    'mi_variance_change': float(np.var(perturbed_mi_array) - np.var(original_mi_array))
                },
                'target_node_mi': {}
            }
            
            # Process target node MI with verification
            for node in config.target_nodes:
                node_str = str(node)
                original_node_mis = []
                perturbed_node_mis = []
                
                for j in range(config.n):
                    if j != node:
                        pair_key = f"{node}-{j}"
                        if pair_key in original_mi and pair_key in perturbed_mi:
                            original_node_mis.append(original_mi[pair_key])
                            perturbed_node_mis.append(perturbed_mi[pair_key])
                
                if original_node_mis and perturbed_node_mis:
                    results['information_flow']['target_node_mi'][node_str] = {
                        'original_mean_mi': float(np.mean(original_node_mis)),
                        'perturbed_mean_mi': float(np.mean(perturbed_node_mis)),
                        'mi_change': float(np.mean(np.array(perturbed_node_mis) - np.array(original_node_mis)))
                    }
                    logger.info(f"Processed MI metrics for node {node}")
                else:
                    logger.warning(f"No valid MI relationships found for node {node}")
            
            logger.info("Information flow analysis complete")
            
        except Exception as e:
            logger.error(f"Error in MI calculation: {str(e)}")
            logger.exception("Full traceback:")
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
        
        # Add selectability analysis
        logger.info("Analyzing selectability changes...")
        try:
            # Calculate free energy proxies
            original_fe = np.sum(np.abs(np.diff(original_values, axis=0)), axis=1)
            perturbed_fe = np.sum(np.abs(np.diff(perturbed_values, axis=0)), axis=1)
            
            selectability_results = analyze_selectability_recovery(
                original_values,
                perturbed_values, 
                original_fe,
                perturbed_fe
            )
            
            if selectability_results:
                results['selectability'] = selectability_results
                results['summary']['selectability_recovery'] = float(
                    selectability_results.get('mean_recovery', 0.0)
                )
                results['summary']['exploration_ratio'] = float(
                    selectability_results.get('mean_exploration', 0.0)
                )
            else:
                results['selectability'] = {
                    'original_selectability': [],
                    'perturbed_selectability': [],
                    'recovery_metric': [],
                    'exploration_ratio': [],
                    'mean_recovery': 0.0,
                    'mean_exploration': 0.0
                }
        
        except Exception as e:
            logger.error(f"Error in selectability analysis: {str(e)}")
            results['selectability'] = {
                'original_selectability': [],
                'perturbed_selectability': [],
                'recovery_metric': [],
                'exploration_ratio': [],
                'mean_recovery': 0.0,
                'mean_exploration': 0.0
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
    except Exception as e:
        logger.error(f"Error in perturbation analysis: {str(e)}")
        logger.exception("Full traceback:")
        return None

# Add this new function before plot_perturbation_analysis
def plot_dyadic_measures(original_values: np.ndarray,
                        perturbed_values: np.ndarray,
                        target_nodes: List[int],
                        output_dir: Path):
    """Plot dyadic MI and correlation measures over time for target nodes."""
    plt.style.use('default')
    colors = ['#0077BB', '#EE7733', '#009988', '#CC3311']
    
    # Calculate rolling window size (20% of total time steps)
    window_size = max(20, len(original_values) // 5)
    time_points = np.arange(window_size, len(original_values))
    
    # Create figure for dyadic measures
    n_target_nodes = len(target_nodes)
    n_pairs = (n_target_nodes * (n_target_nodes - 1)) // 2
    
    fig, axes = plt.subplots(n_pairs, 2, figsize=(15, 5*n_pairs))
    if n_pairs == 1:
        axes = axes.reshape(1, 2)
    
    pair_idx = 0
    for i in range(n_target_nodes):
        for j in range(i+1, n_target_nodes):
            # Initialize arrays to store measures
            mi_orig = np.zeros(len(time_points))
            mi_pert = np.zeros(len(time_points))
            corr_orig = np.zeros(len(time_points))
            corr_pert = np.zeros(len(time_points))
            
            # Calculate rolling measures
            for t_idx, t in enumerate(time_points):
                # Get window of values
                window_orig_i = original_values[t-window_size:t, target_nodes[i]]
                window_orig_j = original_values[t-window_size:t, target_nodes[j]]
                window_pert_i = perturbed_values[t-window_size:t, target_nodes[i]]
                window_pert_j = perturbed_values[t-window_size:t, target_nodes[j]]
                
                # Calculate MI
                try:
                    from Methods.mi_methods import mutual_information_histogram
                    mi_orig[t_idx] = mutual_information_histogram(window_orig_i, window_orig_j)
                    mi_pert[t_idx] = mutual_information_histogram(window_pert_i, window_pert_j)
                except Exception as e:
                    logger.error(f"Error calculating MI for pair {i}-{j}: {e}")
                    mi_orig[t_idx] = np.nan
                    mi_pert[t_idx] = np.nan
                
                # Calculate correlation
                try:
                    corr_orig[t_idx] = np.corrcoef(window_orig_i, window_orig_j)[0,1]
                    corr_pert[t_idx] = np.corrcoef(window_pert_i, window_pert_j)[0,1]
                except Exception as e:
                    logger.error(f"Error calculating correlation for pair {i}-{j}: {e}")
                    corr_orig[t_idx] = np.nan
                    corr_pert[t_idx] = np.nan
            
            # Plot MI
            axes[pair_idx, 0].plot(time_points, mi_orig, 
                                 label='Original', color=colors[0], alpha=0.7)
            axes[pair_idx, 0].plot(time_points, mi_pert, 
                                 label='Perturbed', color=colors[1], alpha=0.7)
            axes[pair_idx, 0].set_title(f'MI: Nodes {target_nodes[i]}-{target_nodes[j]}')
            axes[pair_idx, 0].set_xlabel('Time')
            axes[pair_idx, 0].set_ylabel('Mutual Information')
            axes[pair_idx, 0].legend()
            axes[pair_idx, 0].grid(True, alpha=0.3)
            
            # Plot Correlation
            axes[pair_idx, 1].plot(time_points, corr_orig, 
                                 label='Original', color=colors[2], alpha=0.7)
            axes[pair_idx, 1].plot(time_points, corr_pert, 
                                 label='Perturbed', color=colors[3], alpha=0.7)
            axes[pair_idx, 1].set_title(f'Correlation: Nodes {target_nodes[i]}-{target_nodes[j]}')
            axes[pair_idx, 1].set_xlabel('Time')
            axes[pair_idx, 1].set_ylabel('Correlation')
            axes[pair_idx, 1].legend()
            axes[pair_idx, 1].grid(True, alpha=0.3)
            
            pair_idx += 1
    
    plt.tight_layout()
    plt.savefig(output_dir / 'dyadic_measures.png', 
                bbox_inches='tight', 
                dpi=300,
                facecolor='white',
                edgecolor='none')
    plt.close()

# Modify plot_perturbation_analysis to include the new plot
def plot_perturbation_analysis(results: Dict, 
                             config: PerturbationConfig,
                             original_values: np.ndarray,
                             perturbed_values: np.ndarray,
                             output_dir: Path):
    """Generate comprehensive visualization of perturbation analysis"""
    plt.style.use('default')
    colors = ['#0077BB', '#EE7733', '#009988', '#CC3311']
    
    # Figure 1: Core Metrics
    fig1 = plt.figure(figsize=(20, 16))
    gs1 = plt.GridSpec(2, 2, height_ratios=[1, 1])  # Changed to 2x2 grid
    
    # Plot topology changes
    ax1 = fig1.add_subplot(gs1[0, 0])
    topology_data = pd.DataFrame({
        'Node': list(results['topology_changes']['target_node_degree_changes'].keys()),
        'Original': [d['original'] for d in results['topology_changes']['target_node_degree_changes'].values()],
        'Perturbed': [d['perturbed'] for d in results['topology_changes']['target_node_degree_changes'].values()]
    })
    topology_data.plot(x='Node', y=['Original', 'Perturbed'], 
                      kind='bar', ax=ax1, color=colors[:2])
    ax1.set_title('Network Topology Changes', fontsize=16, pad=20)
    ax1.set_ylabel('Node Degree', fontsize=14)
    ax1.tick_params(labelsize=12)
    ax1.legend(fontsize=12)
    ax1.grid(True, alpha=0.3)
    
    # Plot dynamics changes
    ax2 = fig1.add_subplot(gs1[0, 1])
    dynamics_data = pd.DataFrame({
        'Node': list(results['dynamics_changes']['target_node_changes'].keys()),
        'Correlation': [d['correlation'] for d in results['dynamics_changes']['target_node_changes'].values()],
        'Mean_Diff': [d['mean_difference'] for d in results['dynamics_changes']['target_node_changes'].values()]
    })
    dynamics_data.plot(x='Node', y=['Correlation', 'Mean_Diff'], 
                      kind='bar', ax=ax2, color=colors[2:])
    ax2.set_title('Dynamic State Changes', fontsize=16, pad=20)
    ax2.tick_params(labelsize=12)
    ax2.legend(fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    # Plot Markov blanket changes
    ax3 = fig1.add_subplot(gs1[1, :])
    mb_data = pd.DataFrame({
        'Node': list(results['markov_blankets']['target_node_changes'].keys()),
        'Original Size': [d['original_blanket_size'] for d in results['markov_blankets']['target_node_changes'].values()],
        'Perturbed Size': [d['perturbed_blanket_size'] for d in results['markov_blankets']['target_node_changes'].values()],
        'Dysfunction Change': [d['dysfunction_change'] for d in results['markov_blankets']['target_node_changes'].values()]
    })
    mb_data.plot(x='Node', kind='bar', ax=ax3, color=colors[1:])
    ax3.set_title('Markov Blanket Analysis', fontsize=16, pad=20)
    ax3.tick_params(labelsize=12)
    ax3.legend(fontsize=12, bbox_to_anchor=(1.05, 1))
    ax3.grid(True, alpha=0.3)
    
    # Add summary statistics text box
    stats_text = (
        f"Summary Statistics:\n"
        f"Topology Change: {results['summary']['topology_change_magnitude']:.3f}\n"
        f"Dynamics Change: {results['summary']['dynamics_change_magnitude']:.3f}\n"
        f"MB Size Change: {results['summary']['markov_blanket_changes']:.3f}\n"
        f"Overall Impact: {results['summary']['overall_impact_score']:.3f}"
    )
    plt.figtext(0.02, 0.02, stats_text, fontsize=12,
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray'))
    
    # Adjust layout and save
    plt.tight_layout()
    plt.savefig(output_dir / 'perturbation_metrics.png', 
                bbox_inches='tight', 
                dpi=300,
                facecolor='white',
                edgecolor='none')
    plt.close()

    # Enhanced time series visualization
    fig2, axes = plt.subplots(len(config.target_nodes), 1, 
                             figsize=(15, 6*len(config.target_nodes)))
    if len(config.target_nodes) == 1:
        axes = [axes]
    
    time_window = min(1000, len(original_values))
    time_slice = slice(-time_window, None)
    
    for ax, node in zip(axes, config.target_nodes):
        # Plot time series
        ax.plot(original_values[time_slice, node], 
                label='Original', color=colors[0], alpha=0.7, linewidth=2)
        ax.plot(perturbed_values[time_slice, node], 
                label='Perturbed', color=colors[1], alpha=0.7, linewidth=2)
        
        # Calculate and plot rolling mean
        window = 20
        orig_rolling = pd.Series(original_values[time_slice, node]).rolling(window=window).mean()
        pert_rolling = pd.Series(perturbed_values[time_slice, node]).rolling(window=window).mean()
        ax.plot(orig_rolling, color=colors[0], linestyle='--', alpha=0.5, linewidth=1.5)
        ax.plot(pert_rolling, color=colors[1], linestyle='--', alpha=0.5, linewidth=1.5)
        
        ax.set_title(f'Node {node} Time Series', fontsize=16, pad=20)
        ax.set_xlabel('Time', fontsize=14)
        ax.set_ylabel('State', fontsize=14)
        ax.tick_params(labelsize=12)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)
        
        # Add recovery metrics
        recovery_correlation = np.corrcoef(original_values[time_slice, node], 
                                         perturbed_values[time_slice, node])[0,1]
        mean_diff = np.mean(np.abs(original_values[time_slice, node] - 
                                 perturbed_values[time_slice, node]))
        
        stats_text = (
            f'Recovery Metrics:\n'
            f'Correlation: {recovery_correlation:.3f}\n'
            f'Mean Difference: {mean_diff:.3f}\n'
            f'Max Difference: {np.max(np.abs(original_values[time_slice, node] - perturbed_values[time_slice, node])):.3f}'
        )
        
        ax.text(0.02, 0.95, stats_text,
                transform=ax.transAxes,
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray'),
                fontsize=12,
                verticalalignment='top')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'time_series.png', 
                bbox_inches='tight', 
                dpi=300,
                facecolor='white',
                edgecolor='none')
    plt.close()

    # Add dyadic measures plot with enhanced visualization
    plot_dyadic_measures(original_values, 
                        perturbed_values,
                        config.target_nodes,
                        output_dir)

def plot_selectability_analysis(selectability_results: Dict,
                              output_path: Path,
                              window_size: int = 20):
    """Create comprehensive visualization of selectability analysis."""
    try:
        plt.figure(figsize=(15, 12))
        gs = plt.GridSpec(3, 2)
        
        # Get data with validation
        orig_select = np.array(selectability_results.get('original_selectability', []))
        pert_select = np.array(selectability_results.get('perturbed_selectability', []))
        
        if len(orig_select) == 0 or len(pert_select) == 0:
            logger.error("Empty selectability data")
            return
        
        # 1. Time series comparison
        ax1 = plt.subplot(gs[0, :])
        ax1.plot(orig_select, label='Original', alpha=0.6, color='blue')
        ax1.plot(pert_select, label='Perturbed', alpha=0.6, color='red')
        
        # Add rolling means
        try:
            orig_rolling = pd.Series(orig_select).rolling(window=window_size).mean()
            pert_rolling = pd.Series(pert_select).rolling(window=window_size).mean()
            ax1.plot(orig_rolling, color='blue', linewidth=2, alpha=0.8)
            ax1.plot(pert_rolling, color='red', linewidth=2, alpha=0.8)
        except Exception as e:
            logger.warning(f"Error calculating rolling means: {str(e)}")
        
        ax1.set_title('Selectability Evolution', fontsize=14)
        ax1.set_xlabel('Time', fontsize=12)
        ax1.set_ylabel('Selectability', fontsize=12)
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # 2. Recovery Metric
        ax2 = plt.subplot(gs[1, 0])
        recovery = np.array(selectability_results.get('recovery_metric', []))
        mean_recovery = selectability_results.get('mean_recovery', 0.0)
        
        ax2.plot(recovery, color='green', alpha=0.7)
        ax2.axhline(y=mean_recovery, color='green', linestyle='--',
                   label=f'Mean: {mean_recovery:.3f}')
        ax2.set_title('Recovery Metric', fontsize=14)
        ax2.set_xlabel('Time', fontsize=12)
        ax2.set_ylabel('Recovery', fontsize=12)
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        # 3. Exploration Ratio
        ax3 = plt.subplot(gs[1, 1])
        exploration = np.array(selectability_results.get('exploration_ratio', []))
        mean_exploration = selectability_results.get('mean_exploration', 0.0)
        
        ax3.plot(exploration, color='purple', alpha=0.7)
        ax3.axhline(y=mean_exploration, color='purple', linestyle='--',
                   label=f'Mean: {mean_exploration:.3f}')
        ax3.set_title('Exploration Ratio', fontsize=14)
        ax3.set_xlabel('Time', fontsize=12)
        ax3.set_ylabel('Ratio', fontsize=12)
        ax3.legend(fontsize=10)
        ax3.grid(True, alpha=0.3)
        
        # 4. Correlation Analysis
        ax4 = plt.subplot(gs[2, :])
        ax4.scatter(orig_select, pert_select, alpha=0.5, color='blue')
        
        # Add correlation line
        try:
            z = np.polyfit(orig_select, pert_select, 1)
            p = np.poly1d(z)
            x_range = np.linspace(min(orig_select), max(orig_select), 100)
            ax4.plot(x_range, p(x_range), "r--", alpha=0.8)
        except Exception as e:
            logger.warning(f"Error calculating correlation line: {str(e)}")
        
        correlation = selectability_results.get('selectability_correlation', 0.0)
        ax4.set_title(f'Original vs Perturbed Selectability\nCorrelation: {correlation:.3f}',
                     fontsize=14)
        ax4.set_xlabel('Original Selectability', fontsize=12)
        ax4.set_ylabel('Perturbed Selectability', fontsize=12)
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
    except Exception as e:
        logger.error(f"Error plotting selectability analysis: {str(e)}")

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
            # If no dysfunction data, use random nodes
            n_nodes = network_info['n']
            all_nodes = list(range(n_nodes))
            high_dysfunction_nodes = np.random.choice(all_nodes, 3, replace=False)
            low_dysfunction_nodes = np.random.choice([n for n in all_nodes if n not in high_dysfunction_nodes], 3, replace=False)
        else:
            # Sort nodes by dysfunction and take top/bottom 3
            sorted_nodes = sorted(network_dysfunction.items(), 
                                key=lambda x: float(x[1]), 
                                reverse=True)
            high_dysfunction_nodes = [int(node) for node, _ in sorted_nodes[:3]]
            low_dysfunction_nodes = [int(node) for node, _ in sorted_nodes[-3:]]
        
        # Create network-specific output directory
        network_dir = analysis_dir / network_key
        perturbation_dir = network_dir / "perturbation"
        perturbation_dir.mkdir(parents=True, exist_ok=True)
        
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
                    
                    logger.info(f"\nRunning {p_type} perturbation (magnitude: {magnitude}, {node_type} dysfunction nodes)")
                    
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
                        plot_perturbation_analysis(results, config, 
                                                  network_info['node_values'],  # original values
                                                  new_values,                   # perturbed values
                                                  output_dir)
                        logger.info(f"Generated visualization: {plot_file}")
                        
                        # Plot selectability analysis
                        plot_selectability_analysis(results['selectability'], 
                                                   output_dir / 'selectability_analysis.png')
                        
                    except Exception as e:
                        logger.error(f"Error in perturbation analysis: {str(e)}")
                        logger.exception("Full traceback:")
                        continue
    
    logger.info("\nPerturbation analysis complete")

if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
