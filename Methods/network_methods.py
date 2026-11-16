"""Network methods for simulation and analysis."""
import numpy as np
import networkx as nx
from pathlib import Path
from typing import List, Tuple, Dict
import logging
import json
import traceback

logger = logging.getLogger(__name__)

def process_p_value(p: float, n: int, seed: int = None) -> np.ndarray:
    """Generate adjacency matrix for given connection probability."""
    try:
        # Set random seed if provided
        if seed is not None:
            np.random.seed(seed)
            
        # Generate random graph
        G = nx.erdos_renyi_graph(n=n, p=p, seed=seed)
        
        # Convert to adjacency matrix
        adj_matrix = nx.to_numpy_array(G)
        
        # Ensure matrix is symmetric
        adj_matrix = np.maximum(adj_matrix, adj_matrix.T)
        
        # Set diagonal to 1 (self-connections)
        np.fill_diagonal(adj_matrix, 1)
        
        return adj_matrix
        
    except Exception as e:
        logger.error(f"Error in process_p_value: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        raise

def generate_and_analyze_graph(n: int, p: float, time_steps: int, seed: int = None) -> Tuple[np.ndarray, np.ndarray]:
    """Generate and analyze a graph with given parameters."""
    try:
        logger.info(f"[p={p:.2f}, n={n}] Generating graph")
        
        # Generate adjacency matrix
        graph_matrix = process_p_value(p, n, seed)
        
        # Create networkx graph
        G = nx.from_numpy_array(graph_matrix)
        
        # Initialize node values
        node_values = np.random.uniform(0, 1, (time_steps, n))
        
        # Run dynamics
        for step in range(1, time_steps):
            if step % 10 == 0:
                logger.info(f"[p={p:.2f}, n={n}] Processing time step {step}/{time_steps}")
                
            # Update each node based on neighbors
            new_values = np.zeros(n)
            for node in range(n):
                neighbors = np.where(graph_matrix[node] > 0)[0]
                if len(neighbors) > 0:
                    neighbor_influence = np.mean(node_values[step-1, neighbors])
                    new_values[node] = 0.8 * node_values[step-1, node] + 0.2 * neighbor_influence
                    new_values[node] += np.random.normal(0, 0.01)
                    new_values[node] = np.clip(new_values[node], 0, 1)
                else:
                    new_values[node] = node_values[step-1, node]
                    
            node_values[step] = new_values
            
        return graph_matrix, node_values
        
    except Exception as e:
        logger.error(f"Error in generate_and_analyze_graph: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        raise

def save_simulation_results(output_path: Path,
                          graph_matrix: np.ndarray,
                          node_values: np.ndarray,
                          params: Dict) -> None:
    """Save simulation results to file."""
    try:
        # Create output directory if it doesn't exist
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Prepare results dictionary
        results = {
            'graph_matrix': graph_matrix.tolist(),
            'node_values': node_values.tolist(),
            'params': params
        }
        
        # Save to file
        with open(output_path, 'w') as f:
            json.dump(results, f)
            
        logger.info(f"Simulation results saved to {output_path}")
        
    except Exception as e:
        logger.error(f"Error saving simulation results: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        raise

def calculate_synchronization(time_series):
    """
    Calculate comprehensive synchronization metrics for network time series data.
    
    The function computes multiple synchronization measures:
    1. Global synchronization (R): Measures overall network coherence
    2. Pairwise synchronization: Average correlation between node pairs
    3. Phase coherence: Consistency of node state changes
    4. Temporal stability: How stable the synchronization is over time
    
    Args:
        time_series (numpy.ndarray): Time series data with shape (n_timesteps, n_nodes)
        
    Returns:
        dict: Dictionary containing various synchronization metrics
    """
    time_series = np.asarray(time_series, dtype=float)
    if len(time_series.shape) != 2:
        raise ValueError("Time series must be 2D array with shape (n_timesteps, n_nodes)")
    
    n_timesteps, n_nodes = time_series.shape
    if n_timesteps < 8 or n_nodes < 2:
        raise ValueError("Synchronization requires at least eight timesteps and two nodes under the existing window rule")
    if not np.isfinite(time_series).all():
        raise ValueError("Synchronization inputs must be finite")
    if np.any(np.std(time_series, axis=0) == 0) or np.any(np.std(np.diff(time_series, axis=0), axis=0) == 0):
        raise ValueError("Correlation unavailable for constant states or constant increments")
    
    # 1. Global synchronization (Kuramoto order parameter)
    mean_field = np.mean(time_series, axis=1)
    individual_var = np.var(time_series, axis=0).mean()
    mean_field_var = np.var(mean_field)
    R = mean_field_var / individual_var if individual_var != 0 else 0
    R = min(1.0, max(0.0, R))
    
    # 2. Pairwise synchronization
    # Calculate average correlation between all pairs of nodes
    corr_matrix = np.corrcoef(time_series.T)
    pairwise_sync = np.mean(np.abs(corr_matrix[np.triu_indices(n_nodes, k=1)]))
    
    # 3. Phase coherence
    # Calculate consistency of state changes
    state_changes = np.diff(time_series, axis=0)
    phase_coherence = np.mean(np.abs(np.corrcoef(state_changes.T)))
    
    # 4. Temporal stability
    # Calculate how stable the synchronization is over time
    window_size = min(50, n_timesteps // 4)
    temporal_R = []
    
    for t in range(0, n_timesteps - window_size, window_size // 2):
        window = time_series[t:t+window_size]
        mean_field_window = np.mean(window, axis=1)
        individual_var_window = np.var(window, axis=0).mean()
        mean_field_var_window = np.var(mean_field_window)
        R_window = mean_field_var_window / individual_var_window if individual_var_window != 0 else 0
        temporal_R.append(min(1.0, max(0.0, R_window)))
    
    temporal_stability = 1.0 - np.std(temporal_R)
    
    return {
        'global_sync': float(R),
        'pairwise_sync': float(pairwise_sync),
        'phase_coherence': float(phase_coherence),
        'temporal_stability': float(temporal_stability),
        'temporal_evolution': [float(r) for r in temporal_R]
    }

def calculate_network_metrics(time_series: np.ndarray, graph_matrix: np.ndarray) -> Dict:
    """
    Calculate various network metrics from time series data and graph structure.
    
    Args:
        time_series (np.ndarray): Node states over time (shape: n_timesteps x n_nodes)
        graph_matrix (np.ndarray): Adjacency matrix of the network
        
    Returns:
        Dict: Dictionary containing various network metrics
    """
    G = nx.from_numpy_array(graph_matrix)
    
    # Get comprehensive synchronization metrics
    sync_metrics = calculate_synchronization(time_series)
    
    metrics = {
        'synchronization': sync_metrics,
        'network_structure': {
            'average_degree': float(np.mean(np.sum(graph_matrix, axis=1))),
            'clustering_coefficient': nx.average_clustering(G),
            'average_path_length': nx.average_shortest_path_length(G) if nx.is_connected(G) else float('inf'),
            'density': nx.density(G)
        },
        'dynamics': {
            'mean_state': float(np.mean(time_series)),
            'state_std': float(np.std(time_series)),
            'state_range': float(np.ptp(time_series)),
            'temporal_correlation': float(np.corrcoef(time_series[:-1].flatten(), time_series[1:].flatten())[0,1])
        }
    }
    
    return metrics
