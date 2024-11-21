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
