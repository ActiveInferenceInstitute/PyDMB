import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Tuple
import logging
import json
import traceback

logger = logging.getLogger(__name__)

def generate_and_analyze_graph(n: int, p: float, time_steps: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Generate and analyze a graph with given parameters."""
    try:
        logger.info(f"[p={p:.2f}, n={n}] Generating graph")
        np.random.seed(seed)
        G = nx.erdos_renyi_graph(n=n, p=p, seed=seed)
        
        # Initialize node values
        for node in G.nodes():
            G.nodes[node]['value'] = np.random.uniform(0, 1)
        
        node_values_over_time = []

        for step in range(time_steps):
            if step % 10 == 0:
                logger.info(f"[p={p:.2f}, n={n}] Processing time step {step}/{time_steps}")
            new_values = {}
            for node in G.nodes():
                neighbors = list(G.neighbors(node))
                new_value = np.mean([G.nodes[neigh]['value'] for neigh in neighbors]) if neighbors else G.nodes[node]['value']
                new_value += np.random.normal(0, 0.1)
                new_values[node] = np.clip(new_value, 0, 1)
            
            for node, value in new_values.items():
                G.nodes[node]['value'] = value
            
            node_values_over_time.append([G.nodes[node]['value'] for node in G.nodes()])
        
        return nx.to_numpy_array(G), np.array(node_values_over_time)
        
    except Exception as e:
        logger.error(f"Error in generate_and_analyze_graph: {str(e)}")
        logger.error(traceback.format_exc())
        raise

def process_p_value(connect_frac: float, node_counts: List[int], time_steps: int, seed: int) -> Tuple[float, List, List[np.ndarray], List[np.ndarray]]:
    """Process a single connectivity fraction."""
    logger.info(f"Starting process_p_value for connect_frac={connect_frac}")
    results, graphs, node_values = [], [], []
    
    for n in node_counts:
        logger.info(f"[p={connect_frac:.2f}, n={n}] Generating and analyzing graph")
        graph_matrix, node_values_over_time = generate_and_analyze_graph(n, connect_frac, time_steps, seed)
        results.append(None)  # Placeholder for MI scores
        graphs.append(graph_matrix)
        node_values.append(node_values_over_time)
        logger.info(f"[p={connect_frac:.2f}, n={n}] Completed analysis")
    
    logger.info(f"Completed process_p_value for connect_frac={connect_frac}")
    return connect_frac, results, graphs, node_values

def save_simulation_results(node_values: np.ndarray, 
                          graph_matrix: np.ndarray, 
                          p: float, 
                          n: int, 
                          output_dir: Path) -> bool:
    """
    Save simulation results to a JSON file.
    
    Args:
        node_values (np.ndarray): Array of node values over time
        graph_matrix (np.ndarray): Adjacency matrix of the graph
        p (float): Connection probability
        n (int): Number of nodes
        output_dir (Path): Output directory path
        
    Returns:
        bool: True if save successful, False otherwise
    """
    try:
        # Validate inputs
        if not isinstance(graph_matrix, np.ndarray):
            logger.error(f"Graph matrix is not a NumPy array for p={p:.2f}, n={n}")
            return False
            
        if not isinstance(node_values, np.ndarray):
            logger.error(f"Node values is not a NumPy array for p={p:.2f}, n={n}")
            return False
            
        # Create output directory if it doesn't exist
        output_dir.mkdir(parents=True, exist_ok=True)

        results = {
            "connectivity_fraction": float(p),
            "node_count": int(n),
            "time_steps": len(node_values),
            "node_values": node_values.tolist(),
            "graph_matrix": graph_matrix.tolist()
        }
        
        filename = f"simulation_results_p{p:.2f}_n{n}.json"
        filepath = output_dir / filename
        
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"[p={p:.2f}, n={n}] Simulation results saved to {filepath}")
        return True
        
    except Exception as e:
        logger.error(f"Error saving simulation results: {str(e)}")
        logger.error(traceback.format_exc())
        return False

def validate_burn_in(data: np.ndarray, burn_in: int, name: str = "data") -> np.ndarray:
    """
    Validate and apply burn-in period to data.
    
    Args:
        data: Input data array
        burn_in: Number of timesteps to remove
        name: Name of data for logging
        
    Returns:
        Data with burn-in period removed
    """
    logger.debug(f"{name} shape before burn-in removal: {data.shape}")
    
    if burn_in >= len(data):
        raise ValueError(f"Burn-in period ({burn_in}) longer than data length ({len(data)})")
        
    data_after = data[burn_in:]
    logger.debug(f"{name} shape after burn-in removal: {data.shape}")
    logger.info(f"Removed {burn_in} timesteps as burn-in period")
    
    return data_after

# Remove other functions that are not needed for the simulation part
