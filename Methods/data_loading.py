"""Data loading and validation utilities."""
import json
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Any
import logging
import re

logger = logging.getLogger(__name__)

def load_and_validate_data(file_path: Path) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Load and validate simulation data.
    
    Returns:
        Tuple containing:
        - node_values: np.ndarray of shape (timesteps, n_nodes)
        - graph_matrix: np.ndarray of shape (n_nodes, n_nodes)
        - data: Dict containing full simulation data
    """
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
            
        # Extract and validate node values
        node_values = np.array(data.get('node_values', []))
        if node_values.size == 0:
            raise ValueError("Empty node values array")
            
        # Extract and validate graph matrix
        graph_matrix = np.array(data.get('graph_matrix', []))
        if graph_matrix.size == 0:
            raise ValueError("Empty graph matrix")
            
        # Validate shapes
        if len(node_values.shape) != 2:
            raise ValueError(f"Invalid node values shape: {node_values.shape}")
        if graph_matrix.ndim != 2 or graph_matrix.shape[0] != graph_matrix.shape[1]:
            raise ValueError(f"Non-square graph matrix: {graph_matrix.shape}")
        if node_values.shape[1] != graph_matrix.shape[0]:
            raise ValueError("Mismatch between node values and graph matrix dimensions")
        if not np.issubdtype(node_values.dtype, np.number) or not np.issubdtype(graph_matrix.dtype, np.number):
            raise ValueError("Simulation arrays must be numeric")
        if not np.isfinite(node_values).all() or not np.isfinite(graph_matrix).all():
            raise ValueError("Simulation arrays must be finite")
            
        return node_values, graph_matrix, data
        
    except Exception as e:
        logger.error(f"Error loading data from {file_path}: {str(e)}")
        raise 

def extract_simulation_params(file_path: Path) -> Dict[str, Any]:
    """
    Extract simulation parameters from file path and contents.
    
    Args:
        file_path (Path): Path to simulation results file
        
    Returns:
        Dict containing simulation parameters
    """
    try:
        # First try to get parameters from filename
        match = re.search(r'p([\d.]+)_n(\d+)', file_path.stem)
        params = {}
        
        if match:
            params['p'] = float(match.group(1))
            params['n'] = int(match.group(2))
        
        # Load file to get additional parameters
        with open(file_path, 'r') as f:
            data = json.load(f)
            
        # Update with file contents
        params.update({
            'p': data.get('connectivity_fraction', params.get('p')),
            'n': data.get('node_count', params.get('n')),
            'burn_in_steps': data.get('simulation_params', {}).get('burn_in_steps', 0),
            'total_steps': data.get('simulation_params', {}).get('total_steps', 0),
            'analysis_steps': data.get('simulation_params', {}).get('actual_steps', 0),
            'seed': data.get('simulation_params', {}).get('seed', None)
        })
        
        # Validate required parameters
        if 'p' not in params or 'n' not in params:
            raise ValueError(f"Could not extract p and n parameters from {file_path}")
            
        return params
        
    except Exception as e:
        logger.error(f"Error extracting parameters from {file_path}: {str(e)}")
        raise