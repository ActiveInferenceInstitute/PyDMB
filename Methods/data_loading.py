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
    """Read stage 1 metadata, with legacy fields and a p/n filename fallback.

    Explicit values take precedence over a potentially rounded or renamed
    file. Timing and seed fields are optional, since stage 1 records only p
    and n. Both historical names for the burn-in are returned.
    """
    file_path = Path(file_path)
    with file_path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a simulation object in {file_path}")
    params = data.get("params", {})
    legacy = data.get("simulation_params", {})
    if not isinstance(params, dict) or not isinstance(legacy, dict):
        raise ValueError(f"Expected parameter objects in {file_path}")

    p = params.get("p", data.get("connectivity_fraction"))
    n = params.get("n", data.get("node_count"))
    if p is None or n is None:
        match = re.search(r"(?:^|_)p(\d+(?:\.\d+)?|\.\d+)_n(\d+)(?:_|$)", file_path.stem)
        if match:
            if p is None:
                p = float(match.group(1))
            if n is None:
                n = int(match.group(2))

    if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0 <= p <= 1:
        raise ValueError(f"Expected a probability p in [0, 1] in {file_path}")
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError(f"Expected a positive integer node count n in {file_path}")

    timing = {**legacy, **params}
    burn_in = params.get("burn_in_steps", params.get("burn_in", legacy.get("burn_in_steps")))
    return {
        "p": p,
        "n": n,
        "burn_in": burn_in,
        "burn_in_steps": burn_in,
        "total_steps": timing.get("total_steps"),
        "analysis_steps": timing.get("analysis_steps", timing.get("actual_steps")),
        "seed": timing.get("seed"),
    }
