"""Utility functions for analysis operations."""
import numpy as np
import logging
from pathlib import Path
from typing import Dict, Tuple, Any
import json
from .data_structures import AnalysisResult

logger = logging.getLogger(__name__)


def extract_simulation_params(file_path: Path) -> Dict:
    """Extract simulation parameters from results file."""
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
            params = {
                'p': data.get('connectivity_fraction'),
                'n': data.get('node_count'),
                'burn_in': data.get('simulation_params', {}).get('burn_in_steps'),
                'total_steps': data.get('simulation_params', {}).get('total_steps')
            }
            if any(v is None for v in params.values()):
                raise ValueError("Missing required parameters")
            return params
    except Exception as e:
        logger.error(f"Error extracting parameters from {file_path}: {str(e)}")
        raise

def load_and_validate_data(file_path: Path) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Load and validate simulation data."""
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
            
        # Validate required fields
        required = ['node_values', 'graph_matrix', 'simulation_params']
        if not all(field in data for field in required):
            raise ValueError(f"Missing required fields: {[f for f in required if f not in data]}")
            
        # Convert to numpy arrays
        node_values = np.array(data['node_values'])
        graph_matrix = np.array(data['graph_matrix'])
        
        return node_values, graph_matrix, data
        
    except Exception as e:
        logger.error(f"Error loading data from {file_path}: {str(e)}")
        raise

def create_analysis_directories(base_dir: Path, p: float, n: int) -> Dict[str, Path]:
    """Create and return analysis directory structure."""
    try:
        dirs = {
            'base': base_dir / f"p{p:.2f}_n{n}",
            'mi': base_dir / f"p{p:.2f}_n{n}/mutual_information",
            'mb': base_dir / f"p{p:.2f}_n{n}/markov_blanket",
            'dysfunction': base_dir / f"p{p:.2f}_n{n}/dysfunction",
            'perturbation': base_dir / f"p{p:.2f}_n{n}/perturbation"
        }
        
        for dir_path in dirs.values():
            dir_path.mkdir(parents=True, exist_ok=True)
            
        return dirs
        
    except Exception as e:
        logger.error(f"Error creating directories: {str(e)}")
        raise

def save_analysis_results(results: Dict, 
                         output_path: Path,
                         ensure_serializable: bool = True) -> None:
    """Save analysis results with proper serialization."""
    try:
        if ensure_serializable:
            results = convert_to_serializable(results)
            
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
            
        logger.info(f"Results saved to {output_path}")
        
    except Exception as e:
        logger.error(f"Error saving results: {str(e)}")
        raise

def convert_to_serializable(obj: Any) -> Any:
    """Convert numpy types to Python native types."""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {str(k): convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_serializable(x) for x in obj]
    return obj 

def aggregate_analysis_results(base_dir: Path) -> Dict:
    """Do not interpret historical filenames as a current, complete analysis."""
    raise NotImplementedError(
        "P6/PT60: aggregation requires an owner-qualified output schema and "
        "explicit current stage receipts; historical directories are not evidence."
    )