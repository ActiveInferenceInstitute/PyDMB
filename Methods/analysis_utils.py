"""Utility functions for analysis operations."""
import numpy as np
import logging
from pathlib import Path
from typing import Dict, Tuple, Any
import json
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class AnalysisResult:
    """Container for analysis results."""
    success: bool
    data: Dict
    message: str
    details: Dict = None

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
    """Aggregate results from all analyses into a single summary."""
    try:
        summary = {
            'mutual_information': {},
            'markov_blanket': {},
            'dysfunction': {},
            'perturbation': {}
        }
        
        # Collect results from each analysis type
        for p_dir in base_dir.glob("p*_n*"):
            params = extract_params(p_dir)
            key = f"p{params['p']:.2f}_n{params['n']}"
            
            # Aggregate MI results
            mi_file = p_dir / "mutual_information/mi_scores.json"
            if mi_file.exists():
                with open(mi_file) as f:
                    summary['mutual_information'][key] = json.load(f)
                    
            # Aggregate MB results
            mb_file = p_dir / "markov_blanket/markov_blanket_analysis.json"
            if mb_file.exists():
                with open(mb_file) as f:
                    summary['markov_blanket'][key] = json.load(f)
                    
            # Add other analyses...
            
        return summary
        
    except Exception as e:
        logger.error(f"Error aggregating results: {str(e)}")
        return {}