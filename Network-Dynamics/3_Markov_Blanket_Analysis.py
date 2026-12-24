"""Markov Blanket Analysis Script"""
import sys
from pathlib import Path
import numpy as np
import logging
import json
from tqdm import tqdm
import traceback
import networkx as nx
from typing import Dict, Any, Union

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from Methods.markov_blanket_methods import MarkovBlanket
from Methods.visualization.markov_blanket_viz import (
    plot_blanket_structure,
    plot_blanket_dynamics,
    plot_blanket_information_flow,
    plot_global_structure,
    plot_all_blanket_structures,
    generate_blanket_summary
)
from Methods.information_theory.blanket_estimators import (
    calculate_blanket_mi,
    calculate_blanket_flow,
    calculate_transfer_entropy
)
from Methods.network_methods import calculate_network_metrics
from Methods.execution import run_stage, simulation_inputs, completed_artifacts, stage_cli

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def convert_to_serializable(obj: Any) -> Union[Dict, list, str, int, float, bool, None]:
    """Convert objects to JSON serializable format.
    
    Args:
        obj: Any Python object to convert
        
    Returns:
        JSON serializable version of the object
    """
    if isinstance(obj, (str, int, float, bool, type(None))):
        return obj
    elif isinstance(obj, (list, tuple)):
        return [convert_to_serializable(item) for item in obj]
    elif isinstance(obj, dict):
        return {str(k): convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (set, frozenset)):
        return list(obj)
    elif isinstance(obj, Path):
        return str(obj)
    elif hasattr(obj, '__dict__'):
        return convert_to_serializable(obj.__dict__)
    else:
        return str(obj)

def create_empty_flow_result() -> Dict:
    """Create empty information flow result structure."""
    return {
        'total_flow': 0.0,
        'internal_flow': 0.0,
        'external_flow': 0.0,
        'flow_ratio': 0.0
    }

def analyze_blanket_information(node_values: np.ndarray, 
                              blanket: Dict[str, set], 
                              node: int) -> Dict:
    """Analyze information theoretic properties of a Markov blanket.

    The metric names are historical. In them, "node" is the focal node, "internal"
    is the `blanket` set and "external" is the `external` set.
    """
    try:
        node_series = node_values[:, node]
        blanket_nodes = sorted(set(blanket['blanket']) - {node})
        external_nodes = sorted(blanket['external'])
        
        if not blanket_nodes and not external_nodes:
            logger.warning(f"Empty blanket for node {node}")
            return create_empty_info_metrics()
            
        blanket_series = node_values[:, blanket_nodes] if blanket_nodes else np.array([])
        external_series = node_values[:, external_nodes] if external_nodes else np.array([])
        blanket_mean = np.mean(blanket_series, axis=1) if blanket_nodes else None
        external_mean = np.mean(external_series, axis=1) if external_nodes else None
        
        def between(measure, first, second) -> float:
            """Apply a pairwise measure, or return zero when either set is empty."""
            return 0.0 if first is None or second is None else float(measure(first, second))
        
        return {
            'mutual_information': {
                'node_internal': between(calculate_blanket_mi, node_series, blanket_mean),
                'node_external': between(calculate_blanket_mi, node_series, external_mean),
                'internal_external': between(calculate_blanket_mi, blanket_mean, external_mean)
            },
            'transfer_entropy': {
                'internal_to_node': between(calculate_transfer_entropy, blanket_mean, node_series),
                'external_to_node': between(calculate_transfer_entropy, external_mean, node_series),
                'node_to_internal': between(calculate_transfer_entropy, node_series, blanket_mean)
            },
            'information_flow': calculate_blanket_flow(node_series, blanket_series, external_series)
        }
        
    except Exception as e:
        logger.error(f"Error in analyze_blanket_information: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return create_empty_info_metrics()

def create_empty_info_metrics() -> Dict:
    """Create empty information metrics structure."""
    return {
        'mutual_information': {
            'node_internal': 0.0,
            'node_external': 0.0,
            'internal_external': 0.0
        },
        'transfer_entropy': {
            'internal_to_node': 0.0,
            'external_to_node': 0.0,
            'node_to_internal': 0.0
        },
        'information_flow': create_empty_flow_result()
    }

def analyze_node_blanket(node: int, 
                        node_values: np.ndarray,
                        markov_blanket: MarkovBlanket,
                        output_dir: Path,
                        blanket_structure: Dict[str, set]) -> Dict:
    """Analyze one node's blanket and write its plots; failures propagate.

    Structure and dynamics describe the nodes in the `blanket` set. Dynamics need at
    least two of them and are empty otherwise.
    """
    members = sorted(int(member) for member in blanket_structure['blanket'])
    adjacency = np.array(markov_blanket.adjacency_matrix[np.ix_(members, members)], dtype=float)
    np.fill_diagonal(adjacency, 0)
    blanket_graph = nx.relabel_nodes(nx.from_numpy_array(adjacency), dict(enumerate(members)))
    has_pair = len(members) > 1

    dynamics = calculate_network_metrics(node_values[:, members], adjacency) if has_pair else {}
    info_metrics = analyze_blanket_information(node_values, blanket_structure, node)

    node_dir = output_dir / f"node_{node}"
    node_dir.mkdir(parents=True, exist_ok=True)
    plot_blanket_information_flow(
        node_values=node_values,
        node=node,
        blanket=blanket_structure,
        metrics=info_metrics,
        output_dir=node_dir / "information"
    )
    if dynamics:
        generate_blanket_summary(
            {**dynamics, **info_metrics},
            {**blanket_structure, 'total_size': markov_blanket.n_nodes},
            node_dir / f"blanket_summary_{node}.png"
        )

    return {
        'structure': {
            'size': len(members),
            'density': nx.density(blanket_graph),
            'clustering': nx.average_clustering(blanket_graph) if has_pair else 0.0,
            'efficiency': nx.global_efficiency(blanket_graph) if has_pair else 0.0,
            'total_nodes': blanket_graph.number_of_nodes(),
            'nested_structure': blanket_structure
        },
        'dynamics': dynamics,
        'information': info_metrics
    }

def analyze_simulation_results(sim_file: Path, output_dir: Path) -> list:
    """Analyze one input; return newly written artifacts or propagate failure."""
    try:
        # Extract parameters from filename
        params = sim_file.stem.replace('simulation_results_', '')
        
        # Create analysis directory
        analysis_dir = output_dir / params / "markov_blankets"
        analysis_dir.mkdir(parents=True, exist_ok=True)
        
        # Load simulation data
        with open(sim_file, 'r') as f:
            data = json.load(f)
            
        # Convert data to numpy arrays
        adjacency_matrix = np.array(data['graph_matrix'])
        node_values = np.array(data['node_values'])
        
        # Create NetworkX graph once
        network = nx.from_numpy_array(adjacency_matrix)
        
        # Initialize Markov Blanket analyzer
        markov_blanket = MarkovBlanket(adjacency_matrix)
        logger.info("MarkovBlanket instance created.")
        
        # Analyze each node's blanket
        for node in tqdm(range(len(adjacency_matrix)), desc="Analyzing node blankets"):
            node_dir = analysis_dir / f"node_{node}"
            node_dir.mkdir(parents=True, exist_ok=True)
            
            blanket = markov_blanket.get_blanket(node)
            
            try:
                # Calculate information metrics
                metrics = analyze_blanket_information(
                    node_values=node_values,
                    node=node,
                    blanket=blanket
                )
                
                # Create subdirectories
                (node_dir / "dynamics").mkdir(parents=True, exist_ok=True)
                
                # Generate visualizations with correct parameters
                plot_blanket_structure(
                    graph=network,
                    node=node,
                    blanket=blanket,
                    results=metrics,
                    output_dir=node_dir / "structure"
                )
                
                dynamics_file = str(node_dir / "dynamics" / "blanket_dynamics.png")
                plot_blanket_dynamics(
                    node_values=node_values,
                    node=node,
                    blanket=blanket,
                    filename=dynamics_file
                )
                
                plot_blanket_information_flow(
                    node_values=node_values,
                    node=node,
                    blanket=blanket,
                    metrics=metrics,
                    output_dir=node_dir / "information"
                )
                
                # Save metrics to JSON for reference
                metrics_file = node_dir / "metrics.json"
                with open(metrics_file, 'w') as f:
                    json.dump(convert_to_serializable(metrics), f, indent=2)
                
            except Exception as e:
                logger.error(f"Error in visualization for node {node}: {str(e)}")
                logger.error(f"Traceback: {traceback.format_exc()}")
        
        # Generate global visualizations
        try:
            global_dir = analysis_dir / "global"
            global_dir.mkdir(parents=True, exist_ok=True)
            
            # Get all blankets once
            all_blankets = markov_blanket.get_all_blankets()
            
            # Plot global structure
            plot_global_structure(
                network=network,
                blankets=all_blankets,
                output_dir=global_dir
            )
            logger.info("Generated global structure visualization")
            
            # Plot all blanket structures
            plot_all_blanket_structures(
                network=network,
                blankets=all_blankets,
                output_dir=global_dir
            )
            logger.info("Generated visualization of all blanket structures")
            
        except Exception as e:
            logger.error(f"Error in global visualization: {str(e)}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            raise
            
        return completed_artifacts(analysis_dir)
    except Exception as e:
        logger.error(f"Error processing {sim_file}: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        raise

# Debug the simulation output file
def inspect_simulation_file(sim_file: Path) -> None:
    """Debug helper to inspect simulation output structure."""
    try:
        with open(sim_file, 'r') as f:
            data = json.load(f)
        logger.info("Simulation file structure:")
        logger.info("Top-level keys: %s", list(data.keys()))
        for key in data:
            if isinstance(data[key], dict):
                logger.info("  %s contains: %s", key, list(data[key].keys()))
            elif isinstance(data[key], list):
                logger.info("  %s is a list of length %d", key, len(data[key]))
    except Exception as e:
        logger.error(f"Error inspecting file: {str(e)}")

def main(output_root=None, input_files=None):
    return run_stage(
        "blankets", lambda: simulation_inputs(input_files),
        analyze_simulation_results, output_root, ("P1", "P2", "P6"),
    )


if __name__ == "__main__":
    sys.exit(stage_cli(main))
