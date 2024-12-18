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

from Methods.markov_blanket_methods import (
    MarkovBlanket,
    analyze_blanket_information
)
from Methods.visualization.markov_blanket_viz import (
    plot_blanket_structure,
    plot_blanket_dynamics,
    plot_blanket_information_flow,
    plot_global_structure,
    plot_all_blanket_structures
)
from Methods.information_theory.blanket_estimators import (
    calculate_blanket_mi,
    calculate_blanket_flow,
    calculate_transfer_entropy
)
from Methods.network_methods import calculate_network_metrics

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Define directories
INPUT_DIR = Path(__file__).parent / "Outputs" / "simulation_outputs"
OUTPUT_DIR = Path(__file__).parent / "Outputs" / "analysis_outputs"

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
    """Analyze information theoretic properties of a Markov blanket."""
    try:
        # Get node and blanket time series
        node_series = node_values[:, node]
        
        # Handle empty blanket sets
        internal_nodes = list(blanket['internal'])
        external_nodes = list(blanket['external'])
        
        if not internal_nodes and not external_nodes:
            logger.warning(f"Empty blanket for node {node}")
            return create_empty_info_metrics()
            
        # Get internal and external series
        internal_series = node_values[:, internal_nodes] if internal_nodes else np.array([])
        external_series = node_values[:, external_nodes] if external_nodes else np.array([])
        
        # Calculate information measures
        info_metrics = {
            'mutual_information': {
                'node_internal': float(calculate_blanket_mi(
                    node_series, 
                    np.mean(internal_series, axis=1) if len(internal_series) > 0 else np.array([])
                )),
                'node_external': float(calculate_blanket_mi(
                    node_series,
                    np.mean(external_series, axis=1) if len(external_series) > 0 else np.array([])
                )),
                'internal_external': float(calculate_blanket_mi(
                    np.mean(internal_series, axis=1) if len(internal_series) > 0 else np.array([]),
                    np.mean(external_series, axis=1) if len(external_series) > 0 else np.array([])
                ))
            },
            'transfer_entropy': {
                'internal_to_node': float(calculate_transfer_entropy(
                    np.mean(internal_series, axis=1) if len(internal_series) > 0 else np.array([]),
                    node_series
                )),
                'external_to_node': float(calculate_transfer_entropy(
                    np.mean(external_series, axis=1) if len(external_series) > 0 else np.array([]),
                    node_series
                )),
                'node_to_internal': float(calculate_transfer_entropy(
                    node_series,
                    np.mean(internal_series, axis=1) if len(internal_series) > 0 else np.array([])
                ))
            }
        }
        
        # Calculate information flow only if we have both internal and external nodes
        if len(internal_series) > 0 or len(external_series) > 0:
            info_metrics['information_flow'] = calculate_blanket_flow(
                node_series, 
                internal_series if len(internal_series) > 0 else np.array([]),
                external_series if len(external_series) > 0 else np.array([])
            )
        else:
            info_metrics['information_flow'] = create_empty_flow_result()
        
        return info_metrics
        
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
    """Analyze a single node's Markov blanket."""
    try:
        # Create NetworkX graph for the blanket
        blanket_graph = nx.Graph()
        blanket_graph.add_nodes_from(blanket_structure['internal'])
        
        # Add edges within the blanket
        for i in blanket_structure['internal']:
            for j in blanket_structure['internal']:
                if i < j and markov_blanket.adjacency_matrix[i, j]:
                    blanket_graph.add_edge(i, j)
        
        # Calculate network metrics
        dynamics = calculate_network_metrics(
            node_values[:, list(blanket_structure['internal'])],
            blanket_graph
        ) if len(blanket_structure['internal']) > 1 else {}
        
        # Calculate information metrics
        info_metrics = analyze_blanket_information(
            node_values,
            blanket_structure,
            node
        )
        
        # Generate visualizations
        node_dir = output_dir / f"node_{node}"
        node_dir.mkdir(parents=True, exist_ok=True)
        
        # Plot information flow
        plot_blanket_information_flow(
            node_values,
            blanket_structure,
            node,
            node_dir / f"information_flow_node_{node}.png"
        )
        
        # Generate summary visualization
        generate_blanket_summary(
            dynamics,
            blanket_structure,
            node_dir / f"blanket_summary_{node}.png"
        )
        
        return {
            'structure': {
                'size': len(blanket_structure['internal']),
                'density': nx.density(blanket_graph) if len(blanket_structure['internal']) > 1 else 0.0,
                'clustering': nx.average_clustering(blanket_graph) if len(blanket_structure['internal']) > 1 else 0.0,
                'efficiency': nx.global_efficiency(blanket_graph) if len(blanket_structure['internal']) > 1 else 0.0,
                'total_nodes': blanket_graph.number_of_nodes(),
                'nested_structure': blanket_structure
            },
            'dynamics': dynamics,
            'information': info_metrics
        }
        
    except Exception as e:
        logger.error(f"Error in analyze_node_blanket for node {node}: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return {}

def analyze_simulation_results(sim_file: Path, output_dir: Path) -> None:
    """Analyze Markov blanket results from a simulation file."""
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
            
    except Exception as e:
        logger.error(f"Error processing {sim_file}: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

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

def main():
    """Main function to run Markov blanket analysis."""
    logger.info("Starting Markov Blanket Analysis")
    
    try:
        # Create output directory
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        
        # Get list of simulation files
        sim_files = list(INPUT_DIR.glob("simulation_results_*.json"))
        
        if not sim_files:
            logger.error(f"No simulation files found in {INPUT_DIR}")
            return 1
            
        # Debug: Inspect first simulation file
        inspect_simulation_file(sim_files[0])
            
        # Process each simulation file
        for sim_file in sim_files:
            logger.info(f"Analyzing results in {sim_file}")
            analyze_simulation_results(sim_file, OUTPUT_DIR)
            
        return 0
        
    except Exception as e:
        logger.error(f"Fatal error: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return 1

if __name__ == "__main__":
    sys.exit(main())
