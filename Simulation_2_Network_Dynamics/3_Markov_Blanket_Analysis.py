import sys
from pathlib import Path
import numpy as np
import logging
import warnings
import time
import json
import networkx as nx
import argparse
from sklearn.feature_selection import mutual_info_regression

sys.path.append(str(Path(__file__).parent.parent))

from Methods.mi_methods import (
    calculate_mi_relationships,
    plot_mi_relationships,
    plot_mi_relationships_heatmap,
    plot_markov_blanket_sizes,
    plot_markov_blanket_network,
    plot_mi_time_series,
    calculate_mutual_information,
    get_node_states
)
from Methods.markov_blanket_methods import analyze_markov_blanket

# Set up logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Introduce command-line arguments for input and output directories
parser = argparse.ArgumentParser(description="Perform Markov Blanket Analysis on simulation data.")
parser.add_argument('--input_dir', type=Path, default=Path(__file__).parent / "Outputs" / "simulation_outputs",
                    help='Path to the input directory containing simulation outputs')
parser.add_argument('--output_dir', type=Path, default=Path(__file__).parent / "Outputs" / "analysis_outputs",
                    help='Path to the output directory for analysis results')
args = parser.parse_args()

INPUT_DIR = args.input_dir
OUTPUT_DIR = args.output_dir

def convert_to_serializable(obj):
    """Convert numpy types to Python native types for JSON serialization."""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return [float(x) for x in obj]
    elif isinstance(obj, dict):
        return {str(k): convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple, set)):
        return [convert_to_serializable(x) for x in obj]
    return obj

def analyze_simulation_results(input_dir, output_dir):
    """Analyze simulation results and generate Markov blanket analysis."""
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.debug(f"Input directory set to: {input_dir}")
    logger.debug(f"Output directory set to: {output_dir}")
    
    if not input_dir.exists() or not any(input_dir.glob("simulation_results_*.json")):
        logger.error(f"Input directory {input_dir} is empty or does not exist.")
        return
    
    # Iterate over all simulation result JSON files directly in the input directory
    simulation_files = list(input_dir.glob("simulation_results_*.json"))
    
    if not simulation_files:
        logger.warning(f"No simulation result files found in {input_dir}. Skipping analysis.")
        return
    
    for simulation_file in simulation_files:
        logger.info(f"Analyzing results in {simulation_file}")
        
        try:
            logger.debug(f"Processing file: {simulation_file}")
            
            # Load simulation results from JSON
            logger.debug("Loading simulation results from JSON...")
            with open(simulation_file, 'r') as f:
                data = json.load(f)
                
                # Validate JSON structure
                if 'node_values' not in data or 'graph_matrix' not in data:
                    logger.error(f"Missing required data fields in {simulation_file}.")
                    continue
                
                node_states = np.array(data['node_values'])  # Shape: (n_time_steps, n_nodes)
                interaction_matrix = np.array(data['graph_matrix'])
                
                # Check if node_states or interaction_matrix is empty
                if node_states.size == 0 or interaction_matrix.size == 0:
                    logger.error(f"No node values or interaction matrix found in {simulation_file}.")
                    continue
                
                # Ensure node_states has the correct shape
                if node_states.ndim != 2 or interaction_matrix.ndim != 2:
                    logger.error(f"Invalid data shape in {simulation_file}. Expected 2D arrays.")
                    continue
                
                if node_states.shape[1] != interaction_matrix.shape[0]:
                    logger.error(f"Mismatch between node states and interaction matrix dimensions in {simulation_file}.")
                    continue
                
            logger.debug(f"Loaded simulation data with {node_states.shape[1]} nodes and {node_states.shape[0]} time steps.")
            
            # Create graph from interaction matrix
            logger.debug("Creating graph from interaction matrix...")
            G = nx.from_numpy_array(interaction_matrix)
            logger.debug(f"Graph created with {len(G.nodes)} nodes and {len(G.edges)} edges.")
            
            # Extract simulation parameters from filename and create output directory
            simulation_name = simulation_file.stem.replace('simulation_results_', '')
            analysis_dir = output_dir / simulation_name
            analysis_dir.mkdir(parents=True, exist_ok=True)
            
            # Create subdirectories for different analyses
            markov_blanket_dir = analysis_dir / "markov_blanket"
            mi_dir = analysis_dir / "mutual_information"
            markov_blanket_dir.mkdir(parents=True, exist_ok=True)
            mi_dir.mkdir(parents=True, exist_ok=True)

            # Analyze Markov blankets
            logger.debug("Analyzing Markov blankets...")
            blankets, dysfunction_indices, dmbs, info_analysis = analyze_markov_blanket(interaction_matrix, node_states)
            logger.debug("Markov blankets analyzed successfully.")
            
            # Save information analysis results
            info_analysis_path = markov_blanket_dir / "information_analysis.json"
            with open(info_analysis_path, 'w') as f:
                json.dump(info_analysis, f, indent=2)
            logger.info(f"Saved information analysis to {info_analysis_path}")

            # Use info_analysis results for visualization
            relationships = info_analysis['information_measures']
            
            # Calculate MI relationships with proper error handling
            logger.debug("Calculating MI relationships...")
            relationships = {}
            node_states_analysis = {}
            
            for node in range(node_states.shape[1]):
                # Get node's states using the helper function
                states = get_node_states(node_states, node, blankets.get(node, []))
                
                # Convert states to serializable format
                node_states_analysis[str(node)] = {
                    "states": {
                        "internal": convert_to_serializable(states["internal_state"]),
                        "blanket": convert_to_serializable(states["blanket_state"]),
                        "external": convert_to_serializable(states["external_state"])
                    },
                    "blanket_nodes": convert_to_serializable(states["blanket_nodes"]),
                    "external_nodes": convert_to_serializable(states["external_nodes"])
                }
                
                logger.debug(f"Node {node} state analysis:"
                            f"\n  Blanket size: {len(states['blanket_nodes'])}"
                            f"\n  External nodes: {len(states['external_nodes'])}"
                            f"\n  Time steps: {len(states['internal_state'])}")
                
                # Calculate MI relationships
                relationships[str(node)] = {
                    "internal_blanket_mi": float(calculate_mutual_information(
                        states["internal_state"],
                        states["blanket_state"]
                    ) if states["blanket_nodes"] else 0.0),
                    "internal_external_mi": float(calculate_mutual_information(
                        states["internal_state"],
                        states["external_state"]
                    ) if states["external_nodes"] else 0.0),
                    "blanket_external_mi": float(calculate_mutual_information(
                        states["blanket_state"],
                        states["external_state"]
                    ) if states["blanket_nodes"] and states["external_nodes"] else 0.0)
                }
                
                logger.debug(f"Node {node} MI relationships: {relationships[str(node)]}")
            
            # Save node states analysis
            with open(mi_dir / "node_states_analysis.json", 'w') as f:
                json.dump(convert_to_serializable(node_states_analysis), f, indent=2)
            logger.info(f"Saved node states analysis to {mi_dir / 'node_states_analysis.json'}")
            
            # Save MI relationships
            with open(mi_dir / "mi_relationships.json", 'w') as f:
                json.dump(convert_to_serializable(relationships), f, indent=2)
            logger.info(f"Saved MI relationships to {mi_dir / 'mi_relationships.json'}")
            
            # Save Markov blanket analysis results
            blanket_analysis = {
                "blankets": {str(k): convert_to_serializable(v) for k, v in blankets.items()},
                "dysfunction_indices": convert_to_serializable(dysfunction_indices),
                "dysfunctional_markov_blankets": convert_to_serializable(dmbs),
                "network_info": {
                    "n_nodes": len(G.nodes()),
                    "n_edges": len(G.edges()),
                    "n_dmbs": len(dmbs)
                }
            }
            
            with open(markov_blanket_dir / "markov_blanket_analysis.json", 'w') as f:
                json.dump(blanket_analysis, f, indent=2)
            
            # Save detailed per-node Markov blanket information
            detailed_blankets = {}
            for node, blanket in blankets.items():
                upstream = convert_to_serializable([n for n in blanket if interaction_matrix[n, node] > 0])
                downstream = convert_to_serializable([n for n in blanket if interaction_matrix[node, n] > 0])
                co_parents = convert_to_serializable(list(set(blanket) - set(upstream) - set(downstream)))
                
                detailed_blankets[str(node)] = {
                    "upstream": upstream,
                    "downstream": downstream,
                    "co_parents": co_parents,
                    "dysfunction_index": float(dysfunction_indices[node]),
                    "is_dmb": node in dmbs
                }
            
            with open(markov_blanket_dir / "detailed_markov_blankets.json", 'w') as f:
                json.dump(detailed_blankets, f, indent=2)
            
            # Generate visualizations
            plot_mi_relationships(relationships, mi_dir / "mi_relationships.png")
            plot_mi_relationships_heatmap(relationships, mi_dir / "mi_relationships_heatmap.png")
            plot_mi_time_series(node_states, blankets, relationships, mi_dir / "mi_time_series.png")
            plot_markov_blanket_sizes(blankets, markov_blanket_dir / "markov_blanket_sizes.png")
            plot_markov_blanket_network(G, blankets, markov_blanket_dir / "markov_blanket_network.png")
            
        except Exception as e:
            logger.error(f"Error analyzing results in {simulation_file}: {str(e)}")
            continue
            
        logger.info(f"Analysis complete for {simulation_file}")

def main():
    start_time = time.time()
    logger.info("Starting Markov Blanket Analysis")
    
    analyze_simulation_results(INPUT_DIR, OUTPUT_DIR)
    
    end_time = time.time()
    execution_time = end_time - start_time
    logger.info(f"Analysis complete. Total execution time: {execution_time:.2f} seconds")

if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        main()
