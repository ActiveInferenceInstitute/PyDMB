import sys
from pathlib import Path
import numpy as np
import logging
import warnings
import time
import json
import networkx as nx
import argparse

sys.path.append(str(Path(__file__).parent.parent))

from Methods.mi_methods import (
    calculate_mi_relationships,
    plot_mi_relationships,
    plot_mi_relationships_heatmap,
    plot_markov_blanket_sizes,
    plot_markov_blanket_network,
    plot_mi_time_series
)
from Methods.markov_blanket_methods import analyze_markov_blanket

# Set up logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Introduce command-line arguments for input and output directories
parser = argparse.ArgumentParser(description="Perform Markov Blanket Analysis on simulation data.")
parser.add_argument('--input_dir', type=Path, default=Path(__file__).parent / "Outputs" / "simulation_outputs",
                    help='Path to the input directory containing simulation outputs')
parser.add_argument('--output_dir', type=Path, default=Path(__file__).parent / "Markov_Blanket_Analysis",
                    help='Path to the output directory for analysis results')
args = parser.parse_args()

INPUT_DIR = args.input_dir
OUTPUT_DIR = args.output_dir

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
            
            # Create a subdirectory for each graph
            graph_subdir = output_dir / simulation_file.stem
            graph_subdir.mkdir(parents=True, exist_ok=True)
            
            # Analyze Markov blankets
            logger.debug("Analyzing Markov blankets...")
            blankets, dysfunction_indices, dmbs = analyze_markov_blanket(interaction_matrix, node_states)
            logger.debug("Markov blankets analyzed successfully.")
            
            # Calculate MI relationships
            logger.debug("Calculating MI relationships...")
            relationships = calculate_mi_relationships(node_states, blankets)
            logger.debug("MI relationships calculated successfully.")
            
            # Save Blanket and External States
            analysis_subdir = graph_subdir / "Blanket_Analysis"
            analysis_subdir.mkdir(parents=True, exist_ok=True)
            
            for node, blanket in blankets.items():
                external = list(set(G.nodes()) - set(blanket) - {node})
                
                # Save Blanket and External lists along with MI and Correlation
                node_analysis = {
                    "internal_state": node_states[:, node].tolist(),
                    "blanket": blanket,
                    "external": external,
                    "relationships": {
                        "internal_blanket_mi": relationships.get(node, {}).get('internal_blanket_mi', None),
                        "internal_blanket_correlation": relationships.get(node, {}).get('internal_blanket_correlation', None),
                        "internal_external_mi": relationships.get(node, {}).get('internal_external_mi', None),
                        "internal_external_correlation": relationships.get(node, {}).get('internal_external_correlation', None),
                        "blanket_external_mi": relationships.get(node, {}).get('blanket_external_mi', None),
                        "blanket_external_correlation": relationships.get(node, {}).get('blanket_external_correlation', None)
                    }
                }
                
                with open(analysis_subdir / f"node_{node}_analysis.json", 'w') as f_node:
                    json.dump(node_analysis, f_node, indent=2)
            
            logger.debug(f"Blanket and External states saved for all nodes in {analysis_subdir}")
            
            # Perform Visualizations
            logger.debug("Generating visualizations...")
            plot_markov_blanket_sizes(blankets, graph_subdir / "markov_blanket_sizes.png")
            plot_markov_blanket_network(G, blankets, graph_subdir / "markov_blanket_network.png")
            plot_mi_relationships(relationships, graph_subdir / "mi_relationships.png")
            plot_mi_relationships_heatmap(relationships, graph_subdir / "mi_relationships_heatmap.png")
            plot_mi_time_series(node_states, blankets, relationships, graph_subdir / "mi_time_series.png")
            create_static_network_visualization(G, graph_subdir / "static_network.png")
            logger.debug("Visualizations generated successfully.")
            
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
