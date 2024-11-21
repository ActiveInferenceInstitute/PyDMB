"""Markov Blanket Analysis Script"""
import sys
from pathlib import Path
import numpy as np
import logging
import json
from tqdm import tqdm
import time
import traceback
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from Methods.markov_blanket_methods import MarkovBlanket
from Methods.visualization.markov_blanket_viz import (
    plot_blanket_structure,
    plot_blanket_dynamics,
    plot_blanket_information,
    generate_blanket_summary,
    plot_blanket_information_flow,
    plot_global_blanket_summary,
    plot_blanket_hierarchy,
    plot_blanket_transitions,
    plot_global_structure,
    plot_global_dynamics,
    plot_evolution_analysis,
    plot_relationship_analysis
)
from Methods.analysis.markov_blanket import (
    analyze_node_blanket,
    calculate_blanket_mi,
    calculate_blanket_te,
    calculate_blanket_density,
    calculate_blanket_efficiency
)
from Methods.data_loading import load_and_validate_data, extract_simulation_params
from Methods.analysis_utils import convert_to_serializable

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Define directories
INPUT_DIR = Path(__file__).parent / "Outputs" / "simulation_outputs"
OUTPUT_DIR = Path(__file__).parent / "Outputs" / "analysis_outputs"

def analyze_simulation_results(input_dir: Path, output_dir: Path) -> None:
    """Analyze simulation results for Markov blanket patterns."""
    try:
        simulation_files = list(input_dir.glob("simulation_results_*.json"))
        if not simulation_files:
            logger.error("No simulation files found")
            return
            
        for sim_file in simulation_files:
            try:
                logger.info(f"Analyzing results in {sim_file}")
                
                # Load and validate data
                node_values, graph_matrix, data = load_and_validate_data(sim_file)
                params = extract_simulation_params(sim_file)
                
                # Create output directory structure
                analysis_dir = output_dir / f"p{params['p']:.2f}_n{params['n']}"
                blanket_dir = analysis_dir / "markov_blanket"
                
                # Create visualization directories
                vis_dir = blanket_dir / "visualizations"
                for subdir in ['structure', 'dynamics', 'information', 'global']:
                    (vis_dir / subdir).mkdir(parents=True, exist_ok=True)
                    logger.info(f"Created visualization directory: {vis_dir / subdir}")
                    
                # Create node-specific directories
                nodes_dir = blanket_dir / "nodes"
                nodes_dir.mkdir(parents=True, exist_ok=True)
                logger.info(f"Created nodes directory: {nodes_dir}")
                
                # Initialize Markov blanket analysis
                mb = MarkovBlanket(graph_matrix)
                blankets = mb.define_blankets()
                logger.info(f"Defined {len(blankets)} Markov blankets")
                
                # Log blanket information
                for node, blanket in blankets.items():
                    logger.info(f"Node {node} blanket size: {len(blanket)}")
                    logger.info(f"Node {node} blanket members: {blanket}")
                
                # Analyze each node's blanket
                node_results = {}
                evolution_results = {}
                relationship_results = {}
                
                G = nx.from_numpy_array(graph_matrix)
                
                for node in tqdm(range(len(blankets)), desc="Analyzing node blankets"):
                    blanket = blankets[node]
                    node_dir = nodes_dir / f"node_{node}"
                    node_dir.mkdir(exist_ok=True)
                    
                    # Comprehensive node analysis
                    results = analyze_node_blanket(
                        node,
                        blanket,
                        node_values,
                        graph_matrix,
                        node_dir
                    )
                    node_results[node] = results
                    
                    # Generate visualizations
                    # Structure visualization
                    plot_blanket_structure(
                        results['structure'],
                        node_dir / "structure",
                        node,
                        G,
                        blanket
                    )
                    
                    # Dynamics visualization
                    plot_blanket_dynamics(
                        results['dynamics'],
                        node_values,
                        node_dir / "dynamics",
                        node,
                        blanket
                    )
                    
                    # Information visualization
                    plot_blanket_information(
                        results['information'],
                        node_dir / "information",
                        node
                    )
                    
                    # Copy to global visualization directory
                    plot_blanket_structure(
                        results['structure'],
                        vis_dir / "structure",
                        node,
                        G,
                        blanket
                    )
                    
                    plot_blanket_dynamics(
                        results['dynamics'],
                        node_values,
                        vis_dir / "dynamics",
                        node,
                        blanket
                    )
                    
                    plot_blanket_information(
                        results['information'],
                        vis_dir / "information",
                        node
                    )
                    
                    # Generate summary
                    generate_blanket_summary(
                        results,
                        node_dir,
                        node
                    )
                    
                    # Track evolution and relationships
                    evolution_results[node] = results['dynamics']['temporal_evolution']
                    logger.debug(f"Evolution results for node {node}: {len(results['dynamics']['temporal_evolution']['temporal_metrics'])} metrics")
                    
                    relationship_results[node] = {}
                    
                    # Calculate relationships
                    for other_node, other_blanket in blankets.items():
                        if other_node != node:
                            try:
                                # Calculate path length with safe handling of disconnected nodes
                                try:
                                    distance = nx.shortest_path_length(G, node, other_node)
                                except nx.NetworkXNoPath:
                                    distance = float('inf')
                                    
                                # Calculate overlap ratio
                                blanket_set = set(blanket)
                                other_set = set(other_blanket)
                                union_size = len(blanket_set | other_set)
                                
                                relationship_results[node][other_node] = {
                                    'overlap_ratio': (len(blanket_set & other_set) / 
                                                    union_size if union_size > 0 else 0.0),
                                    'distance': distance,
                                    'connected': distance != float('inf')
                                }
                                
                            except Exception as e:
                                logger.error(f"Error calculating relationship between nodes {node} and {other_node}: {str(e)}")
                                relationship_results[node][other_node] = {
                                    'overlap_ratio': 0.0,
                                    'distance': float('inf'),
                                    'connected': False
                                }
                
                # Generate global visualizations
                logger.info("Generating global visualizations...")
                plot_global_structure(graph_matrix, blankets, vis_dir / 'global')
                plot_global_dynamics(node_values, blankets, vis_dir / 'global')
                plot_evolution_analysis(evolution_results, vis_dir / 'global')
                plot_relationship_analysis(relationship_results, graph_matrix, vis_dir / 'global')
                
                # Generate global summary
                plot_global_blanket_summary(
                    node_results,
                    node_values,
                    graph_matrix,
                    vis_dir / 'global'
                )
                
                # Save all results
                results_file = blanket_dir / "markov_blanket_analysis.json"
                with open(results_file, 'w') as f:
                    json.dump(convert_to_serializable({
                        'node_results': node_results,
                        'evolution_results': evolution_results,
                        'relationship_results': relationship_results,
                        'parameters': params
                    }), f, indent=2)
                logger.info(f"Saved analysis results to {results_file}")
                    
                logger.info(f"Analysis complete for {sim_file}")
                
            except Exception as e:
                logger.error(f"Error processing {sim_file}: {str(e)}")
                logger.error(f"Traceback: {traceback.format_exc()}")
                continue
                
    except Exception as e:
        logger.error(f"Error in analysis: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

def main():
    """Main function to run Markov blanket analysis."""
    logger.info("Starting Markov Blanket Analysis")
    
    try:
        # Create output directory
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        
        # Run analysis
        start_time = time.time()
        analyze_simulation_results(INPUT_DIR, OUTPUT_DIR)
        execution_time = time.time() - start_time
        
        logger.info(f"Analysis complete. Total execution time: {execution_time:.2f} seconds")
        
    except Exception as e:
        logger.error(f"Fatal error: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return 1
        
    return 0

if __name__ == "__main__":
    sys.exit(main())
