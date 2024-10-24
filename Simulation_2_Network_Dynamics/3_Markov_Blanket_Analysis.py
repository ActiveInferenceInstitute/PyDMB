import sys
from pathlib import Path
import numpy as np
import logging
import warnings
import time
import json

sys.path.append(str(Path(__file__).parent.parent))

from Methods.network_methods import (
    load_graph_from_json,
    analyze_markov_blankets,
    calculate_mi_relationships,
    plot_mi_relationships,
    plot_markov_blanket_sizes,
    plot_mi_relationships_heatmap,
    plot_markov_blanket_network,
    plot_mi_time_series
)

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Constants
INPUT_DIR = Path(__file__).parent / "Outputs" / "simulation_outputs"
OUTPUT_DIR = Path(__file__).parent / "Markov_Blanket_Analysis"

def analyze_simulation_results(input_dir, output_dir):
    """Analyze simulation results and generate Markov blanket analysis."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for scenario_dir in input_dir.iterdir():
        if scenario_dir.is_dir():
            logger.info(f"Analyzing results in {scenario_dir}")
            
            try:
                # Load simulation results
                with open(scenario_dir / "full_simulation_trace.txt", 'r') as f:
                    lines = f.readlines()[2:]  # Skip header lines
                    node_states = np.array([list(map(float, line.strip().split(',')[1:])) for line in lines])
                
                # Load graph structure from node_connections.json
                G = load_graph_from_json(scenario_dir / "node_connections.json")
                
                # Analyze Markov blankets
                blankets = analyze_markov_blankets(G)
                
                # Calculate MI relationships
                relationships = calculate_mi_relationships(node_states, blankets)
                
                # Save results
                output_subdir = output_dir / scenario_dir.name
                output_subdir.mkdir(parents=True, exist_ok=True)
                
                with open(output_subdir / "markov_blankets.json", 'w') as f:
                    json.dump({str(k): list(v) for k, v in blankets.items()}, f, indent=2)
                
                with open(output_subdir / "mi_relationships.json", 'w') as f:
                    json.dump(relationships, f, indent=2)
                
                # Plot MI relationships
                plot_mi_relationships(relationships, output_subdir / "mi_relationships.png")
                
                # Plot Markov blanket sizes
                plot_markov_blanket_sizes(blankets, output_subdir / "markov_blanket_sizes.png")
                
                # New visualizations
                plot_mi_relationships_heatmap(relationships, output_subdir / "mi_relationships_heatmap.png")
                plot_markov_blanket_network(G, blankets, output_subdir / "markov_blanket_network.png")
                plot_mi_time_series(node_states, blankets, relationships, output_subdir / "mi_time_series.png")
                
                # Generate summary statistics
                with open(output_subdir / "markov_blanket_summary.txt", 'w') as f:
                    f.write(f"Markov Blanket Analysis Summary\n")
                    f.write(f"================================\n\n")
                    f.write(f"Number of nodes: {len(G)}\n")
                    f.write(f"Average Markov blanket size: {np.mean([len(b) for b in blankets.values()]):.2f}\n")
                    f.write(f"Median Markov blanket size: {np.median([len(b) for b in blankets.values()]):.2f}\n")
                    f.write(f"Minimum Markov blanket size: {min([len(b) for b in blankets.values()])}\n")
                    f.write(f"Maximum Markov blanket size: {max([len(b) for b in blankets.values()])}\n\n")
                    
                    internal_blanket_mi = [r['internal_blanket_mi'] for r in relationships.values() if not np.isnan(r['internal_blanket_mi'])]
                    internal_external_mi = [r['internal_external_mi'] for r in relationships.values() if not np.isnan(r['internal_external_mi'])]
                    blanket_external_mi = [r['blanket_external_mi'] for r in relationships.values() if not np.isnan(r['blanket_external_mi'])]
                    
                    f.write(f"Average Internal-Blanket MI: {np.mean(internal_blanket_mi):.4f}\n")
                    f.write(f"Average Internal-External MI: {np.mean(internal_external_mi):.4f}\n")
                    f.write(f"Average Blanket-External MI: {np.mean(blanket_external_mi):.4f}\n")
                    
                    f.write(f"\nNumber of nodes with valid MI calculations:\n")
                    f.write(f"Internal-Blanket MI: {len(internal_blanket_mi)}\n")
                    f.write(f"Internal-External MI: {len(internal_external_mi)}\n")
                    f.write(f"Blanket-External MI: {len(blanket_external_mi)}\n")
                
            except Exception as e:
                logger.error(f"Error analyzing results in {scenario_dir}: {str(e)}")
                continue
            
            logger.info(f"Analysis complete for {scenario_dir}")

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
