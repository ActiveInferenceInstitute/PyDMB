import os
import sys
from pathlib import Path
import numpy as np
import networkx as nx
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import warnings
import time
import json

sys.path.append(str(Path(__file__).parent.parent))

from Field_of_Nodes_Methods import (
    process_p_value, create_faceted_timeseries_plot, create_network_animation_gif,
    create_node_values_timeseries_plot, generate_faceted_mi_timeseries
)

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Constants
OUTPUT_DIR = Path(__file__).parent / "1_Field_of_Nodes_baseline"
NODE_COUNTS = [10, 50]  
CONNECT_FRAC = [0.3, 0.7]  
SEED = 42
TIME_STEPS = 200

def save_simulation_results(node_values, p, n, output_dir):
    """Save simulation results to a JSON file."""
    results = {
        "connectivity_fraction": p,
        "node_count": n,
        "time_steps": len(node_values),
        "node_values": node_values.tolist()
    }
    
    filename = f"simulation_results_p{p:.2f}_n{n}.json"
    filepath = output_dir / filename
    
    with open(filepath, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"Simulation results saved to {filepath}")

def main():
    start_time = time.time()
    logger.info("Starting Field of Nodes baseline analysis")
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory created: {OUTPUT_DIR}")
    
    all_graphs = {}
    all_node_values = {}
    all_mi_scores = {}

    total_graphs = len(CONNECT_FRAC) * len(NODE_COUNTS)
    logger.info(f"Generating {total_graphs} graphs in total")
    logger.info(f"Node counts: {NODE_COUNTS}")
    logger.info(f"Connectivity fractions: {CONNECT_FRAC}")
    logger.info(f"Time steps: {TIME_STEPS}")

    with ProcessPoolExecutor() as executor:
        futures = []
        for p in CONNECT_FRAC:
            logger.info(f"Submitting task for connectivity fraction: {p}")
            future = executor.submit(process_p_value, p, NODE_COUNTS, TIME_STEPS, SEED)
            futures.append(future)
        
        for future in tqdm(as_completed(futures), total=len(CONNECT_FRAC), desc="Processing connectivity fractions"):
            try:
                p, _, graphs, node_values, mi_scores = future.result()
                all_graphs[p] = graphs
                all_node_values[p] = node_values
                all_mi_scores[p] = mi_scores
                logger.info(f"Completed processing for connectivity fraction: {p}")
            except Exception as e:
                logger.error(f"Error processing connectivity fraction: {e}")

    logger.info("Graph generation and analysis complete")

    # Prepare the simulation results in the format expected by generate_faceted_mi_timeseries
    simulation_results = {}
    for p in CONNECT_FRAC:
        simulation_results[p] = {}
        for i, n in enumerate(NODE_COUNTS):
            simulation_results[p][n] = {
                'node_states': all_node_values[p][i],
                'graph_structure': all_graphs[p][i]
            }
    
    output_dir = OUTPUT_DIR / 'simulation_outputs'
    generate_faceted_mi_timeseries(simulation_results, output_dir)
    logger.info(f"All simulation outputs saved in {output_dir}")

    end_time = time.time()
    execution_time = end_time - start_time
    logger.info(f"Analysis complete. Total execution time: {execution_time:.2f} seconds")

if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        main()