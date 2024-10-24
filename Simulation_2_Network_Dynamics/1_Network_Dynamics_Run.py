import os
import sys
from pathlib import Path
import numpy as np
import networkx as nx
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import warnings
import time
import json
import psutil
import traceback

# Add the project root directory to the Python path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from Methods.network_methods import process_p_value, save_simulation_results

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - [%(threadName)s] - %(message)s')
logger = logging.getLogger(__name__)

# Variables
OUTPUT_DIR = Path(__file__).parent / "Outputs"
NODE_COUNTS = [8, 16, 32, 64, 128]
CONNECT_FRAC = [.05, .1, .2]
SEED = 773
TIME_STEPS = 200
NUM_THREADS = 10  # Specify the number of CPU threads

def run_simulation(p, n, time_steps, seed):
    """Run a single simulation with given parameters."""
    logger.info(f"[p={p:.2f}, n={n}] Starting simulation")
    try:
        _, results, graphs, node_values = process_p_value(p, [n], time_steps, seed)
        logger.info(f"[p={p:.2f}, n={n}, steps={time_steps}] Simulation completed successfully")
        # Ensure graphs[0] is a NumPy array
        if isinstance(graphs[0], np.ndarray):
            graph_matrix = graphs[0]
            logger.debug(f"Graph matrix is a NumPy array with shape {graph_matrix.shape}")
        elif isinstance(graphs[0], nx.Graph):
            graph_matrix = nx.to_numpy_array(graphs[0])
            logger.debug(f"Converted NetworkX graph to NumPy array with shape {graph_matrix.shape}")
        else:
            raise TypeError(f"Unsupported graph type: {type(graphs[0])}")
        return p, n, graph_matrix, node_values[0]
    except Exception as e:
        logger.error(f"[p={p:.2f}, n={n}, steps={time_steps}] Error in simulation: {str(e)}")
        logger.error(traceback.format_exc())
        return p, n, np.array([]), None  # Return an empty array if there's an error

def main():
    start_time = time.time()
    logger.info(f"Starting Field of Nodes multi-threaded analysis with {NUM_THREADS} threads")
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory created: {OUTPUT_DIR}")
    
    all_graphs = {}
    all_node_values = {}

    total_simulations = len(CONNECT_FRAC) * len(NODE_COUNTS)
    logger.info(f"Running {total_simulations} simulations in total")
    logger.info(f"Node counts: {NODE_COUNTS}")
    logger.info(f"Connectivity fractions: {CONNECT_FRAC}")
    logger.info(f"Time steps: {TIME_STEPS}")

    with ThreadPoolExecutor(max_workers=NUM_THREADS) as executor:
        futures = [executor.submit(run_simulation, p, n, TIME_STEPS, SEED) 
                   for p in CONNECT_FRAC for n in NODE_COUNTS]
        
        for future in tqdm(as_completed(futures), total=total_simulations, desc="Processing simulations"):
            p, n, graph, node_values = future.result()
            if graph is not None and node_values is not None:
                if p not in all_graphs:
                    all_graphs[p] = {}
                    all_node_values[p] = {}
                all_graphs[p][n] = graph
                all_node_values[p][n] = node_values
                logger.info(f"[p={p:.2f}, n={n}, steps={TIME_STEPS}] Processing completed")
            else:
                logger.warning(f"[p={p:.2f}, n={n}, steps={TIME_STEPS}] Simulation failed, skipping results")

    logger.info("All simulations complete")

    # Save simulation results
    output_dir = OUTPUT_DIR / 'simulation_outputs'
    output_dir.mkdir(parents=True, exist_ok=True)
    for p in CONNECT_FRAC:
        for n in NODE_COUNTS:
            if n in all_node_values.get(p, {}):
                save_simulation_results(all_node_values[p][n], all_graphs[p][n], p, n, output_dir)
            else:
                logger.warning(f"[p={p:.2f}, n={n}] No results to save")

    logger.info(f"All simulation outputs saved in {output_dir}")

    end_time = time.time()
    execution_time = end_time - start_time
    logger.info(f"Analysis complete. Total execution time: {execution_time:.2f} seconds")

if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        main()
