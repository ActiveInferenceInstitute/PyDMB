import os
import sys
from pathlib import Path
import numpy as np
import networkx as nx
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import warnings

sys.path.append(str(Path(__file__).parent.parent))

from Methods import apply_all_MI_measures, ensure_directory_exists
from PyDMB.Methods.PyDMB_visualization_methods import (
    plot_mi_measures_vs_graph_size,
    create_summary_plot,
    visualize_matrices
)

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Constants
OUTPUT_DIR = Path(__file__).parent / "Example_2"
NODE_COUNTS = range(10, 201, 10)
P_VALUES = np.linspace(0.01, 0.5, 10)
SEED = 42

def generate_and_analyze_graph(n: int, p: float) -> tuple:
    """Generate and analyze a graph with given parameters."""
    logger.debug(f"Generating graph with n={n} nodes and p={p:.2f}")
    G = nx.erdos_renyi_graph(n=n, p=p, seed=SEED)
    results = apply_all_MI_measures(G)
    
    for method, value in results.items():
        if isinstance(value, str) and value.startswith("Error:"):
            logger.warning(f"Error in method {method} for n={n}: {value}")
            results[method] = np.nan
        elif isinstance(value, (list, np.ndarray)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                results[method] = np.nanmean(value) if len(value) > 0 else np.nan
        elif not np.isfinite(value):
            logger.warning(f"Non-finite value for method {method} with n={n}")
            results[method] = np.nan
    
    return results, nx.to_numpy_array(G)

def process_p_value(p: float):
    """Process a single p value."""
    logger.info(f"Starting analysis for p={p:.2f}")
    results = {method: [] for method in apply_all_MI_measures(nx.Graph())}
    graphs = []
    
    for n in NODE_COUNTS:
        graph_results, graph_matrix = generate_and_analyze_graph(n, p)
        graphs.append(graph_matrix)  # Store as a list of matrices
        for method, value in graph_results.items():
            results[method].append(value)
    
    # Filter out methods with all NaN values
    valid_results = {method: values for method, values in results.items() if not np.all(np.isnan(values))}
    
    if valid_results:
        plot_mi_measures_vs_graph_size(p, valid_results, NODE_COUNTS, OUTPUT_DIR)
    else:
        logger.warning(f"No valid results for p={p:.2f}")
    
    return p, results, graphs  # Return graphs as a list

def main():
    ensure_directory_exists(OUTPUT_DIR)
    all_results = {}
    all_graphs = {}

    total_graphs = len(P_VALUES) * len(NODE_COUNTS)
    logger.info(f"Generating {total_graphs} graphs in total")

    with ProcessPoolExecutor() as executor:
        futures = [executor.submit(process_p_value, p) for p in P_VALUES]
        for future in tqdm(as_completed(futures), total=len(P_VALUES), desc="Processing p values"):
            p, results, graphs = future.result()
            all_results[p] = results
            all_graphs[p] = graphs
            
            # Log information about the graphs generated for this p value
            logger.info(f"Generated {len(graphs)} graphs for p={p:.2f}")
            for n, graph in zip(NODE_COUNTS, graphs):
                edge_count = np.sum(graph) // 2  # Divide by 2 as the matrix is symmetric
                connectivity = edge_count / (n * (n - 1) / 2)
                logger.info(f"  Graph with {n} nodes: {edge_count} edges, connectivity {connectivity:.4f}")

    # Save all graphs as a dictionary of lists
    np.save(OUTPUT_DIR / "all_graphs.npy", all_graphs)

    create_summary_plot(all_results, NODE_COUNTS, OUTPUT_DIR)
    visualize_matrices(all_results, NODE_COUNTS, P_VALUES, OUTPUT_DIR, "MI_Measures_Matrix")
    logger.info("Analysis complete. All results and graphs saved.")

if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        main()