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

from Field_of_Nodes_Methods import (
    process_p_value, create_faceted_timeseries_plot, create_network_animation_gif
)

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Constants
OUTPUT_DIR = Path(__file__).parent / "1_Field_of_Nodes_baseline"
NODE_COUNTS = [10, 50]  # Reduced to 2 options: minimum and maximum
P_VALUES = [0.01, 0.5]  # Reduced to 2 options: minimum and maximum
SEED = 42
TIME_STEPS = 100  # Increased to 100 for better visualization of dynamics

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_graphs = {}
    all_node_values = {}
    all_mi_scores = {}

    total_graphs = len(P_VALUES) * len(NODE_COUNTS)
    logger.info(f"Generating {total_graphs} graphs in total")

    with ProcessPoolExecutor() as executor:
        futures = [executor.submit(process_p_value, p, NODE_COUNTS, TIME_STEPS, SEED) for p in P_VALUES]
        for future in tqdm(as_completed(futures), total=len(P_VALUES), desc="Processing p values"):
            p, _, graphs, node_values, mi_scores = future.result()
            all_graphs[p] = graphs
            all_node_values[p] = node_values
            all_mi_scores[p] = mi_scores

    # Create faceted timeseries plot
    faceted_timeseries_path = OUTPUT_DIR / 'faceted_mi_timeseries.png'
    create_faceted_timeseries_plot(all_mi_scores, P_VALUES, NODE_COUNTS, faceted_timeseries_path)
    logger.info(f"Faceted MI timeseries plot saved to {faceted_timeseries_path}")

    # Create network animation GIFs
    for p in P_VALUES:
        for i, n in enumerate(NODE_COUNTS):
            G = nx.from_numpy_array(all_graphs[p][i])
            node_values = all_node_values[p][i]
            gif_path = OUTPUT_DIR / f'network_animation_p{p:.2f}_n{n}.gif'
            create_network_animation_gif(G, node_values, gif_path)
            logger.info(f"Network animation GIF saved to {gif_path}")

    logger.info("Analysis complete.")

if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        main()