import os
import sys
from pathlib import Path
import numpy as np
import json
import logging
import re
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import concurrent.futures
import networkx as nx

# Add the project root directory to the Python path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from Methods.mi_methods import (
    kraskov_mi, mutual_information_histogram, correlation_based_mi,
    calculate_mi_timeseries, plot_faceted_mi_timeseries, plot_mi_timeseries, plot_mi_heatmap,
    plot_dyad_traces, create_static_network_visualization, create_network_animation_gif
)

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Variables
INPUT_DIR = Path(__file__).parent / "Outputs" / "simulation_outputs"
OUTPUT_DIR = Path(__file__).parent / "Outputs" / "analysis_outputs"

NUM_THREADS = 8 # Specify the number of CPU threads to use

def load_simulation_results(file_path: Path) -> dict:
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
        logger.info(f"Loaded simulation results from {file_path}")
        return data
    except Exception as e:
        logger.error(f"Failed to load simulation results from {file_path}: {e}")
        return {}

def analyze_simulation(file_path):
    logger.info(f"Loading simulation results from {file_path}")
    results = load_simulation_results(file_path)
    
    # Check if 'node_values' key exists
    if 'node_values' not in results:
        logger.error(f"Missing 'node_values' in {file_path.name}")
        return None, None, None, None, None  # Return consistent values
    
    node_values = np.array(results['node_values'])
    
    mi_methods = {
        'kraskov': kraskov_mi,
        'histogram': mutual_information_histogram,
        'correlation': correlation_based_mi
    }
    
    logger.info(f"Calculating mutual information scores for {file_path.name}")
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=RuntimeWarning)
        mi_scores = calculate_mi_timeseries(node_values, mi_methods, results['connectivity_fraction'], results['node_count'])
    
    return mi_scores, results['connectivity_fraction'], results['node_count'], node_values, results  # Return results as well

def analyze_simulation_wrapper(file_path):
    logger.info(f"Analyzing simulation file: {file_path.name}")
    try:
        mi_scores, p, n, node_values, results = analyze_simulation(file_path)
        
        # Check if the analysis was successful
        if mi_scores is None or p is None or n is None or node_values is None:
            logger.error(f"Skipping analysis for {file_path.name} due to missing data")
            return None
        
        # Create parameter-specific output sub-folder
        output_subdir = OUTPUT_DIR / f"p{p:.2f}_n{n}"
        output_subdir.mkdir(parents=True, exist_ok=True)
        
        # Save MI scores to a file in the specific output sub-folder
        mi_scores_file = output_subdir / f'simulation_results_p{p:.2f}_n{n}.mi_scores.json'
        with open(mi_scores_file, 'w') as f:
            json.dump({method: scores.tolist() for method, scores in mi_scores.items()}, f, indent=2)
        logger.info(f"Mutual information scores saved to {mi_scores_file}")
        
        for method, scores in mi_scores.items():
            if isinstance(scores, np.ndarray):
                plot_mi_timeseries({method: scores}, p, n, output_subdir / f'mi_timeseries_{method}.png')
                plot_mi_heatmap(scores[-1], p, n, output_subdir / f'mi_heatmap_{method}.png')
                plot_dyad_traces(scores, p, n, output_subdir / f'dyad_traces_{method}.png')
            else:
                logger.error(f"Unexpected data format for {method} scores in {file_path.name}")
        
        # Visualize network topology
        if 'graph_matrix' in results:
            G = nx.from_numpy_array(np.array(results['graph_matrix']))
            create_static_network_visualization(G, output_subdir / f'static_network.png')
            create_network_animation_gif(G, node_values, output_subdir / f'network_evolution.gif')
        else:
            logger.error(f"'graph_matrix' not found in {file_path.name}. Skipping network visualization.")
        
        logger.info(f"Analysis completed for {file_path.name}")
        return p, n, mi_scores
    except Exception as e:
        logger.error(f"Error in analysis for {file_path.name}: {str(e)}")
        logger.error(f"Traceback: ", exc_info=True)
        return None

def visualize_graph(G: nx.Graph, output_dir: Path):
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        static_path = output_dir / 'static_network.png'
        animation_path = output_dir / 'network_evolution.gif'
        
        create_static_network_visualization(G, static_path)
        create_network_animation_gif(G, node_values, animation_path)
        
        logger.info(f"Visualizations saved to {output_dir}")
    except Exception as e:
        logger.error(f"Failed to create visualizations for {output_dir}: {e}")

def main():
    logger.info("Starting Field of Nodes analysis")
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory created: {OUTPUT_DIR}")
    
    all_mi_scores = {}

    # Get all simulation result files, excluding .mi_scores.json files
    simulation_files = [f for f in INPUT_DIR.glob('simulation_results_*.json') if not f.name.endswith('.mi_scores.json')]
    logger.info(f"Found {len(simulation_files)} simulation result files")

    # Use ThreadPoolExecutor for multi-threading
    with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_THREADS) as executor:
        future_to_file = {executor.submit(analyze_simulation_wrapper, file_path): file_path for file_path in simulation_files}
        
        for future in tqdm(concurrent.futures.as_completed(future_to_file), total=len(simulation_files), desc="Analyzing simulations"):
            file_path = future_to_file[future]
            try:
                result = future.result()
                if result is not None:
                    p, n, mi_scores = result
                    if p not in all_mi_scores:
                        all_mi_scores[p] = {}
                    all_mi_scores[p][n] = mi_scores
            except Exception as e:
                logger.error(f"Error processing {file_path}: {str(e)}")

    # Generate faceted MI timeseries plot
    try:
        if all_mi_scores:
            faceted_output_path = OUTPUT_DIR / 'faceted_mi_timeseries.png'
            plot_faceted_mi_timeseries(all_mi_scores, faceted_output_path)
            logger.info(f"Faceted MI timeseries plot saved in {faceted_output_path}")
        else:
            logger.warning("No MI scores available to plot.")
    except Exception as e:
        logger.error(f"Error generating faceted MI timeseries plot: {str(e)}")
        logger.error(f"Traceback: ", exc_info=True)

    logger.info("Analysis complete")

if __name__ == "__main__":
    main()
