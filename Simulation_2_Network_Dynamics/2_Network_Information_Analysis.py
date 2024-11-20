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
from typing import Tuple, Dict
from scipy.stats import pearsonr

# Add the project root directory to the Python path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from Methods.mi_methods import (
    kraskov_mi, mutual_information_histogram, correlation_based_mi,
    calculate_mi_timeseries, plot_faceted_mi_timeseries, plot_mi_timeseries, plot_mi_heatmap,
    plot_dyad_traces, create_static_network_visualization, create_network_animation_gif
)
from Methods.selectability_methods import calculate_selectability_dynamics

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

def analyze_simulation(file_path: Path) -> Tuple[np.ndarray, float, int, np.ndarray, Dict]:
    """Analyze a single simulation result file."""
    logger.info(f"Loading simulation results from {file_path}")
    try:
        # Create output subdirectory based on file parameters
        match = re.search(r'p([\d.]+)_n(\d+)', file_path.stem)
        if match:
            p, n = float(match.group(1)), int(match.group(2))
            output_subdir = OUTPUT_DIR / f"p{p:.2f}_n{n}"
            output_subdir.mkdir(parents=True, exist_ok=True)
        else:
            raise ValueError(f"Could not extract parameters from filename: {file_path.name}")
            
        with open(file_path, 'r') as f:
            results = json.load(f)
        
        # Get burn-in information and verify
        sim_params = results.get('simulation_params', {})
        burn_in = sim_params.get('burn_in_steps', 0)
        total_steps = sim_params.get('total_steps', 0)
        actual_steps = sim_params.get('actual_steps', 0)
        
        logger.info(f"Simulation parameters:")
        logger.info(f"  - Burn-in steps: {burn_in}")
        logger.info(f"  - Total steps: {total_steps}")
        logger.info(f"  - Analysis steps: {actual_steps}")
        
        if burn_in == 0:
            logger.warning("No burn-in period detected in simulation results!")
        else:
            logger.info(f"Using burn-in period of {burn_in} steps")
        
        # Load node values with burn-in handling
        if 'node_states' in results:
            node_values = np.array(results['node_states'])
        elif 'node_values' in results:
            node_values = np.array(results['node_values'])
        elif 'states' in results:
            node_values = np.array(results['states'])
        else:
            logger.error(f"Available keys in results: {list(results.keys())}")
            raise KeyError("Could not find node states in results under any expected key name")
        
        # Ensure node_values is properly shaped and burn-in removed
        if len(node_values.shape) == 1:
            node_values = node_values.reshape(-1, 1)
        elif len(node_values.shape) > 2:
            node_values = node_values.reshape(node_values.shape[0], -1)
            
        logger.debug(f"Node values shape before burn-in removal: {node_values.shape}")
        node_values = node_values[burn_in:]
        logger.debug(f"Node values shape after burn-in removal: {node_values.shape}")
        
        logger.info(f"Calculating mutual information scores for {file_path.name}")
        # Create dictionary of MI methods to use
        mi_methods = {
            'kraskov': kraskov_mi,
            'histogram': mutual_information_histogram,
            'correlation': correlation_based_mi
        }
        
        # Pass only node_values and mi_methods to calculate_mi_timeseries
        mi_scores = calculate_mi_timeseries(node_values, mi_methods)
        
        # Calculate free energy proxy for selectability analysis
        free_energy = np.sum(np.abs(np.diff(node_values, axis=0)), axis=1)
        
        # Add selectability visualization
        plot_selectability_information(
            mi_scores,
            node_values,
            free_energy,
            output_subdir / 'selectability_information.png'
        )
        
        # Add information selectability analysis
        info_sel_results = analyze_information_selectability(
            mi_scores,
            node_values,
            output_subdir
        )
        
        # Save results
        if info_sel_results:
            with open(output_subdir / 'information_selectability.json', 'w') as f:
                json.dump(info_sel_results, f, indent=2)
        
        return (mi_scores, p, n, node_values, results)
        
    except Exception as e:
        logger.error(f"Error analyzing simulation file {file_path.name}: {str(e)}")
        logger.error("Traceback: ", exc_info=True)
        raise

def analyze_simulation_wrapper(file_path):
    logger.info(f"Analyzing simulation file: {file_path.name}")
    try:
        mi_scores, p, n, node_values, results = analyze_simulation(file_path)
        
        # Check if the analysis was successful
        if mi_scores is None or p is None or n is None or node_values is None:
            logger.error(f"Skipping analysis for {file_path.name} due to missing data")
            return None
            
        # Validate the data
        if not isinstance(node_values, np.ndarray):
            logger.error(f"Invalid node values type: {type(node_values)}")
            return None
            
        if len(node_values.shape) != 2:
            logger.error(f"Invalid node values shape: {node_values.shape}")
            return None
            
        # Create parameter-specific output sub-folder
        output_subdir = OUTPUT_DIR / f"p{p:.2f}_n{n}"
        output_subdir.mkdir(parents=True, exist_ok=True)
        
        # Save MI scores to a file in the specific output sub-folder
        mi_scores_file = output_subdir / f'simulation_results_p{p:.2f}_n{n}.mi_scores.json'
        
        # Handle both dictionary and numpy array formats for mi_scores
        if isinstance(mi_scores, dict):
            mi_scores_json = {
                method: scores.tolist() if isinstance(scores, np.ndarray) else scores 
                for method, scores in mi_scores.items()
            }
        else:
            # If mi_scores is a numpy array, create a default method entry
            mi_scores_json = {'default': mi_scores.tolist() if isinstance(mi_scores, np.ndarray) else mi_scores}
                
        with open(mi_scores_file, 'w') as f:
            json.dump(mi_scores_json, f, indent=2)
        logger.info(f"Mutual information scores saved to {mi_scores_file}")
        
        # Generate visualizations only for valid scores
        if isinstance(mi_scores, dict):
            for method, scores in mi_scores.items():
                if isinstance(scores, np.ndarray) and scores.size > 0:
                    try:
                        plot_mi_timeseries({method: scores}, p, n, output_subdir / f'mi_timeseries_{method}.png')
                        plot_mi_heatmap(scores[-1], p, n, output_subdir / f'mi_heatmap_{method}.png')
                        plot_dyad_traces(scores, p, n, output_subdir / f'dyad_traces_{method}.png')
                    except Exception as viz_error:
                        logger.error(f"Error generating visualization for {method}: {str(viz_error)}")
                else:
                    logger.warning(f"Skipping visualization for {method} due to invalid data format")
        else:
            # Handle numpy array format
            try:
                plot_mi_timeseries({'default': mi_scores}, p, n, output_subdir / f'mi_timeseries.png')
                plot_mi_heatmap(mi_scores[-1], p, n, output_subdir / f'mi_heatmap.png')
                plot_dyad_traces(mi_scores, p, n, output_subdir / f'dyad_traces.png')
            except Exception as viz_error:
                logger.error(f"Error generating visualization: {str(viz_error)}")
        
        # Visualize network topology if available
        if 'graph_matrix' in results:
            try:
                G = nx.from_numpy_array(np.array(results['graph_matrix']))
                create_static_network_visualization(G, output_subdir / f'static_network.png')
                create_network_animation_gif(G, node_values, output_subdir / f'network_evolution.gif')
            except Exception as net_error:
                logger.error(f"Error generating network visualization: {str(net_error)}")
        else:
            logger.warning(f"'graph_matrix' not found in {file_path.name}. Skipping network visualization.")
        
        logger.info(f"Analysis completed for {file_path.name}")
        return p, n, mi_scores
        
    except Exception as e:
        logger.error(f"Error in analysis for {file_path.name}: {str(e)}")
        logger.error("Traceback: ", exc_info=True)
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

def plot_selectability_information(mi_scores: np.ndarray,
                                 node_values: np.ndarray,
                                 free_energy: np.ndarray,
                                 output_path: Path):
    """Plot relationship between mutual information and selectability."""
    try:
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Calculate selectability for each node pair
        n_nodes = node_values.shape[1]
        pair_selectabilities = []
        mi_pairs = []
        
        # Ensure mi_scores is a 2D array
        if mi_scores.ndim > 2:
            mi_scores = mi_scores.reshape(mi_scores.shape[0], -1)
        
        # Iterate through unique node pairs
        for i in range(n_nodes):
            for j in range(i+1, n_nodes):
                try:
                    # Get MI for this pair - handle different possible shapes
                    if mi_scores.ndim == 2:
                        mi_val = float(np.mean(mi_scores[i, j]))
                    else:
                        mi_val = float(np.mean(mi_scores))
                    
                    # Calculate joint selectability for node pair
                    pair_values = node_values[:, [i, j]]
                    sel = calculate_selectability_dynamics(
                        pair_values,
                        free_energy
                    )
                    pair_sel = float(np.mean(sel))
                    
                    # Store values if they are valid numbers
                    if (not np.isnan(mi_val) and not np.isnan(pair_sel) and 
                        not np.isinf(mi_val) and not np.isinf(pair_sel)):
                        mi_pairs.append(mi_val)
                        pair_selectabilities.append(pair_sel)
                        
                except Exception as e:
                    logger.warning(f"Error processing pair ({i},{j}): {str(e)}")
                    continue
        
        # Convert to arrays
        mi_pairs = np.array(mi_pairs)
        pair_selectabilities = np.array(pair_selectabilities)
        
        # Plot relationship if we have valid data
        if len(mi_pairs) > 0:
            ax.scatter(mi_pairs, pair_selectabilities, alpha=0.6)
            
            # Add trend line
            z = np.polyfit(mi_pairs, pair_selectabilities, 1)
            p = np.poly1d(z)
            x_range = np.linspace(min(mi_pairs), max(mi_pairs), 100)
            ax.plot(x_range, p(x_range), "r--", alpha=0.8)
            
            # Calculate correlation
            corr = pearsonr(mi_pairs, pair_selectabilities)[0]
            ax.set_title(f'Mutual Information vs Selectability (correlation: {corr:.3f})')
        else:
            ax.set_title('Mutual Information vs Selectability (insufficient data)')
        
        ax.set_xlabel('Mutual Information')
        ax.set_ylabel('Selectability')
        ax.grid(True, alpha=0.3)
        
        plt.savefig(output_path, bbox_inches='tight', dpi=300)
        plt.close()
        
    except Exception as e:
        logger.error(f"Error in plot_selectability_information: {str(e)}")
        logger.error("Traceback:", exc_info=True)

def analyze_information_selectability(mi_scores: np.ndarray,
                                    node_values: np.ndarray,
                                    output_dir: Path) -> Dict:
    """Analyze relationship between mutual information and selectability."""
    try:
        # Calculate free energy proxy
        free_energy = np.sum(np.abs(np.diff(node_values, axis=0)), axis=1)
        
        # Ensure mi_scores is 2D
        if mi_scores.ndim > 2:
            mi_scores = mi_scores.reshape(mi_scores.shape[0], -1)
        
        # Calculate selectability for each node pair
        n_nodes = node_values.shape[1]
        pair_selectabilities = np.zeros((n_nodes, n_nodes))
        valid_pairs = []
        
        for i in range(n_nodes):
            for j in range(i+1, n_nodes):
                try:
                    # Calculate joint selectability for node pair
                    pair_values = node_values[:, [i, j]]
                    sel = calculate_selectability_dynamics(
                        pair_values,
                        free_energy
                    )
                    sel_mean = float(np.mean(sel))
                    
                    if not np.isnan(sel_mean) and not np.isinf(sel_mean):
                        pair_selectabilities[i, j] = sel_mean
                        pair_selectabilities[j, i] = sel_mean
                        valid_pairs.append((i, j))
                except Exception as e:
                    logger.warning(f"Error processing pair ({i},{j}): {str(e)}")
                    continue
        
        # Calculate correlation only for valid pairs
        if valid_pairs:
            try:
                mi_vals = []
                sel_vals = []
                for i, j in valid_pairs:
                    if mi_scores.ndim == 2:
                        mi_val = float(np.mean(mi_scores[i, j]))
                    else:
                        mi_val = float(np.mean(mi_scores))
                    sel_val = float(pair_selectabilities[i, j])
                    
                    if not (np.isnan(mi_val) or np.isnan(sel_val) or 
                           np.isinf(mi_val) or np.isinf(sel_val)):
                        mi_vals.append(mi_val)
                        sel_vals.append(sel_val)
                
                if mi_vals and sel_vals:
                    mi_sel_corr = pearsonr(mi_vals, sel_vals)[0]
                else:
                    mi_sel_corr = 0.0
            except Exception as e:
                logger.warning(f"Error calculating correlation: {str(e)}")
                mi_sel_corr = 0.0
        else:
            mi_sel_corr = 0.0
        
        # Create visualization
        plt.figure(figsize=(15, 5))
        
        # Plot 1: MI vs Selectability Scatter
        plt.subplot(121)
        if len(mi_vals) > 0:
            plt.scatter(mi_vals, sel_vals, alpha=0.3)
            plt.title(f'MI vs Selectability\nCorrelation: {mi_sel_corr:.3f}')
        else:
            plt.title('MI vs Selectability\nNo valid data')
            
        plt.xlabel('Mutual Information')
        plt.ylabel('Pair Selectability')
        
        # Plot 2: Selectability Heatmap
        plt.subplot(122)
        sns.heatmap(pair_selectabilities, 
                   cmap='viridis',
                   xticklabels=range(n_nodes),
                   yticklabels=range(n_nodes))
        plt.title('Pairwise Selectability')
        
        plt.tight_layout()
        plt.savefig(output_dir / 'information_selectability.png', dpi=300)
        plt.close()
        
        return {
            'mi_selectability_correlation': float(mi_sel_corr),
            'mean_pair_selectability': float(np.nanmean(pair_selectabilities)),
            'max_pair_selectability': float(np.nanmax(pair_selectabilities)),
            'min_pair_selectability': float(np.nanmin(pair_selectabilities))
        }
        
    except Exception as e:
        logger.error(f"Error in information selectability analysis: {str(e)}")
        return {}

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
