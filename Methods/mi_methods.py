# Set matplotlib backend before any other imports
import matplotlib
matplotlib.use('Agg')  # Force non-interactive backend

import numpy as np
import logging
from pathlib import Path
from typing import Dict, List
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from sklearn.feature_selection import mutual_info_regression
from scipy.stats import entropy
import pandas as pd
import math
from scipy.special import digamma
from matplotlib.animation import FuncAnimation
from sklearn.preprocessing import KBinsDiscretizer
import matplotlib.gridspec as gridspec
import traceback
from .config import PerturbationConfig
import json
import time

# Configure logging
logger = logging.getLogger(__name__)

import logging
logging.getLogger('matplotlib.font_manager').disabled = True

def safe_call(func):
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            logging.error(f"Error in {func.__name__}: {e}")
            return np.nan
    return wrapper

def safe_mi_calculation(func):
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            logger.warning(f"Error in {func.__name__}: {str(e)}")
            return 0.0
    return wrapper

@safe_mi_calculation
def kraskov_mi(x: np.ndarray, y: np.ndarray, k: int = 3) -> float:
    """
    Calculate mutual information using the Kraskov estimator.
    
    Args:
        x (np.ndarray): First variable array
        y (np.ndarray): Second variable array
        k (int): Number of nearest neighbors to use
        
    Returns:
        float: Estimated mutual information
    """
    try:
        from scipy.spatial import KDTree
        
        x = np.atleast_2d(x).T
        y = np.atleast_2d(y).T
        
        n = x.shape[0]
        data = np.hstack((x, y))
        tree = KDTree(data)
        tree_x = KDTree(x)
        tree_y = KDTree(y)
        
        nn_distances, _ = tree.query(data, k=k+1, p=np.inf)
        epsilon = nn_distances[:, -1]
        
        nx = np.array([len(tree_x.query_ball_point(point, r=dist, p=np.inf)) 
                      for point, dist in zip(x, epsilon)])
        ny = np.array([len(tree_y.query_ball_point(point, r=dist, p=np.inf)) 
                      for point, dist in zip(y, epsilon)])
        
        mi = digamma(k) + digamma(n) - np.mean(digamma(nx) + digamma(ny))
        return max(0, mi)  # MI should not be negative
        
    except Exception as e:
        logger.warning(f"Error in Kraskov MI calculation: {str(e)}")
        return 0.0

@safe_mi_calculation
def mutual_information_histogram(x: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    hist_xy, _, _ = np.histogram2d(x.flatten(), y.flatten(), bins=bins)
    hist_x, _ = np.histogram(x, bins=bins)
    hist_y, _ = np.histogram(y, bins=bins)
    
    # Normalize histograms to get probabilities
    pxy = hist_xy / np.sum(hist_xy)
    px = hist_x / np.sum(hist_x)
    py = hist_y / np.sum(hist_y)
    
    # Avoid division by zero and log of zero by using np.nan_to_num
    with np.errstate(divide='ignore', invalid='ignore'):
        mi_matrix = np.log2(pxy / (px[:, np.newaxis] * py[np.newaxis, :]))
        mi_matrix = np.nan_to_num(mi_matrix, nan=0.0, posinf=0.0, neginf=0.0)
    
    mi = np.sum(pxy * mi_matrix)
    return max(0, mi)  # MI should not be negative

@safe_mi_calculation
def correlation_based_mi(x: np.ndarray, y: np.ndarray) -> float:
    """
    Calculate mutual information based on correlation coefficient.
    Handles edge cases and invalid values.
    
    Args:
        x (np.ndarray): First variable array
        y (np.ndarray): Second variable array
        
    Returns:
        float: MI value
    """
    try:
        # Handle edge cases
        if np.all(x == x[0]) or np.all(y == y[0]):  # Constant signals
            return 0.0
            
        # Calculate correlation coefficient
        correlation = np.corrcoef(x.flatten(), y.flatten())[0, 1]
        
        # Handle invalid correlation values
        if np.isnan(correlation) or np.isinf(correlation):
            return 0.0
            
        # Handle perfect correlation edge case
        if abs(correlation) >= 1.0:
            return 15.0  # Use a high but finite value
            
        # Calculate MI with bounds checking
        mi = -0.5 * np.log(max(1e-10, 1 - correlation**2))  # Avoid log(0)
        
        return max(0.0, min(mi, 15.0))  # Bound the output
        
    except Exception as e:
        logger.warning(f"Error in correlation_based_mi: {str(e)}")
        return 0.0

@safe_call
def calculate_mi_matrix(G: nx.Graph) -> dict:
    if not isinstance(G, nx.Graph):
        logger.error("Input is not a NetworkX Graph")
        return {}
    nodes = list(G.nodes())
    n = len(nodes)
    mi_matrices = {
        'kraskov': np.zeros((n, n)),
        'histogram': np.zeros((n, n)),
        'correlation': np.zeros((n, n))
    }

    for i in range(n):
        for j in range(i + 1, n):
            x = np.array([G.nodes[nodes[i]]['value']])
            y = np.array([G.nodes[nodes[j]]['value']])
            
            mi_matrices['kraskov'][i, j] = mi_matrices['kraskov'][j, i] = kraskov_mi(x, y)
            mi_matrices['histogram'][i, j] = mi_matrices['histogram'][j, i] = mutual_information_histogram(x, y)
            mi_matrices['correlation'][i, j] = mi_matrices['correlation'][j, i] = correlation_based_mi(x, y)

    return mi_matrices

@safe_call
def apply_all_MI_measures(G: nx.Graph) -> dict:
    mi_matrices = calculate_mi_matrix(G)
    results = {}
    for method, matrix in mi_matrices.items():
        mean_mi = np.mean(matrix[np.triu_indices_from(matrix, k=1)])
        results[f"{method}_mi"] = float(mean_mi)
    return results

def calculate_mi_matrix_from_values(node_values: np.ndarray, mi_func: callable) -> np.ndarray:
    """
    Calculate the mutual information matrix for all pairs of nodes using the specified MI function.
    
    Args:
    node_values (np.ndarray): Array of shape (n_timesteps, n_nodes) containing node values over time.
    mi_func (callable): Function to calculate mutual information between two arrays.
    
    Returns:
    np.ndarray: Mutual information matrix of shape (n_nodes, n_nodes).
    """
    n_nodes = node_values.shape[1]
    mi_matrix = np.zeros((n_nodes, n_nodes))
    
    for i in range(n_nodes):
        for j in range(i+1, n_nodes):
            mi = mi_func(node_values[:, i], node_values[:, j])
            mi_matrix[i, j] = mi
            mi_matrix[j, i] = mi
    
    return mi_matrix

def apply_all_MI_measures_from_values(node_values: np.ndarray) -> dict:
    """
    Apply all mutual information measures to the node values.
    
    Args:
    node_values (np.array): Array of shape (n_timesteps, n_nodes) containing node values over time.
    
    Returns:
    dict: Dictionary containing various MI-based measures.
    """
    mi_matrix = calculate_mi_matrix_from_values(node_values)
    
    measures = {
        'average_mi': np.mean(mi_matrix),
        'max_mi': np.max(mi_matrix),
        'min_mi': np.min(mi_matrix[mi_matrix > 0]),  # Exclude zero values
        'mi_matrix': mi_matrix
    }
    
    return measures

def plot_mi_timeseries(mi_scores: np.ndarray, output_path: Path, title: str = None) -> None:
    """Plot MI timeseries with proper error handling."""
    try:
        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Create new figure
        plt.figure(figsize=(12, 6))
        
        # Plot each pair's MI over time
        for i in range(mi_scores.shape[1]):
            plt.plot(mi_scores[:, i], alpha=0.5, label=f'Pair {i}')
            
        plt.title(title or 'Mutual Information Time Series')
        plt.xlabel('Time Step')
        plt.ylabel('Mutual Information')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        
        # Save with explicit draw
        plt.draw()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"MI time series plot saved to {output_path}")
        
    except Exception as e:
        logger.error(f"Error generating visualization: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

def plot_mi_heatmap(mi_matrix: np.ndarray, connect_frac: float, n: int, output_path: Path):
    """Plot heatmap of MI scores for a specific connectivity fraction and n."""
    if mi_matrix.size == 0:
        logger.warning(f"No MI data to plot for connect_frac={connect_frac:.2f}, n={n}")
        return

    plt.figure(figsize=(12, 10))
    sns.heatmap(mi_matrix, cmap='viridis', annot=False, cbar_kws={'label': 'Mutual Information'})
    plt.title(f'MI Heatmap (connect_frac={connect_frac:.2f}, n={n})', fontsize=16)
    plt.xlabel('Node', fontsize=14)
    plt.ylabel('Node', fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    logger.info(f"MI heatmap plot saved to {output_path}")

def calculate_mi_timeseries(node_states, mi_methods, connect_frac, n):
    logger.info(f"Starting calculation of mutual information timeseries for connect_frac={connect_frac:.2f}, n={n}")
    num_nodes = len(node_states[0])
    num_timesteps = len(node_states)
    mi_timeseries = {method: np.zeros((num_timesteps, num_nodes, num_nodes)) for method in mi_methods}
    
    for t in range(num_timesteps):
        if t % 10 == 0:
            logger.info(f"Calculating MI for time step {t}/{num_timesteps} (connect_frac={connect_frac:.2f}, n={n})")
        for i in range(num_nodes):
            for j in range(i+1, num_nodes):
                x = np.array([step[i] for step in node_states[:t+1]])
                y = np.array([step[j] for step in node_states[:t+1]])
                for method, func in mi_methods.items():
                    try:
                        mi = func(x, y)
                        mi_timeseries[method][t, i, j] = mi
                        mi_timeseries[method][t, j, i] = mi
                    except Exception as e:
                        logger.error(f"Error calculating MI for nodes {i}-{j} at time {t}: {str(e)}")
    
    logger.info(f"Completed calculation of mutual information timeseries for connect_frac={connect_frac:.2f}, n={n}")
    return mi_timeseries

def plot_faceted_mi_timeseries(all_mi_scores: Dict, output_path: Path) -> None:
    """Create faceted plot of MI time series."""
    try:
        n_plots = len(all_mi_scores)
        if n_plots == 0:
            logger.warning("No MI scores to plot")
            return
            
        fig, axes = plt.subplots(n_plots, 1, figsize=(12, 6*n_plots))
        if n_plots == 1:
            axes = [axes]
            
        for (p, n_dict), ax in zip(all_mi_scores.items(), axes):
            for n, mi_scores in n_dict.items():
                if isinstance(mi_scores, np.ndarray):
                    for i in range(mi_scores.shape[1]):
                        ax.plot(mi_scores[:, i], alpha=0.5, label=f'Pair {i}')
                        
                ax.set_title(f'MI Time Series (p={p}, n={n})')
                ax.set_xlabel('Time Step')
                ax.set_ylabel('Mutual Information')
                ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
                ax.grid(True, alpha=0.3)
                
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Faceted MI timeseries plot saved to {output_path}")
        
    except Exception as e:
        logger.error(f"Error generating faceted MI plot: {str(e)}")

def plot_dyad_traces(scores_array: np.ndarray, p: float, n: int, output_path: Path):
    """
    Plot traces of each dyad through time for a single MI method.
    
    Args:
        scores_array (np.ndarray): 2D array of MI scores with shape (time_steps, node_pairs).
        p (float): Connectivity fraction.
        n (int): Number of nodes.
        output_path (Path): Path to save the plot.
    """
    plt.figure(figsize=(15, 10))
    num_nodes = scores_array.shape[1]
    time_steps = scores_array.shape[0]
    
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            plt.plot(range(time_steps), scores_array[:, i, j], label=f'Node {i}-{j}')
    
    plt.title(f"MI Dyad Traces (p={p:.2f}, n={n})")
    plt.xlabel("Time Step")
    plt.ylabel("Mutual Information")
    
    # To prevent overcrowding the legend, limit the number of labels
    if num_nodes > 10:
        plt.legend(loc='upper right', fontsize='small', ncol=2)
    else:
        plt.legend(loc='upper right', fontsize='small', ncol=2)
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    logger.info(f"Dyad traces plot saved to {output_path}")

def create_static_network_visualization(G: nx.Graph, output_path: Path):
    """Create a static visualization of the network."""
    plt.figure(figsize=(10, 8))
    pos = nx.spring_layout(G)
    nx.draw(G, pos, with_labels=True, node_color='lightblue', edge_color='gray', node_size=500)
    plt.title("Static Network Visualization")
    plt.savefig(output_path)
    plt.close()
    logger.info(f"Static network visualization saved to {output_path}")

def create_network_animation_gif(G: nx.Graph, node_values_over_time: np.ndarray, output_path: Path):
    """Create an animated GIF of the network evolution."""
    fig, ax = plt.subplots(figsize=(10, 10))
    pos = nx.spring_layout(G)  # Calculate layout once
    
    def update(frame):
        ax.clear()
        node_colors = [node_values_over_time[frame][node] for node in G.nodes()]
        nx.draw(G, pos=pos, node_color=node_colors, 
                with_labels=True, node_size=500, 
                cmap=plt.cm.viridis, ax=ax)
        ax.set_title(f'Time Step: {frame}')
    
    ani = FuncAnimation(fig, update, frames=len(node_values_over_time), repeat=False)
    ani.save(str(output_path), writer='pillow')
    plt.close()
    logger.info(f"Network animation GIF saved to {output_path}")

def generate_faceted_mi_timeseries(simulation_results: Dict, output_dir: Path):
    """Generate faceted MI timeseries plots and other MI-related outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    all_mi_scores = {}
    for connect_frac, n_results in simulation_results.items():
        all_mi_scores[connect_frac] = {}
        for n, result in n_results.items():
            node_states = np.array(result['node_states'])
            mi_scores = calculate_mi_timeseries(node_states, {
                'kraskov': kraskov_mi,
                'histogram': mutual_information_histogram,
                'correlation': correlation_based_mi
            }, connect_frac, n)
            all_mi_scores[connect_frac][n] = mi_scores
            
            # Create graph-specific output directory
            graph_output_dir = output_dir / f"p{connect_frac:.2f}_n{n}"
            graph_output_dir.mkdir(parents=True, exist_ok=True)
            
            # Generate individual plots
            plot_mi_timeseries(mi_scores, graph_output_dir / f'mi_timeseries.png')
            plot_mi_heatmap(mi_scores[-1]['mi_matrix'], connect_frac, n, graph_output_dir / f'mi_heatmap.png')
            plot_dyad_traces(mi_scores, connect_frac, n, graph_output_dir / f'dyad_traces.png')
            
            # Generate static and dynamic network visualizations
            G = nx.from_numpy_array(result['graph_matrix'])
            create_static_network_visualization(G, graph_output_dir / f'static_network.png')
            create_network_animation_gif(G, result['node_values'], graph_output_dir / f'network_evolution.gif')
    
    # Generate faceted plot in the main output directory
    plot_faceted_mi_timeseries(all_mi_scores, output_dir / 'faceted_mi_timeseries.png')

def calculate_mi_relationships(node_states: np.ndarray, blankets: Dict[int, List[int]]) -> Dict[int, Dict[str, float]]:
    """
    Calculate MI relationships between Internal-Blanket, Internal-External,
    and Blanket-External states for each node with exact blanket definitions.
    
    A node's Markov blanket consists of:
    - Parents (nodes that directly influence it)
    - Children (nodes it directly influences)
    - Co-parents (other nodes that influence its children)
    
    No additional nodes should be added to compensate for empty blankets.
    """
    relationships = {}
    n_nodes = node_states.shape[1]

    for node in range(n_nodes):
        try:
            # Get node's own state (internal state)
            internal_state = node_states[:, node]
            
            # Get exact blanket nodes - no substitutions if empty
            blanket_nodes = blankets.get(node, [])
            
            # Calculate blanket state if blanket nodes exist
            if blanket_nodes:
                blanket_state = node_states[:, blanket_nodes].mean(axis=1)
                logger.debug(f"Node {node} has {len(blanket_nodes)} blanket nodes")
            else:
                blanket_state = np.zeros_like(internal_state)
                logger.debug(f"Node {node} has no blanket nodes")
            
            # Get exact external nodes - no substitutions if empty
            external_nodes = list(set(range(n_nodes)) - set(blanket_nodes) - {node})
            
            # Calculate external state if external nodes exist
            if external_nodes:
                external_state = node_states[:, external_nodes].mean(axis=1)
                logger.debug(f"Node {node} has {len(external_nodes)} external nodes")
            else:
                external_state = np.zeros_like(internal_state)
                logger.debug(f"Node {node} has no external nodes (fully connected)")
            
            # Ensure states are properly shaped
            internal_state = internal_state.reshape(-1, 1)
            blanket_state = blanket_state.reshape(-1, 1)
            external_state = external_state.reshape(-1, 1)
            
            # Calculate MI relationships - always calculate even if no nodes
            # This ensures we track the absence of relationships explicitly
            internal_blanket_mi = calculate_mutual_information(internal_state, blanket_state) if blanket_nodes else 0.0
            internal_external_mi = calculate_mutual_information(internal_state, external_state) if external_nodes else 0.0
            blanket_external_mi = calculate_mutual_information(blanket_state, external_state) if blanket_nodes and external_nodes else 0.0
            
            relationships[node] = {
                "internal_blanket_mi": float(internal_blanket_mi),
                "internal_external_mi": float(internal_external_mi),
                "blanket_external_mi": float(blanket_external_mi),
                "blanket_nodes": blanket_nodes,
                "external_nodes": external_nodes,
                "has_blanket": bool(blanket_nodes),
                "has_external": bool(external_nodes),
                "is_valid": True  # Mark all relationships as valid, even if zero
            }
            
            logger.debug(f"Node {node} MI relationships calculated:"
                        f"\n  Blanket nodes ({len(blanket_nodes)}): {blanket_nodes}"
                        f"\n  External nodes ({len(external_nodes)}): {external_nodes}"
                        f"\n  Internal-Blanket MI: {internal_blanket_mi:.4f}"
                        f"\n  Internal-External MI: {internal_external_mi:.4f}"
                        f"\n  Blanket-External MI: {blanket_external_mi:.4f}")
            
        except Exception as e:
            logger.error(f"Error calculating MI relationships for node {node}: {str(e)}")
            relationships[node] = {
                "internal_blanket_mi": 0.0,
                "internal_external_mi": 0.0,
                "blanket_external_mi": 0.0,
                "blanket_nodes": [],
                "external_nodes": [],
                "has_blanket": False,
                "has_external": False,
                "is_valid": False,
                "error": str(e)
            }
    
    return relationships

def calculate_mutual_information(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Calculate mutual information between two variables.
    
    Args:
        X (np.ndarray): First variable array
        Y (np.ndarray): Second variable array
        
    Returns:
        float: Mutual information value
    """
    try:
        # Handle zero arrays explicitly
        if np.all(X == 0) or np.all(Y == 0):
            return 0.0
            
        # Ensure proper shapes and handle NaN values
        X = np.nan_to_num(X.reshape(-1, 1))
        Y = np.nan_to_num(Y.reshape(-1))
        
        # Add small random noise to prevent identical values
        X = X + np.random.normal(0, 1e-10, X.shape)
        Y = Y + np.random.normal(0, 1e-10, Y.shape)
        
        # Use KBinsDiscretizer for more robust MI calculation
        n_bins = min(10, len(X) // 10)  # Adaptive bin size
        n_bins = max(2, n_bins)  # Ensure at least 2 bins
        
        discretizer = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='uniform')
        X_disc = discretizer.fit_transform(X)
        
        # Calculate MI using mutual_info_regression
        mi = mutual_info_regression(X_disc, Y, discrete_features=True)[0]
        
        # Ensure valid output
        if np.isnan(mi) or np.isinf(mi):
            logger.warning("Invalid MI value computed, using zero")
            return 0.0
            
        return float(max(mi, 0.0))  # Ensure non-negative
        
    except Exception as e:
        logger.error(f"Error calculating mutual information: {str(e)}")
        return 0.0

def plot_mi_histogram(mi_matrix: np.ndarray, connect_frac: float, n: int, output_path: Path):
    """Plot histogram of MI scores for a specific connectivity fraction and n."""
    if mi_matrix.size == 0:
        logger.warning(f"No MI data to plot for connect_frac={connect_frac:.2f}, n={n}")
        return

    # Flatten the matrix and filter out zero values
    mi_values = mi_matrix[np.triu_indices_from(mi_matrix, k=1)]
    mi_values = mi_values[mi_values > 0]

    plt.figure(figsize=(10, 6))
    plt.hist(mi_values, bins=20, color='blue', alpha=0.7)
    plt.title(f'MI Histogram (connect_frac={connect_frac:.2f}, n={n})')
    plt.xlabel('Mutual Information')
    plt.ylabel('Frequency')
    plt.grid(True)
    plt.savefig(output_path)
    plt.close()
    logger.info(f"MI histogram plot saved to {output_path}")

def estimate_mutual_information(X: np.ndarray, Y: np.ndarray, method: str = 'ksg') -> float:
    """
    Estimate mutual information between X and Y using the specified method.

    Args:
        X (np.ndarray): First variable array.
        Y (np.ndarray): Second variable array.
        method (str): The mutual information estimation method to use.

    Returns:
        float: The estimated mutual information.
    """
    # Placeholder implementation
    # Replace with actual implementation or import from the correct module
    return mutual_info_score(X, Y)

def compute_entropy(X: np.ndarray) -> float:
    """
    Compute the entropy of a given array X.

    Args:
        X (np.ndarray): Input array.

    Returns:
        float: The entropy of the array.
    """
    # Placeholder implementation using scipy.stats.entropy
    # Replace with actual implementation if needed
    value, counts = np.unique(X, return_counts=True)
    return entropy(counts, base=2)

def plot_mi_relationships(relationships: Dict[int, Dict[str, float]], output_path: Path):
    """Create a grouped histogram of mutual information relationships per node."""
    try:
        plt.switch_backend('Agg')
        
        # Ensure we have valid data
        if not relationships:
            logger.error("No relationships data provided for plotting")
            return
            
        # Convert relationships to DataFrame format
        data = []
        for node, values in relationships.items():
            for rel_type in ['internal_blanket_mi', 'internal_external_mi', 'blanket_external_mi']:
                mi_value = values.get(rel_type, 0.0)
                if mi_value is None or np.isnan(mi_value):
                    mi_value = 0.0
                    
                # Clean up relationship type names for display
                rel_type_display = rel_type.replace('_mi', '').replace('_', '-').title()
                data.append({
                    'Node': int(node),
                    'Relationship': rel_type_display,
                    'MI Value': float(mi_value)
                })
        
        if not data:
            logger.error("No valid MI relationships to plot")
            return
            
        df = pd.DataFrame(data)
        
        # Create figure
        plt.figure(figsize=(15, 8))
        
        # Create grouped bars
        sns.barplot(data=df, x='Node', y='MI Value', hue='Relationship', 
                   palette=['#FF0000', '#00FF00', '#0000FF'])
        
        plt.title('Mutual Information Relationships by Node', fontsize=14, pad=20)
        plt.xlabel('Node', fontsize=12, labelpad=10)
        plt.ylabel('Mutual Information', fontsize=12, labelpad=10)
        
        # Add legend
        plt.legend(title='Relationship Type', bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # Add grid for better readability
        plt.grid(True, axis='y', linestyle='--', alpha=0.7)
        
        # Adjust layout and save
        plt.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved MI relationships plot to {output_path}")
        
    except Exception as e:
        logger.error(f"Error creating MI relationships plot: {str(e)}")
    finally:
        plt.close('all')

def plot_mi_relationships_heatmap(relationships: Dict[str, Dict[str, float]], output_path: Path):
    """Plot heatmap of mutual information relationships."""
    try:
        plt.switch_backend('Agg')
        fig = plt.figure(figsize=(12, 10))
        
        # Convert relationships to matrix form
        sorted_nodes = sorted([int(k) for k in relationships.keys()])
        data = np.array([
            [relationships[str(n)]['internal_blanket_mi'],
             relationships[str(n)]['internal_external_mi'],
             relationships[str(n)]['blanket_external_mi']]
            for n in sorted_nodes
        ])
        
        sns.heatmap(data, annot=True, fmt=".2f", cmap='coolwarm',
                    xticklabels=['Internal-Blanket', 'Internal-External', 'Blanket-External'],
                    yticklabels=sorted_nodes,
                    cbar_kws={'label': 'Mutual Information'})
        plt.title('MI Relationships Heatmap')
        plt.xlabel('Relationship Type')
        plt.ylabel('Node Index')
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()
        logger.info(f"MI relationships heatmap saved to {output_path}")
    except Exception as e:
        logger.error(f"Error plotting MI heatmap: {str(e)}")
        plt.close('all')

def plot_markov_blanket_sizes(blankets: Dict[int, List[int]], output_path: Path):
    """Plot the sizes of Markov blankets."""
    try:
        plt.switch_backend('Agg')
        fig = plt.figure(figsize=(10, 6))
        sizes = [len(blanket) for blanket in blankets.values()]
        plt.hist(sizes, bins=range(min(sizes), max(sizes) + 2), 
                 color='skyblue', edgecolor='black', align='left')
        plt.title('Distribution of Markov Blanket Sizes')
        plt.xlabel('Size of Markov Blanket')
        plt.ylabel('Frequency')
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()
        logger.info(f"Markov blanket sizes plot saved to {output_path}")
    except Exception as e:
        logger.error(f"Error plotting Markov blanket sizes: {str(e)}")
        plt.close('all')

def plot_markov_blanket_network(G, blankets, output_path):
    """
    Create a multi-faceted plot showing Internal/Blanket/External states for each node.
    
    Args:
        G (nx.Graph): NetworkX graph of the system
        blankets (Dict[int, List[int]]): Dictionary mapping nodes to their Markov blankets
        output_path (Path): Path to save the visualization
    """
    try:
        plt.switch_backend('Agg')
        
        n_nodes = len(G.nodes())
        n_cols = min(3, n_nodes)  # Maximum 3 columns
        n_rows = math.ceil(n_nodes / n_cols)
        
        # Create figure with subplots
        fig = plt.figure(figsize=(5*n_cols, 4*n_rows))
        
        # Create a single layout for consistency across subplots
        pos = nx.spring_layout(G, k=1.5, iterations=50)
        
        # Define colors using Red/Blue/Green scheme
        colors = {
            'internal': '#FF0000',  # Red
            'blanket': '#0000FF',   # Blue
            'external': '#00FF00'   # Green
        }
        
        for node_idx, node in enumerate(G.nodes()):
            # Create subplot
            ax = plt.subplot(n_rows, n_cols, node_idx + 1)
            
            # Determine node colors based on their role
            node_colors = []
            for n in G.nodes():
                if n == node:
                    node_colors.append(colors['internal'])  # Internal node
                elif n in blankets.get(node, []):
                    node_colors.append(colors['blanket'])   # Blanket node
                else:
                    node_colors.append(colors['external'])  # External node
            
            # Draw the network
            nx.draw_networkx_nodes(G, pos, 
                                 node_color=node_colors,
                                 node_size=500,
                                 alpha=0.7,
                                 ax=ax)
            
            # Draw edges with reduced alpha for better visibility
            nx.draw_networkx_edges(G, pos,
                                 alpha=0.2,
                                 ax=ax)
            
            # Add node labels
            nx.draw_networkx_labels(G, pos,
                                  font_size=8,
                                  font_weight='bold',
                                  ax=ax)
            
            # Set title and remove axes
            ax.set_title(f'Node {node} Partition', fontsize=10, pad=10)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_frame_on(False)
        
        # Add legend to the figure
        legend_elements = [
            plt.Line2D([0], [0], marker='o', color='w',
                      markerfacecolor=colors['internal'],
                      label='Internal',
                      markersize=10),
            plt.Line2D([0], [0], marker='o', color='w',
                      markerfacecolor=colors['blanket'],
                      label='Blanket',
                      markersize=10),
            plt.Line2D([0], [0], marker='o', color='w',
                      markerfacecolor=colors['external'],
                      label='External',
                      markersize=10)
        ]
        
        # Place legend outside the subplots
        fig.legend(handles=legend_elements,
                  loc='center right',
                  bbox_to_anchor=(0.98, 0.5),
                  title='Node Types')
        
        # Adjust layout to prevent overlap
        plt.tight_layout(rect=[0, 0, 0.95, 1])
        
        # Save the figure
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved Markov blanket network plot to {output_path}")
        
    except Exception as e:
        logger.error(f"Error creating Markov blanket network plot: {str(e)}")
    finally:
        plt.close('all')

def plot_mi_time_series(node_states: np.ndarray, blankets: Dict[int, List[int]], 
                       relationships: Dict[str, Dict[str, float]], output_path: Path):
    """Plot time series of mutual information for each node."""
    try:
        plt.switch_backend('Agg')
        fig = plt.figure(figsize=(15, 10))
        
        # Get top 5 nodes by total MI
        total_mi = {int(node): sum(vals.values()) 
                    for node, vals in relationships.items()}
        top_nodes = sorted(total_mi.items(), key=lambda x: x[1], reverse=True)[:5]
        
        logger.info(f"Analyzing top 5 nodes by total mutual information:")
        for node, mi_sum in top_nodes:
            logger.info(f"Node {node}: total MI = {mi_sum:.4f}")
        
        # Calculate MI over time windows
        window_size = 20
        time_steps = node_states.shape[0]
        time_points = range(window_size, time_steps)
        
        for node, mi_sum in top_nodes:
            states = get_node_states(node_states, node, blankets.get(node, []))
            mi_series = {
                'internal_blanket': [],
                'internal_external': [],
                'blanket_external': []
            }
            
            for t in time_points:
                window_data = {
                    'internal': states['internal_state'][t-window_size:t],
                    'blanket': states['blanket_state'][t-window_size:t],
                    'external': states['external_state'][t-window_size:t]
                }
                
                # Calculate MI for each relationship type
                for rel_type, (state1, state2) in [
                    ('internal_blanket', ('internal', 'blanket')),
                    ('internal_external', ('internal', 'external')),
                    ('blanket_external', ('blanket', 'external'))
                ]:
                    if (rel_type == 'internal_blanket' and not states['blanket_nodes']) or \
                       (rel_type in ['internal_external', 'blanket_external'] and not states['external_nodes']):
                        mi_series[rel_type].append(0.0)
                        continue
                        
                    mi = calculate_mutual_information(
                        window_data[state1],
                        window_data[state2]
                    )
                    mi_series[rel_type].append(mi)
            
            # Plot with distinct colors and styles
            plt.plot(time_points, mi_series['internal_blanket'],
                    label=f'Node {node} Internal-Blanket', linestyle='-')
            plt.plot(time_points, mi_series['internal_external'],
                    label=f'Node {node} Internal-External', linestyle='--')
            plt.plot(time_points, mi_series['blanket_external'],
                    label=f'Node {node} Blanket-External', linestyle=':')
            
            logger.debug(f"Node {node} time series: "
                        f"avg internal-blanket MI = {np.mean(mi_series['internal_blanket']):.4f}, "
                        f"avg internal-external MI = {np.mean(mi_series['internal_external']):.4f}, "
                        f"avg blanket-external MI = {np.mean(mi_series['blanket_external']):.4f}")
        
        plt.title('Mutual Information Time Series (Top 5 Nodes)')
        plt.xlabel('Time Step')
        plt.ylabel('Mutual Information')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True)
        plt.savefig(output_path, bbox_inches='tight', dpi=300)
        plt.close()
        logger.info(f"MI time series plot saved to {output_path}")
    except Exception as e:
        logger.error(f"Error plotting MI time series: {str(e)}")
        plt.close('all')

def get_node_states(node_states: np.ndarray, node: int, blanket: List[int]) -> Dict[str, np.ndarray]:
    """
    Extract internal, blanket, and external states for a given node.
    
    Args:
        node_states (np.ndarray): Full state data array (time_steps, n_nodes)
        node (int): Target node index
        blanket (List[int]): List of indices for the node's Markov blanket
        
    Returns:
        Dict[str, np.ndarray]: Dictionary containing internal, blanket, and external states
    """
    n_nodes = node_states.shape[1]
    
    # Get internal state
    internal_state = node_states[:, node]
    
    # Get blanket state (average if multiple nodes)
    blanket_state = node_states[:, blanket].mean(axis=1) if blanket else np.zeros_like(internal_state)
    
    # Get external nodes and state
    external_nodes = list(set(range(n_nodes)) - set(blanket) - {node})
    external_state = node_states[:, external_nodes].mean(axis=1) if external_nodes else np.zeros_like(internal_state)
    
    return {
        "internal_state": internal_state,
        "blanket_state": blanket_state,
        "external_state": external_state,
        "blanket_nodes": blanket,
        "external_nodes": external_nodes
    }

def calculate_conditional_mutual_information(X: np.ndarray, 
                                          Y: np.ndarray, 
                                          Z: np.ndarray,
                                          force_valid: bool = True) -> float:
    """
    Calculate conditional mutual information I(X;Y|Z).
    
    Args:
        X: First variable array
        Y: Second variable array
        Z: Conditioning variable array
        force_valid: If True, ensure a valid MI value is returned
        
    Returns:
        float: Conditional mutual information value
    """
    try:
        # Calculate I(X;Y|Z) = I(X;Y,Z) - I(X;Z)
        joint_yz = np.column_stack([Y, Z])
        
        mi_xyz = calculate_mutual_information(X, joint_yz, force_valid=force_valid)
        mi_xz = calculate_mutual_information(X, Z, force_valid=force_valid)
        
        cmi = max(0.0, mi_xyz - mi_xz)  # Ensure non-negative
        
        return float(cmi)
        
    except Exception as e:
        logger.error(f"Error calculating conditional mutual information: {str(e)}")
        return 0.0 if force_valid else np.nan

def save_analysis_results(results: Dict, output_dir: Path, prefix: str = "") -> None:
    """Save analysis results in JSON format with consistent structure."""
    try:
        # Create output directory if it doesn't exist
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save main results
        results_file = output_dir / f"{prefix}analysis_results.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        logger.info(f"Saved analysis results to {results_file}")
        
        # Save MI matrices in JSON format (instead of .txt)
        if 'mi_matrices' in results:
            mi_file = output_dir / f"{prefix}mi_matrices.json"
            mi_data = {
                'original': results['mi_matrices'].get('original', []).tolist(),
                'perturbed': results['mi_matrices'].get('perturbed', []).tolist()
            }
            with open(mi_file, 'w') as f:
                json.dump(mi_data, f, indent=2)
            logger.info(f"Saved MI matrices to {mi_file}")
        
        # Save correlation matrices in JSON format
        if 'correlation_matrices' in results:
            corr_file = output_dir / f"{prefix}correlation_matrices.json"
            corr_data = {
                'original': results['correlation_matrices'].get('original', []).tolist(),
                'perturbed': results['correlation_matrices'].get('perturbed', []).tolist()
            }
            with open(corr_file, 'w') as f:
                json.dump(corr_data, f, indent=2)
            logger.info(f"Saved correlation matrices to {corr_file}")
            
        # Save detailed statistics
        if 'statistics' in results:
            stats_file = output_dir / f"{prefix}detailed_statistics.json"
            with open(stats_file, 'w') as f:
                json.dump(results['statistics'], f, indent=2)
            logger.info(f"Saved detailed statistics to {stats_file}")
            
    except Exception as e:
        logger.error(f"Error saving analysis results: {str(e)}")
        logger.error(traceback.format_exc())

def analyze_perturbation_effects(original_values: np.ndarray,
                               perturbed_values: np.ndarray,
                               target_nodes: List[int],
                               output_dir: Path) -> Dict:
    """Analyze perturbation effects with consistent output structure."""
    try:
        # Define MI methods to use
        mi_methods = {
            'kraskov': kraskov_mi,
            'histogram': mutual_information_histogram,
            'correlation': correlation_based_mi
        }
        
        results = {
            'metadata': {
                'n_nodes': len(original_values[0]),
                'n_timesteps': len(original_values),
                'target_nodes': target_nodes,
                'analysis_timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
            },
            'mi_matrices': {
                'original': calculate_mi_timeseries(original_values, mi_methods),
                'perturbed': calculate_mi_timeseries(perturbed_values, mi_methods)
            },
            'correlation_matrices': {
                'original': np.corrcoef(original_values.T),
                'perturbed': np.corrcoef(perturbed_values.T)
            },
            'topology_changes': calculate_topology_changes(original_values, perturbed_values, target_nodes),
            'information_flow': calculate_information_flow_changes(original_values, perturbed_values, target_nodes),
            'markov_blankets': calculate_markov_blanket_changes(original_values, perturbed_values, target_nodes),
            'statistics': calculate_summary_statistics(original_values, perturbed_values, target_nodes)
        }
        
        # Save all results in JSON format
        save_analysis_results(results, output_dir)
        
        # Generate visualizations
        plot_perturbation_analysis(
            results=results,
            config=PerturbationConfig(
                p=0.1,  # Default value
                n=len(original_values[0]),
                target_nodes=target_nodes,
                type='analysis',
                magnitude=1.0
            ),
            original_values=original_values,
            perturbed_values=perturbed_values,
            output_dir=output_dir
        )
        
        return results
        
    except Exception as e:
        logger.error(f"Error in perturbation analysis: {str(e)}")
        logger.error(traceback.format_exc())
        return {
            'error': str(e),
            'metadata': {
                'analysis_timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                'error_occurred': True
            }
        }

def calculate_mi_timeseries(node_values: np.ndarray, window_size: int = 20) -> Dict[str, np.ndarray]:
    """Calculate MI time series using multiple estimators with sliding window."""
    try:
        if not isinstance(node_values, np.ndarray):
            raise ValueError("Input must be numpy array")
            
        n_timesteps, n_nodes = node_values.shape
        if n_timesteps < window_size:
            raise ValueError(f"Not enough timesteps ({n_timesteps}) for window size {window_size}")
            
        n_pairs = (n_nodes * (n_nodes - 1)) // 2
        if n_pairs == 0:
            raise ValueError("No node pairs available for MI calculation")
            
        # Initialize results with proper size
        mi_scores = {
            'kraskov': np.zeros((n_timesteps, n_pairs)),
            'binned': np.zeros((n_timesteps, n_pairs)),
            'gaussian': np.zeros((n_timesteps, n_pairs))
        }
        
        # Calculate MI for each time window
        for t in range(window_size, n_timesteps):
            window = node_values[t-window_size:t]
            pair_idx = 0
            
            for i in range(n_nodes):
                for j in range(i+1, n_nodes):
                    try:
                        # Get window data for pair
                        x = window[:, i].reshape(-1, 1)
                        y = window[:, j]
                        
                        if len(x) == 0 or len(y) == 0:
                            logger.warning(f"Empty data for pair ({i},{j}) at time {t}")
                            continue
                            
                        # 1. Kraskov estimator
                        mi_scores['kraskov'][t, pair_idx] = mutual_info_regression(
                            x, y, random_state=42, n_neighbors=3
                        )[0]
                        
                        # 2. Binned estimator
                        hist_2d = np.histogram2d(
                            x.ravel(), y, 
                            bins=min(20, len(x)//5),
                            density=True
                        )[0]
                        mi_scores['binned'][t, pair_idx] = calculate_binned_mi(hist_2d)
                        
                        # 3. Gaussian estimator
                        mi_scores['gaussian'][t, pair_idx] = calculate_gaussian_mi(
                            x.ravel(), y
                        )
                        
                        pair_idx += 1
                        
                    except Exception as e:
                        logger.error(f"Error calculating MI for pair ({i},{j}) at time {t}: {str(e)}")
                        # Use previous value or zero
                        for method in mi_scores:
                            mi_scores[method][t, pair_idx] = (
                                mi_scores[method][t-1, pair_idx] if t > 0 else 0.0
                            )
                        pair_idx += 1
                        
        # Validate results
        for method, scores in mi_scores.items():
            if np.any(np.isnan(scores)):
                logger.warning(f"NaN values found in {method} MI scores")
                scores[np.isnan(scores)] = 0.0
            if np.any(np.isinf(scores)):
                logger.warning(f"Inf values found in {method} MI scores")
                scores[np.isinf(scores)] = 0.0
                
        return mi_scores
        
    except Exception as e:
        logger.error(f"Error calculating MI time series: {str(e)}")
        return {
            'kraskov': np.zeros((n_timesteps, 1)),
            'binned': np.zeros((n_timesteps, 1)),
            'gaussian': np.zeros((n_timesteps, 1))
        }

def calculate_binned_mi(hist_2d: np.ndarray) -> float:
    """Calculate MI using binned histogram approach with improved handling."""
    try:
        if hist_2d.size == 0:
            return 0.0
            
        # Add small constant to avoid log(0)
        hist_2d = hist_2d + 1e-10
        
        # Calculate marginal probabilities
        px = np.sum(hist_2d, axis=1)
        py = np.sum(hist_2d, axis=0)
        
        # Ensure proper normalization
        pxy = hist_2d / np.sum(hist_2d)
        px = px / np.sum(px)
        py = py / np.sum(py)
        
        # Calculate MI with bounds checking
        mi = 0.0
        for i in range(hist_2d.shape[0]):
            for j in range(hist_2d.shape[1]):
                if pxy[i,j] > 0 and px[i] > 0 and py[j] > 0:
                    mi += pxy[i,j] * np.log2(pxy[i,j] / (px[i] * py[j]))
                    
        return float(np.clip(mi, 0.0, None))
        
    except Exception as e:
        logger.error(f"Error in binned MI calculation: {str(e)}")
        return 0.0

def calculate_gaussian_mi(x: np.ndarray, y: np.ndarray) -> float:
    """Calculate MI assuming Gaussian distributions with robust handling."""
    try:
        if len(x) == 0 or len(y) == 0:
            return 0.0
            
        # Add small noise to prevent constant values
        x = x + np.random.normal(0, 1e-10, x.shape)
        y = y + np.random.normal(0, 1e-10, y.shape)
        
        # Calculate correlation coefficient with bounds checking
        if np.std(x) == 0 or np.std(y) == 0:
            return 0.0
            
        corr = np.corrcoef(x, y)[0,1]
        
        # Handle invalid correlation
        if np.isnan(corr) or np.isinf(corr):
            return 0.0
            
        # MI for Gaussian variables
        if abs(corr) >= 1:
            return 0.0
            
        mi = -0.5 * np.log(1 - corr**2)
        return float(np.clip(mi, 0.0, None))
        
    except Exception as e:
        logger.error(f"Error in Gaussian MI calculation: {str(e)}")
        return 0.0

def analyze_mi_dynamics(mi_scores: Dict[str, np.ndarray]) -> Dict:
    """
    Analyze temporal dynamics of MI scores.
    
    Args:
        mi_scores: Dictionary mapping estimator names to MI score arrays
        
    Returns:
        Dict containing temporal analysis metrics
    """
    results = {}
    
    for estimator, scores in mi_scores.items():
        # Calculate temporal statistics
        results[estimator] = {
            'mean_mi': float(np.mean(scores)),
            'std_mi': float(np.std(scores)),
            'temporal_variance': float(np.var(np.diff(scores, axis=0))),
            'temporal_correlation': float(np.corrcoef(scores[:-1].ravel(), 
                                                    scores[1:].ravel())[0,1]),
            'stationarity': float(np.mean(np.abs(np.diff(np.mean(scores, axis=1)))))
        }
        
    return results

def generate_mi_visualizations(mi_scores: Dict[str, np.ndarray], 
                             output_dir: Path,
                             title_prefix: str = "") -> None:
    """Generate comprehensive MI visualizations with temporal analysis."""
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        
        for estimator, scores in mi_scores.items():
            # 1. Time Series Plot
            plt.figure(figsize=(12, 6))
            for i in range(scores.shape[1]):
                plt.plot(scores[:, i], alpha=0.5, label=f'Pair {i}')
            plt.title(f'{title_prefix}MI Time Series ({estimator})')
            plt.xlabel('Time Step')
            plt.ylabel('Mutual Information')
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.grid(True, alpha=0.3)
            plt.savefig(output_dir / f"mi_timeseries_{estimator}.png", 
                       dpi=300, bbox_inches='tight')
            plt.close()
            
            # 2. MI Heatmap
            plt.figure(figsize=(10, 8))
            sns.heatmap(scores.T, cmap='viridis', 
                       xticklabels=50, yticklabels=True,
                       cbar_kws={'label': 'Mutual Information'})
            plt.title(f'{title_prefix}MI Heatmap ({estimator})')
            plt.xlabel('Time Step')
            plt.ylabel('Node Pair')
            plt.savefig(output_dir / f"mi_heatmap_{estimator}.png",
                       dpi=300, bbox_inches='tight')
            plt.close()
            
            # 3. Temporal Evolution
            plt.figure(figsize=(10, 6))
            plt.plot(np.mean(scores, axis=1), label='Mean MI')
            plt.fill_between(range(len(scores)), 
                           np.mean(scores, axis=1) - np.std(scores, axis=1),
                           np.mean(scores, axis=1) + np.std(scores, axis=1),
                           alpha=0.3)
            plt.title(f'{title_prefix}MI Temporal Evolution ({estimator})')
            plt.xlabel('Time Step')
            plt.ylabel('Mean MI')
            plt.grid(True, alpha=0.3)
            plt.savefig(output_dir / f"mi_evolution_{estimator}.png",
                       dpi=300, bbox_inches='tight')
            plt.close()
            
        logger.info(f"Generated MI visualizations in {output_dir}")
        
    except Exception as e:
        logger.error(f"Error generating MI visualizations: {str(e)}")

def calculate_mi_relationships(node_values: np.ndarray, 
                             window_size: int = 20) -> Dict[str, np.ndarray]:
    """Calculate MI relationships between nodes over time."""
    try:
        if not isinstance(node_values, np.ndarray):
            raise ValueError("Input must be numpy array")
            
        n_nodes = node_values.shape[1]
        n_timesteps = len(node_values)
        relationships = {}
        
        for i in range(n_nodes):
            for j in range(i+1, n_nodes):
                key = f"{i}-{j}"
                mi_scores = np.zeros(n_timesteps)
                
                for t in range(window_size, n_timesteps):
                    window_i = node_values[t-window_size:t, i]
                    window_j = node_values[t-window_size:t, j]
                    
                    try:
                        mi = mutual_info_regression(
                            window_i.reshape(-1, 1),
                            window_j,
                            random_state=42
                        )[0]
                        mi_scores[t] = mi
                    except Exception as e:
                        logger.error(f"Error calculating MI for pair {key} at time {t}: {str(e)}")
                        mi_scores[t] = mi_scores[t-1] if t > 0 else 0
                        
                relationships[key] = mi_scores
                
        return relationships
        
    except Exception as e:
        logger.error(f"Error calculating MI relationships: {str(e)}")
        return {}

def plot_faceted_mi_timeseries(all_mi_scores: Dict, output_path: Path) -> None:
    """Create faceted plot of MI time series."""
    try:
        n_plots = len(all_mi_scores)
        if n_plots == 0:
            logger.warning("No MI scores to plot")
            return
            
        fig, axes = plt.subplots(n_plots, 1, figsize=(12, 6*n_plots))
        if n_plots == 1:
            axes = [axes]
            
        for (p, n_dict), ax in zip(all_mi_scores.items(), axes):
            for n, mi_scores in n_dict.items():
                if isinstance(mi_scores, np.ndarray):
                    for i in range(mi_scores.shape[1]):
                        ax.plot(mi_scores[:, i], alpha=0.5, label=f'Pair {i}')
                        
                ax.set_title(f'MI Time Series (p={p}, n={n})')
                ax.set_xlabel('Time Step')
                ax.set_ylabel('Mutual Information')
                ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
                ax.grid(True, alpha=0.3)
                
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Faceted MI timeseries plot saved to {output_path}")
        
    except Exception as e:
        logger.error(f"Error generating faceted MI plot: {str(e)}")

def plot_mi_network(mi_scores: np.ndarray,
                   graph_matrix: np.ndarray,
                   output_path: Path) -> None:
    """Create network visualization with MI-weighted edges."""
    try:
        G = nx.from_numpy_array(graph_matrix)
        pos = nx.spring_layout(G)
        
        # Calculate edge weights from MI
        edge_weights = []
        for (i, j) in G.edges():
            pair_idx = get_pair_index(i, j, graph_matrix.shape[0])
            if pair_idx < mi_scores.shape[1]:
                weight = np.mean(mi_scores[:, pair_idx])
            else:
                weight = 0
            edge_weights.append(weight)
            
        # Normalize weights for visualization
        if edge_weights:
            max_weight = max(edge_weights)
            edge_weights = [w/max_weight for w in edge_weights]
            
        plt.figure(figsize=(12, 12))
        nx.draw(G, pos,
               node_color='lightblue',
               node_size=1000,
               width=edge_weights,
               edge_color=edge_weights,
               edge_cmap=plt.cm.viridis,
               with_labels=True,
               font_size=12)
               
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"MI network visualization saved to {output_path}")
        
    except Exception as e:
        logger.error(f"Error plotting MI network: {str(e)}")

def get_pair_index(i: int, j: int, n_nodes: int) -> int:
    """Get the index for a node pair in the MI scores array."""
    if i > j:
        i, j = j, i
    return i * (n_nodes - 1) + j - (i + 1)

def calculate_node_mi_stats(mi_scores: np.ndarray, 
                          graph_matrix: np.ndarray) -> Dict:
    """
    Calculate node-wise MI statistics.
    
    Args:
        mi_scores (np.ndarray): Array of MI scores over time for each node pair
        graph_matrix (np.ndarray): Adjacency matrix of the network
        
    Returns:
        Dict: Node-wise MI statistics including mean, max, temporal variance, and degree
    """
    try:
        n_nodes = graph_matrix.shape[0]
        node_stats = {}
        
        for i in range(n_nodes):
            # Get MI scores for all pairs involving this node
            node_pairs = []
            for j in range(n_nodes):
                if i != j:
                    pair_idx = get_pair_index(i, j, n_nodes)
                    if pair_idx < mi_scores.shape[1]:
                        node_pairs.append(mi_scores[:, pair_idx])
                        
            if node_pairs:
                node_pairs = np.array(node_pairs)
                node_stats[str(i)] = {
                    'mean_mi': float(np.mean(node_pairs)),
                    'max_mi': float(np.max(node_pairs)),
                    'temporal_variance': float(np.var(node_pairs, axis=1).mean()),
                    'degree': int(np.sum(graph_matrix[i])),
                    'weighted_mi': float(np.mean(node_pairs * np.sum(graph_matrix[i]))),
                    'mi_stability': float(1.0 - np.std(node_pairs) / (np.mean(node_pairs) + 1e-10))
                }
                
        return node_stats
        
    except Exception as e:
        logger.error(f"Error calculating node MI stats: {str(e)}")
        return {}

__all__ = [
    'apply_all_MI_measures', 'calculate_mi_matrix', 'kraskov_mi', 'correlation_based_mi',
    'calculate_mi_matrix_from_values', 'apply_all_MI_measures_from_values',
    'plot_mi_timeseries', 'plot_mi_heatmap', 'calculate_mi_timeseries',
    'plot_faceted_mi_timeseries', 'generate_faceted_mi_timeseries', 'calculate_mi_relationships',
    'calculate_node_mi_stats', 'plot_mi_network', 'get_pair_index'
]

