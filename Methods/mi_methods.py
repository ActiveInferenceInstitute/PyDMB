import numpy as np
from sklearn.metrics import mutual_info_score
from scipy.special import digamma
import networkx as nx
import logging
from scipy.stats import entropy
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List
from pathlib import Path
from matplotlib.animation import FuncAnimation
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.feature_selection import mutual_info_regression

logger = logging.getLogger(__name__)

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
    
    nx = np.array([len(tree_x.query_ball_point(point, r=dist, p=np.inf)) for point, dist in zip(x, epsilon)])
    ny = np.array([len(tree_y.query_ball_point(point, r=dist, p=np.inf)) for point, dist in zip(y, epsilon)])
    
    mi = digamma(k) + digamma(n) - np.mean(digamma(nx) + digamma(ny))
    return max(0, mi)  # MI should not be negative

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
    correlation = np.corrcoef(x.flatten(), y.flatten())[0, 1]
    mi = -0.5 * np.log(1 - correlation**2)
    return max(0, mi)  # MI should not be negative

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

def plot_mi_timeseries(mi_scores_over_time, p, n, output_path):
    """Plot mutual information timeseries for each method."""
    plt.figure(figsize=(12, 8))
    for method, scores in mi_scores_over_time.items():
        avg_scores = np.mean(scores, axis=(1, 2))  # Average over node pairs
        plt.plot(avg_scores, label=method, linewidth=2)
    plt.title(f"Mutual Information Timeseries (p={p:.2f}, n={n})", fontsize=16)
    plt.xlabel("Time Step", fontsize=14)
    plt.ylabel("Average Mutual Information", fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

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

def plot_faceted_mi_timeseries(all_mi_scores, output_path):
    """Plot faceted mutual information timeseries for all connectivity fractions and node counts."""
    num_methods = len(next(iter(all_mi_scores.values())).values())
    num_connect_fracs = len(all_mi_scores)
    
    fig, axes = plt.subplots(num_connect_fracs, num_methods, figsize=(15, 10), sharex=True, sharey=True)
    
    if num_connect_fracs == 1:
        axes = np.expand_dims(axes, axis=0)
    if num_methods == 1:
        axes = np.expand_dims(axes, axis=1)
    
    for i, (p, node_scores) in enumerate(all_mi_scores.items()):
        for j, (n, mi_scores) in enumerate(node_scores.items()):
            for method, scores in mi_scores.items():
                avg_scores = np.mean(scores, axis=(1, 2))
                axes[i, j].plot(avg_scores, label=method, linewidth=2)
            axes[i, j].set_title(f"p={p:.2f}, n={n}", fontsize=14)
            if i == num_connect_fracs - 1:
                axes[i, j].set_xlabel("Time Step", fontsize=12)
            if j == 0:
                axes[i, j].set_ylabel("Average MI", fontsize=12)
    
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper right', fontsize=10)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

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
    pos = nx.spring_layout(G)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    def update(frame):
        ax.clear()
        node_colors = node_values_over_time[frame]
        nx.draw(G, pos, with_labels=True, node_color=node_colors, cmap=plt.cm.viridis, edge_color='gray', node_size=500)
        ax.set_title(f"Network Evolution at Time Step {frame}")
    
    ani = FuncAnimation(fig, update, frames=len(node_values_over_time), repeat=False)
    ani.save(output_path, writer='imagemagick', fps=2)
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
            plot_mi_timeseries(mi_scores, connect_frac, n, graph_output_dir / f'mi_timeseries.png')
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
    Calculate MI and Correlation relationships between Internal-Blanket, Internal-External,
    and Blanket-External states for each node.

    Args:
        node_states (np.ndarray): Array of shape (n_time_steps, n_nodes) containing node values over time.
        blankets (Dict[int, List[int]]): Dictionary mapping each node to its Markov blanket nodes.

    Returns:
        Dict[int, Dict[str, float]]: MI and Correlation metrics for each node.
    """
    relationships = {}
    est = KBinsDiscretizer(n_bins=10, encode='ordinal', strategy='uniform')

    for node, blanket in blankets.items():
        internal_state = node_states[:, node]
        if blanket:
            blanket_state = node_states[:, blanket].mean(axis=1)
        else:
            blanket_state = np.zeros_like(internal_state)
        
        external = list(set(range(node_states.shape[1])) - set(blanket) - {node})
        if external:
            external_state = node_states[:, external].mean(axis=1)
        else:
            external_state = np.zeros_like(internal_state)
        
        # Reshape for sklearn functions
        internal_state_reshaped = internal_state.reshape(-1, 1)
        blanket_state_reshaped = blanket_state.reshape(-1, 1) if blanket else internal_state_reshaped
        external_state_reshaped = external_state.reshape(-1, 1) if external else internal_state_reshaped
        
        # Discretize states for MI calculation
        internal_binned = est.fit_transform(internal_state_reshaped).ravel()
        blanket_binned = est.transform(blanket_state_reshaped).ravel() if blanket else np.zeros_like(internal_binned)
        external_binned = est.transform(external_state_reshaped).ravel() if external else np.zeros_like(internal_binned)
        
        # Calculate Mutual Information
        internal_blanket_mi = mutual_info_regression(internal_state_reshaped, blanket_binned, discrete_features=True)[0] if blanket else 0
        internal_external_mi = mutual_info_regression(internal_state_reshaped, external_binned, discrete_features=True)[0] if external else 0
        blanket_external_mi = mutual_info_regression(blanket_state_reshaped, external_binned, discrete_features=True)[0] if blanket and external else 0
        
        # Calculate Correlation
        internal_blanket_corr = np.corrcoef(internal_state, blanket_state)[0, 1] if blanket else 0
        internal_external_corr = np.corrcoef(internal_state, external_state)[0, 1] if external else 0
        blanket_external_corr = np.corrcoef(blanket_state, external_state)[0, 1] if blanket and external else 0
        
        relationships[node] = {
            "internal_blanket_mi": internal_blanket_mi,
            "internal_blanket_correlation": internal_blanket_corr,
            "internal_external_mi": internal_external_mi,
            "internal_external_correlation": internal_external_corr,
            "blanket_external_mi": blanket_external_mi,
            "blanket_external_correlation": blanket_external_corr
        }
        
        logger.debug(f"Node {node}: MI and Correlation metrics calculated.")
    
    return relationships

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
    """Plot mutual information relationships."""
    plt.figure(figsize=(10, 6))
    internal_blanket_mi = [r['internal_blanket_mi'] for r in relationships.values()]
    internal_external_mi = [r['internal_external_mi'] for r in relationships.values()]
    blanket_external_mi = [r['blanket_external_mi'] for r in relationships.values()]

    plt.plot(internal_blanket_mi, label='Internal-Blanket MI', marker='o')
    plt.plot(internal_external_mi, label='Internal-External MI', marker='x')
    plt.plot(blanket_external_mi, label='Blanket-External MI', marker='s')

    plt.title('Mutual Information Relationships')
    plt.xlabel('Node Index')
    plt.ylabel('Mutual Information')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    logger.info(f"MI relationships plot saved to {output_path}")

def plot_mi_relationships_heatmap(relationships: Dict[int, Dict[str, float]], output_path: Path):
    """Plot heatmap of mutual information relationships."""
    plt.figure(figsize=(12, 10))
    data = np.array([
        [r['internal_blanket_mi'], r['internal_external_mi'], r['blanket_external_mi']]
        for r in relationships.values()
    ])
    sns.heatmap(data, annot=True, fmt=".2f", cmap='coolwarm', cbar_kws={'label': 'Mutual Information'})
    plt.title('MI Relationships Heatmap')
    plt.xlabel('Relationship Type')
    plt.ylabel('Node Index')
    plt.xticks(ticks=[0.5, 1.5, 2.5], labels=['Internal-Blanket', 'Internal-External', 'Blanket-External'])
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    logger.info(f"MI relationships heatmap saved to {output_path}")

def plot_markov_blanket_sizes(blankets: Dict[int, List[int]], output_path: Path):
    """Plot the sizes of Markov blankets."""
    sizes = [len(blanket) for blanket in blankets.values()]
    plt.figure(figsize=(10, 6))
    plt.hist(sizes, bins=range(1, max(sizes) + 2), color='skyblue', edgecolor='black')
    plt.title('Distribution of Markov Blanket Sizes')
    plt.xlabel('Size of Markov Blanket')
    plt.ylabel('Frequency')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    logger.info(f"Markov blanket sizes plot saved to {output_path}")

def plot_markov_blanket_network(G: nx.Graph, blankets: Dict[int, List[int]], output_path: Path):
    """Plot the network with Markov blankets highlighted."""
    plt.figure(figsize=(12, 10))
    pos = nx.spring_layout(G)
    
    # Draw the entire network
    nx.draw(G, pos, with_labels=True, node_color='lightgray', edge_color='gray', node_size=500)
    
    # Highlight Markov blankets
    for node, blanket in blankets.items():
        nx.draw_networkx_nodes(G, pos, nodelist=[node], node_color='red', node_size=600)
        nx.draw_networkx_nodes(G, pos, nodelist=blanket, node_color='blue', node_size=500)
        nx.draw_networkx_edges(G, pos, edgelist=[(node, b) for b in blanket], edge_color='blue', width=2)
    
    plt.title("Network with Markov Blankets Highlighted")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    logger.info(f"Markov blanket network plot saved to {output_path}")

def plot_mi_time_series(node_states: np.ndarray, blankets: Dict[int, List[int]], relationships: Dict[int, Dict[str, float]], output_path: Path):
    """Plot time series of mutual information for each node."""
    plt.figure(figsize=(12, 8))
    num_nodes = node_states.shape[1]
    time_steps = node_states.shape[0]
    
    for node in range(num_nodes):
        internal_blanket_mi = [relationships[t][node]['internal_blanket_mi'] for t in range(time_steps)]
        internal_external_mi = [relationships[t][node]['internal_external_mi'] for t in range(time_steps)]
        blanket_external_mi = [relationships[t][node]['blanket_external_mi'] for t in range(time_steps)]
        
        plt.plot(internal_blanket_mi, label=f'Node {node} Internal-Blanket MI', linestyle='-')
        plt.plot(internal_external_mi, label=f'Node {node} Internal-External MI', linestyle='--')
        plt.plot(blanket_external_mi, label=f'Node {node} Blanket-External MI', linestyle=':')
    
    plt.title('Mutual Information Time Series')
    plt.xlabel('Time Step')
    plt.ylabel('Mutual Information')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    logger.info(f"MI time series plot saved to {output_path}")

__all__ = [
    'apply_all_MI_measures', 'calculate_mi_matrix', 'kraskov_mi', 'correlation_based_mi',
    'calculate_mi_matrix_from_values', 'apply_all_MI_measures_from_values',
    'plot_mi_timeseries', 'plot_mi_heatmap', 'calculate_mi_timeseries',
    'plot_faceted_mi_timeseries', 'generate_faceted_mi_timeseries', 'calculate_mi_relationships'
]

