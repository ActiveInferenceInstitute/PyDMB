import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.backends.backend_agg import FigureCanvasAgg
from pathlib import Path
from typing import Dict, List, Tuple
from Methods import apply_all_MI_measures, calculate_mi_matrix
import matplotlib.animation as animation

def sigmoid(x: float) -> float:
    return 1 / (1 + np.exp(-x))

def generate_and_analyze_graph(n: int, p: float, time_steps: int, seed: int) -> Tuple:
    """Generate and analyze a graph with given parameters."""
    G = nx.erdos_renyi_graph(n=n, p=p, seed=seed)
    
    # Initialize node values
    for node in G.nodes():
        G.nodes[node]['value'] = np.random.uniform(0, 1)
    
    # Store MI scores and node values over time
    mi_scores_over_time = {method: [] for method in ['kraskov', 'histogram', 'correlation']}
    node_values_over_time = []
    
    # Simulate network evolution
    for _ in range(time_steps):
        new_values = {}
        for node in G.nodes():
            neighbors = list(G.neighbors(node))
            if neighbors:
                neighbor_values = [G.nodes[neigh]['value'] for neigh in neighbors]
                mean_activity = np.mean(neighbor_values)
                std_activity = np.std(neighbor_values)
                new_value = sigmoid((G.nodes[node]['value'] - mean_activity) / (std_activity + 1e-6))
            else:
                new_value = G.nodes[node]['value']
            new_values[node] = new_value
        
        # Update node values
        for node, value in new_values.items():
            G.nodes[node]['value'] = value
        
        # Store node values for this time step
        node_values_over_time.append([G.nodes[node]['value'] for node in G.nodes()])
        
        # Calculate MI scores for this time step
        mi_matrices = calculate_mi_matrix(G)
        for method, matrix in mi_matrices.items():
            mi_scores_over_time[method].append(matrix)
    
    # Apply MI measures on the final state of the network
    results = apply_all_MI_measures(G)
    
    return results, nx.to_numpy_array(G), np.array(node_values_over_time), mi_scores_over_time

def process_p_value(p: float, node_counts: List[int], time_steps: int, seed: int):
    """Process a single p value."""
    results = {method: [] for method in apply_all_MI_measures(nx.Graph())}
    graphs = []
    node_values = []
    mi_scores_over_time = []
    
    for n in node_counts:
        graph_results, graph_matrix, node_values_over_time, mi_scores = generate_and_analyze_graph(n, p, time_steps, seed)
        graphs.append(graph_matrix)
        node_values.append(node_values_over_time)
        mi_scores_over_time.append(mi_scores)
        for method, value in graph_results.items():
            results[method].append(value)
    
    return p, results, graphs, node_values, mi_scores_over_time

def plot_results(all_results: Dict, node_counts: List[int], output_dir: Path):
    for p, results in all_results.items():
        plt.figure(figsize=(12, 8))
        for method, values in results.items():
            plt.plot(node_counts, values, label=method, marker='o')
        plt.title(f'MI Measures vs Graph Size (p={p:.2f})')
        plt.xlabel('Number of Nodes')
        plt.ylabel('MI Measure')
        plt.legend()
        plt.grid(True)
        plt.savefig(output_dir / f'mi_vs_size_p{p:.2f}.png')
        plt.close()

def plot_mi_timeseries(mi_scores_over_time: Dict, p: float, n: int, time_steps: int, output_dir: Path):
    """Plot MI scores over time for a specific p and n."""
    for method in mi_scores_over_time.keys():
        plt.figure(figsize=(12, 8))
        mi_data = np.array(mi_scores_over_time[method])
        for i in range(n):
            for j in range(i+1, n):
                plt.plot(range(time_steps), mi_data[:, i, j], alpha=0.5)
        plt.title(f'{method.capitalize()} MI Scores Over Time (p={p:.2f}, n={n})')
        plt.xlabel('Time Step')
        plt.ylabel('MI Score')
        plt.savefig(output_dir / f'mi_timeseries_{method}_p{p:.2f}_n{n}.png')
        plt.close()

def plot_mi_heatmap(mi_scores_over_time: Dict, p: float, n: int, output_dir: Path):
    """Plot heatmap of average MI scores for a specific p and n."""
    for method in mi_scores_over_time.keys():
        plt.figure(figsize=(10, 8))
        mi_data = np.array(mi_scores_over_time[method])
        avg_mi = np.mean(mi_data, axis=0)
        plt.imshow(avg_mi, cmap='viridis', aspect='auto')
        plt.colorbar(label='Average MI Score')
        plt.title(f'Average {method.capitalize()} MI Scores (p={p:.2f}, n={n})')
        plt.xlabel('Node')
        plt.ylabel('Node')
        plt.savefig(output_dir / f'mi_heatmap_{method}_p{p:.2f}_n{n}.png')
        plt.close()

def create_network_animation(G: nx.Graph, node_values_over_time: np.ndarray) -> List:
    """
    Create frames for network animation.
    
    Args:
    G (networkx.Graph): The network graph
    node_values_over_time (np.array): Array of node values over time
    
    Returns:
    list: List of matplotlib figures for each frame
    """
    frames = []
    pos = nx.spring_layout(G)
    vmin, vmax = np.min(node_values_over_time), np.max(node_values_over_time)
    
    for frame in range(len(node_values_over_time)):
        fig, ax = plt.subplots(figsize=(6, 5))
        
        nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.3)
        nodes = nx.draw_networkx_nodes(G, pos, node_color=node_values_over_time[frame], 
                                       cmap='viridis', vmin=vmin, vmax=vmax, ax=ax)
        
        plt.colorbar(nodes, ax=ax, label='Node Value', orientation='vertical', pad=0.1)
        
        ax.set_xlim(ax.get_xlim())
        ax.set_ylim(ax.get_ylim())
        ax.set_title(f'Time Step {frame}')
        ax.set_xticks([])
        ax.set_yticks([])
        
        frames.append(fig)
        plt.close(fig)
    
    return frames

def create_faceted_timeseries_plot(mi_scores_over_time, p_values, node_counts, output_path):
    """
    Create a faceted plot of MI timeseries for all methods, p values, and node counts.
    """
    methods = ['kraskov', 'histogram', 'correlation']
    n_rows = len(p_values)
    n_cols = len(node_counts)
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 6, n_rows * 5), sharex=True, sharey=True)
    
    for i, p in enumerate(p_values):
        for j, n in enumerate(node_counts):
            ax = axes[i, j] if n_rows > 1 else axes[j]
            
            for method in methods:
                mi_data = np.array(mi_scores_over_time[p][n][method])
                mean_mi = np.mean(mi_data, axis=(1, 2))  # Average over all node pairs
                ax.plot(range(len(mean_mi)), mean_mi, label=method)
            
            ax.set_title(f'p={p:.2f}, n={n}')
            ax.set_xlabel('Time Step')
            ax.set_ylabel('Average MI Score')
            ax.legend()
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

def create_network_animation_gif(G, node_values_over_time, output_path):
    """
    Create a GIF animation of the network dynamics.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    pos = nx.spring_layout(G)
    
    def update(frame):
        ax.clear()
        nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.3)
        nodes = nx.draw_networkx_nodes(G, pos, node_color=node_values_over_time[frame], 
                                       cmap='viridis', vmin=0, vmax=1, ax=ax)
        ax.set_title(f'Time Step {frame}')
        ax.set_xticks([])
        ax.set_yticks([])
        return nodes,
    
    anim = animation.FuncAnimation(fig, update, frames=len(node_values_over_time), interval=200, blit=True)
    anim.save(output_path, writer='pillow', fps=5)
    plt.close(fig)

def create_faceted_image(all_frames, p_values, node_counts, output_path):
    """
    Create a single faceted image from all network animation frames.
    
    Args:
    all_frames (dict): Dictionary of animation frames for each p and n combination
    p_values (list): List of p values
    node_counts (list): List of node counts
    output_path (str): Path to save the output image
    """
    n_rows = len(p_values)
    n_cols = len(node_counts)
    n_frames = len(all_frames[p_values[0]][node_counts[0]])
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 6, n_rows * 5))
    
    for i, p in enumerate(p_values):
        for j, n in enumerate(node_counts):
            frames = all_frames[p][n]
            last_frame = frames[-1]
            
            ax = axes[i, j] if n_rows > 1 else axes[j]
            canvas = FigureCanvasAgg(last_frame)
            canvas.draw()
            img = np.frombuffer(canvas.tostring_rgb(), dtype='uint8')
            img = img.reshape(canvas.get_width_height()[::-1] + (3,))
            
            ax.imshow(img)
            ax.axis('off')
            ax.set_title(f'p={p:.2f}, n={n}')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
