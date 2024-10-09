import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from pathlib import Path
from typing import Dict, List, Tuple
from Methods import apply_all_MI_measures, calculate_mi_matrix
import matplotlib.animation as animation
import logging
import json
import seaborn as sns
from Methods.PyDMB_information_methods import kraskov_mi, correlation_based_mi

logger = logging.getLogger(__name__)

def sigmoid(x: float) -> float:
    return 1 / (1 + np.exp(-x))

def generate_and_analyze_graph(n: int, p: float, time_steps: int, seed: int) -> Tuple:
    """Generate and analyze a graph with given parameters."""
    logger.info(f"Generating graph with n={n}, p={p}")
    np.random.seed(seed)
    G = nx.erdos_renyi_graph(n=n, p=p, seed=seed)
    
    # Initialize node values
    for node in G.nodes():
        G.nodes[node]['value'] = np.random.uniform(0, 1)
    
    # Store MI scores and node values over time
    mi_scores_over_time = {method: [] for method in ['kraskov', 'histogram', 'correlation']}
    node_values_over_time = []
    
    # Simulate network evolution
    for step in range(time_steps):
        if step % 10 == 0:
            logger.info(f"Processing time step {step}/{time_steps}")
        new_values = {}
        for node in G.nodes():
            neighbors = list(G.neighbors(node))
            if neighbors:
                # Take the average of neighbors' values
                neighbor_values = [G.nodes[neigh]['value'] for neigh in neighbors]
                new_value = np.mean(neighbor_values)
                
                # Add random noise
                noise = np.random.normal(0, 0.1)  # Adjust the standard deviation (0.1) as needed
                new_value += noise
            else:
                # Isolated nodes have a tendency to return to 0.5
                current_value = G.nodes[node]['value']
                new_value = current_value + 0.1 * (0.5 - current_value) + np.random.normal(0, 0.1)
            
            new_values[node] = np.clip(new_value, 0, 1)  # Ensure value stays in [0, 1]
        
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
    logger.info("Applying MI measures on the final state of the network")
    results = apply_all_MI_measures(G)
    
    return results, nx.to_numpy_array(G), np.array(node_values_over_time), mi_scores_over_time

def process_p_value(connect_frac: float, node_counts: List[int], time_steps: int, seed: int):
    """Process a single connectivity fraction."""
    logger.info(f"Starting process_p_value for connect_frac={connect_frac}")
    results = {method: [] for method in apply_all_MI_measures(nx.Graph())}
    graphs = []
    node_values = []
    mi_scores_over_time = []
    
    for n in node_counts:
        logger.info(f"Generating and analyzing graph with n={n}, connect_frac={connect_frac}")
        graph_results, graph_matrix, node_values_over_time, mi_scores = generate_and_analyze_graph(n, connect_frac, time_steps, seed)
        graphs.append(graph_matrix)
        node_values.append(node_values_over_time)
        mi_scores_over_time.append(mi_scores)
        for method, value in graph_results.items():
            results[method].append(value)
        logger.info(f"Completed analysis for n={n}, connect_frac={connect_frac}")
    
    logger.info(f"Completed process_p_value for connect_frac={connect_frac}")
    return connect_frac, results, graphs, node_values, mi_scores_over_time

def plot_results(all_results: Dict, node_counts: List[int], output_dir: Path):
    for connect_frac, results in all_results.items():
        plt.figure(figsize=(12, 8))
        for method, values in results.items():
            plt.plot(node_counts, values, label=method, marker='o')
        plt.title(f'MI Measures vs Graph Size (connect_frac={connect_frac:.2f})')
        plt.xlabel('Number of Nodes')
        plt.ylabel('MI Measure')
        plt.legend()
        plt.grid(True)
        plt.savefig(output_dir / f'mi_vs_size_connect_frac{connect_frac:.2f}.png')
        plt.close()

def plot_mi_timeseries(mi_scores_over_time: Dict, connect_frac: float, n: int, time_steps: int, output_dir: Path):
    """Plot MI scores over time for a specific connectivity fraction and n."""
    for method in mi_scores_over_time.keys():
        plt.figure(figsize=(12, 8))
        mi_data = np.array(mi_scores_over_time[method])
        for i in range(n):
            for j in range(i+1, n):
                plt.plot(range(time_steps), mi_data[:, i, j], alpha=0.5)
        plt.title(f'{method.capitalize()} MI Scores Over Time (connect_frac={connect_frac:.2f}, n={n})')
        plt.xlabel('Time Step')
        plt.ylabel('MI Score')
        plt.savefig(output_dir / f'mi_timeseries_{method}_connect_frac{connect_frac:.2f}_n{n}.png')
        plt.close()

def plot_mi_heatmap(mi_scores_over_time: Dict, connect_frac: float, n: int, output_dir: Path):
    """Plot heatmap of average MI scores for a specific connectivity fraction and n."""
    for method in mi_scores_over_time.keys():
        plt.figure(figsize=(10, 8))
        mi_data = np.array(mi_scores_over_time[method])
        avg_mi = np.mean(mi_data, axis=0)
        plt.imshow(avg_mi, cmap='viridis', aspect='auto')
        plt.colorbar(label='Average MI Score')
        plt.title(f'Average {method.capitalize()} MI Scores (connect_frac={connect_frac:.2f}, n={n})')
        plt.xlabel('Node')
        plt.ylabel('Node')
        plt.savefig(output_dir / f'mi_heatmap_{method}_connect_frac{connect_frac:.2f}_n{n}.png')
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

def create_faceted_timeseries_plot(mi_scores_over_time, connect_fracs, node_counts, output_path):
    """
    Create a faceted plot of MI timeseries for all methods, connectivity fractions, and node counts.
    """
    methods = ['kraskov', 'histogram', 'correlation']
    n_rows = len(connect_fracs)
    n_cols = len(node_counts)
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 6, n_rows * 5), squeeze=False)
    
    for i, connect_frac in enumerate(connect_fracs):
        for j, n in enumerate(node_counts):
            ax = axes[i, j]
            
            for method in methods:
                mi_data = np.array(mi_scores_over_time[connect_frac][j][method])
                mean_mi = np.mean(mi_data, axis=(1, 2))  # Average over all node pairs
                ax.plot(range(len(mean_mi)), mean_mi, label=method)
            
            ax.set_title(f'connect_frac={connect_frac:.2f}, n={n}')
            ax.set_xlabel('Time Step')
            ax.set_ylabel('Average MI Score')
            ax.legend()
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

def create_network_animation_gif(G, node_values_over_time, output_path):
    """
    Create a GIF animation of the network dynamics with node value labels.
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    pos = nx.spring_layout(G)
    
    def update(frame):
        ax.clear()
        nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.3, edge_color='gray')
        nodes = nx.draw_networkx_nodes(G, pos, node_color=node_values_over_time[frame], 
                                       cmap='viridis', vmin=0, vmax=1, ax=ax)
        
        # Add node labels with their current values
        labels = {node: f'{value:.2f}' for node, value in enumerate(node_values_over_time[frame])}
        nx.draw_networkx_labels(G, pos, labels, font_size=8, font_color='black', font_weight='bold')
        
        ax.set_title(f'Time Step {frame}')
        ax.set_xticks([])
        ax.set_yticks([])
        return nodes,
    
    anim = animation.FuncAnimation(fig, update, frames=len(node_values_over_time), interval=200, blit=False)
    anim.save(output_path, writer='pillow', fps=5, dpi=100)
    plt.close(fig)

def create_faceted_image(all_frames, connect_fracs, node_counts, output_path):
    """
    Create a single faceted image from all network animation frames.
    
    Args:
    all_frames (dict): Dictionary of animation frames for each connect_frac and n combination
    connect_fracs (list): List of connectivity fractions
    node_counts (list): List of node counts
    output_path (str): Path to save the output image
    """
    n_rows = len(connect_fracs)
    n_cols = len(node_counts)
    n_frames = len(all_frames[connect_fracs[0]][node_counts[0]])
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 6, n_rows * 5))
    
    for i, connect_frac in enumerate(connect_fracs):
        for j, n in enumerate(node_counts):
            frames = all_frames[connect_frac][n]
            last_frame = frames[-1]
            
            ax = axes[i, j] if n_rows > 1 else axes[j]
            canvas = FigureCanvasAgg(last_frame)
            canvas.draw()
            img = np.frombuffer(canvas.tostring_rgb(), dtype='uint8')
            img = img.reshape(canvas.get_width_height()[::-1] + (3,))
            
            ax.imshow(img)
            ax.axis('off')
            ax.set_title(f'connect_frac={connect_frac:.2f}, n={n}')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

def create_node_values_timeseries_plot(node_values, connect_frac, n, output_path):
    """
    Create a timeseries plot of node values.

    Args:
    node_values (np.array): Array of node values over time
    connect_frac (float): Connectivity fraction
    n (int): Number of nodes
    output_path (str): Path to save the output image
    """
    plt.figure(figsize=(12, 8))
    for i in range(n):
        plt.plot(node_values[:, i], alpha=0.5, label=f'Node {i}' if i < 10 else '')
    
    plt.title(f'Node Values Over Time (connect_frac={connect_frac:.2f}, n={n})')
    plt.xlabel('Time Step')
    plt.ylabel('Node Value')
    plt.ylim(0, 1)
    if n <= 10:
        plt.legend()
    else:
        plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

def load_simulation_results(file_path):
    with open(file_path, 'r') as f:
        return json.load(f)

def calculate_mi_timeseries(data, mi_methods):
    num_nodes = len(data[0])
    num_timesteps = len(data)
    mi_timeseries = {method: np.zeros((num_timesteps, num_nodes, num_nodes)) for method in mi_methods}
    
    for t in range(num_timesteps):
        for i in range(num_nodes):
            for j in range(i+1, num_nodes):
                x = np.array([step[i] for step in data[:t+1]])
                y = np.array([step[j] for step in data[:t+1]])
                for method, func in mi_methods.items():
                    try:
                        mi = func(x, y)
                        mi_timeseries[method][t, i, j] = mi
                        mi_timeseries[method][t, j, i] = mi
                    except Exception as e:
                        logger.error(f"Error in {method}: {str(e)}")
                        mi_timeseries[method][t, i, j] = np.nan
                        mi_timeseries[method][t, j, i] = np.nan
    
    return mi_timeseries

def plot_faceted_mi_timeseries(mi_timeseries, connect_frac, n, output_dir):
    num_methods = len(mi_timeseries)
    num_nodes = mi_timeseries[list(mi_timeseries.keys())[0]].shape[1]
    num_timesteps = mi_timeseries[list(mi_timeseries.keys())[0]].shape[0]
    
    fig, axes = plt.subplots(num_methods, 1, figsize=(12, 6*num_methods), sharex=True)
    fig.suptitle(f"Faceted MI Timeseries\nConnect Fraction: {connect_frac:.2f}, Nodes: {n}")
    
    for idx, (method, data) in enumerate(mi_timeseries.items()):
        ax = axes[idx] if num_methods > 1 else axes
        
        # Reshape the data to create a 2D array where each column represents a dyad
        reshaped_data = data.reshape(num_timesteps, -1)
        
        # Create a heatmap
        sns.heatmap(reshaped_data.T, ax=ax, cmap='viridis', cbar_kws={'label': f'{method} MI'})
        
        ax.set_title(f"{method} MI")
        ax.set_ylabel("Node Pairs")
    
    axes[-1].set_xlabel("Time Steps") if num_methods > 1 else axes.set_xlabel("Time Steps")
    plt.tight_layout()
    output_file = output_dir / f"faceted_mi_timeseries_connect{connect_frac:.2f}_n{n}.png"
    plt.savefig(output_file)
    plt.close()
    print(f"Generated {output_file}")

def generate_faceted_mi_timeseries(simulation_results, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    mi_methods = {
        "Kraskov": kraskov_mi,
        "Correlation": correlation_based_mi
    }
    
    for connect_frac, n_results in simulation_results.items():
        for n, result in n_results.items():
            node_states = np.array(result['node_states'])
            graph_structure = result['graph_structure']
            
            mi_timeseries = calculate_mi_timeseries(node_states, mi_methods)
            
            # Create a separate output directory for each scenario
            scenario_dir = output_dir / f"connect{connect_frac:.2f}_n{n}"
            scenario_dir.mkdir(parents=True, exist_ok=True)
            
            # Plot faceted MI timeseries
            plot_faceted_mi_timeseries(mi_timeseries, float(connect_frac), int(n), scenario_dir)
            
            # Create node values timeseries plot
            timeseries_path = scenario_dir / f'node_values_timeseries.png'
            create_node_values_timeseries_plot(node_states, float(connect_frac), int(n), timeseries_path)
            
            # Create network animation GIF
            G = nx.from_numpy_array(graph_structure)
            gif_path = scenario_dir / f'network_animation.gif'
            create_network_animation_gif(G, node_states, gif_path)
            
            # Generate plaintext files for full simulation trace and calculations
            generate_plaintext_outputs(node_states, mi_timeseries, float(connect_frac), int(n), scenario_dir)
            
            # Create and save network representation
            network_path = scenario_dir / f'network_representation.png'
            create_network_representation(G, float(connect_frac), int(n), network_path)
            
            # Generate network topology description
            topology_path = scenario_dir / f'network_topology.txt'
            connections_path = scenario_dir / f'node_connections.json'
            generate_network_topology_description(G, float(connect_frac), int(n), topology_path, connections_path)
            
            logger.info(f"Generated outputs for connect_frac={connect_frac:.2f}, n={n} in {scenario_dir}")

def create_network_representation(G, connect_frac, n, output_path):
    """
    Create and save a static representation of the network structure.
    
    Args:
    G (networkx.Graph): The network graph
    connect_frac (float): Connectivity fraction
    n (int): Number of nodes
    output_path (str): Path to save the output image
    """
    plt.figure(figsize=(10, 8))
    pos = nx.spring_layout(G)
    nx.draw(G, pos, with_labels=True, node_color='lightblue', 
            node_size=500, font_size=10, font_weight='bold')
    
    plt.title(f'Network Structure (connect_frac={connect_frac:.2f}, n={n})')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

def generate_plaintext_outputs(node_states, mi_timeseries, connect_frac, n, output_dir):
    """
    Generate plaintext files for full simulation trace and all calculations through time.
    
    Args:
    node_states (np.array): Array of node states over time
    mi_timeseries (dict): Dictionary of MI timeseries for different methods
    connect_frac (float): Connectivity fraction
    n (int): Number of nodes
    output_dir (Path): Directory to save the output files
    """
    # Full simulation trace
    with open(output_dir / 'full_simulation_trace.txt', 'w') as f:
        f.write(f"Full Simulation Trace (connect_frac={connect_frac:.2f}, n={n})\n")
        f.write("Time Step, " + ", ".join([f"Node {i}" for i in range(n)]) + "\n")
        for t, state in enumerate(node_states):
            f.write(f"{t}, " + ", ".join([f"{value:.4f}" for value in state]) + "\n")
    
    # MI calculations through time
    for method, mi_data in mi_timeseries.items():
        with open(output_dir / f'mi_calculations_{method}.txt', 'w') as f:
            f.write(f"{method} MI Calculations (connect_frac={connect_frac:.2f}, n={n})\n")
            f.write("Time Step, Node Pair, MI Value\n")
            for t in range(mi_data.shape[0]):
                for i in range(n):
                    for j in range(i+1, n):
                        f.write(f"{t}, ({i},{j}), {mi_data[t,i,j]:.6f}\n")
    
    # Summary statistics
    with open(output_dir / 'summary_statistics.txt', 'w') as f:
        f.write(f"Summary Statistics (connect_frac={connect_frac:.2f}, n={n})\n\n")
        
        # Node state statistics
        f.write("Node State Statistics:\n")
        f.write(f"Mean: {np.mean(node_states):.4f}\n")
        f.write(f"Std Dev: {np.std(node_states):.4f}\n")
        f.write(f"Min: {np.min(node_states):.4f}\n")
        f.write(f"Max: {np.max(node_states):.4f}\n\n")
        
        # MI statistics
        for method, mi_data in mi_timeseries.items():
            f.write(f"{method} MI Statistics:\n")
            f.write(f"Mean: {np.mean(mi_data):.6f}\n")
            f.write(f"Std Dev: {np.std(mi_data):.6f}\n")
            f.write(f"Min: {np.min(mi_data):.6f}\n")
            f.write(f"Max: {np.max(mi_data):.6f}\n\n")

def generate_network_topology_description(G, connect_frac, n, output_path, connections_path):
    """
    Generate a plaintext file describing the network topology and a JSON file for node connections.
    
    Args:
    G (networkx.Graph): The network graph
    connect_frac (float): Connectivity fraction
    n (int): Number of nodes
    output_path (str): Path to save the output text file
    connections_path (str): Path to save the node connections JSON file
    """
    with open(output_path, 'w') as f:
        f.write(f"Network Topology Description (connect_frac={connect_frac:.2f}, n={n})\n\n")
        
        f.write(f"Number of nodes: {G.number_of_nodes()}\n")
        f.write(f"Number of edges: {G.number_of_edges()}\n")
        f.write(f"Average degree: {sum(dict(G.degree()).values()) / G.number_of_nodes():.2f}\n")
        f.write(f"Density: {nx.density(G):.4f}\n")
        
        if nx.is_connected(G):
            f.write("The graph is connected.\n")
            f.write(f"Average shortest path length: {nx.average_shortest_path_length(G):.4f}\n")
        else:
            f.write("The graph is not connected.\n")
            f.write(f"Number of connected components: {nx.number_connected_components(G)}\n")
        
        f.write(f"Global clustering coefficient: {nx.average_clustering(G):.4f}\n\n")
        
        f.write("Node degrees:\n")
        for node, degree in G.degree():
            f.write(f"Node {node}: {degree}\n")

    # Create a separate JSON file for node connections
    node_connections = {node: list(G.neighbors(node)) for node in G.nodes()}
    with open(connections_path, 'w') as f:
        json.dump(node_connections, f, indent=2)

# Update the main simulation function to include the new faceted MI timeseries generation
def run_simulation(connect_fracs, node_counts, time_steps, seed, output_dir):
    # ... (previous simulation code)

    # After running the simulation and saving other results
    simulation_results = {}
    for connect_frac in connect_fracs:
        simulation_results[connect_frac] = {}
        for i, n in enumerate(node_counts):
            simulation_results[connect_frac][n] = {
                'node_states': all_node_values[connect_frac][i].tolist(),
                'mi_scores': all_mi_scores[connect_frac][i],
                'graph_structure': all_graphs[connect_frac][i]  # Assuming you have this information
            }

    # Generate all outputs including faceted MI timeseries plots
    generate_faceted_mi_timeseries(simulation_results, output_dir / "simulation_outputs")

    # ... (rest of the function remains unchanged)