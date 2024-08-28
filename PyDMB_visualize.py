import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import os
import networkx as nx

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def plot_heatmap(data, title, xlabel, ylabel, cmap='viridis', fmt='.2f'):
    """
    Plot a heatmap of the given data.

    Parameters:
    - data: 2D numpy array to visualize.
    - title: Title of the heatmap.
    - xlabel: Label for the x-axis.
    - ylabel: Label for the y-axis.
    - cmap: Colormap to use for the heatmap.
    - fmt: String formatting code to use for annotations.
    """
    logging.info(f"Plotting heatmap with title: {title}")
    plt.figure(figsize=(10, 8))
    sns.heatmap(data, annot=True, cmap=cmap, fmt=fmt)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    os.makedirs('Outputs', exist_ok=True)
    save_path = os.path.join('Outputs', f"{title.replace(' ', '_')}.png")
    plt.savefig(save_path)
    plt.close()
    logging.info(f"Heatmap saved to {save_path}")

def plot_dmbs(dmbs, title='Dysfunctional Markov Blankets'):
    """
    Plot a bar chart of dysfunctional Markov blankets.

    Parameters:
    - dmbs: Dictionary of dysfunctional Markov blankets.
    - title: Title of the plot.
    """
    logging.info(f"Plotting DMBs with title: {title}")
    plt.figure(figsize=(10, 6))
    plt.bar(dmbs.keys(), dmbs.values(), color='red')
    plt.xlabel('Variable')
    plt.ylabel('Dysfunction Index')
    plt.title(title)
    os.makedirs('Outputs', exist_ok=True)
    save_path = os.path.join('Outputs', f"{title.replace(' ', '_')}.png")
    plt.savefig(save_path)
    plt.close()
    logging.info(f"Plot saved to {save_path}")

def visualize_interaction_matrix(interaction_matrix):
    """
    Visualize the interaction matrix as a heatmap.

    Parameters:
    - interaction_matrix: 2D numpy array representing the interaction matrix.
    """
    logging.info("Visualizing interaction matrix.")
    num_nodes = interaction_matrix.shape[0]
    labels = [f'Node {i}' for i in range(num_nodes)]
    plt.figure(figsize=(10, 8))
    sns.heatmap(interaction_matrix, cmap='coolwarm', annot=True, fmt='d', xticklabels=labels, yticklabels=labels)
    plt.title('Interaction Matrix Heatmap')
    plt.tight_layout()
    os.makedirs('Outputs', exist_ok=True)
    save_path = 'Outputs/interaction_matrix_heatmap.png'
    plt.savefig(save_path)
    plt.close()
    logging.info(f"Interaction matrix heatmap saved to {save_path}")

def visualize_state_data(state_data):
    """
    Visualize state data as a heatmap.

    Parameters:
    - state_data: 2D numpy array representing the state data.
    """
    plot_heatmap(state_data, 'State Data', 'Time Steps', 'Variables')

def visualize_dysfunction_indices(dysfunction_indices):
    """
    Visualize dysfunction indices as a heatmap.

    Parameters:
    - dysfunction_indices: Dictionary of dysfunction indices.
    """
    indices = np.array(list(dysfunction_indices.values())).reshape(-1, 1)
    plot_heatmap(indices, 'Dysfunction Indices', 'Variables', 'Dysfunction Index', fmt='.3f')

def visualize_dmbs(dmbs):
    """
    Visualize dysfunctional Markov blankets as a heatmap.

    Parameters:
    - dmbs: Dictionary of dysfunctional Markov blankets.
    """
    if not dmbs:
        logging.warning("No DMBs to visualize.")
        return
    dmb_values = np.array(list(dmbs.values()))
    plt.figure(figsize=(10, 8))
    sns.heatmap(dmb_values.reshape(-1, 1), annot=True, cmap='YlOrRd', fmt='.2f')
    plt.title('Dysfunctional Markov Blankets')
    os.makedirs('Outputs', exist_ok=True)
    save_path = 'Outputs/DMBs.png'
    plt.savefig(save_path)
    plt.close()
    logging.info(f"DMBs heatmap saved to {save_path}")

def visualize_markov_blankets(blankets, n_variables):
    """
    Visualize Markov blankets as a heatmap.

    Parameters:
    - blankets: Dictionary of Markov blankets.
    - n_variables: Number of variables in the system.
    """
    blanket_matrix = np.zeros((n_variables, n_variables))
    for var, blanket in blankets.items():
        blanket_matrix[var, blanket] = 1
    plot_heatmap(blanket_matrix, 'Markov Blankets', 'Variables', 'Variables', cmap='coolwarm', fmt='.2f')

def visualize_factor_list(factor_list, title):
    """
    Visualize a list of factors as heatmaps.

    Parameters:
    - factor_list: List of 2D numpy arrays representing the factors.
    - title: Title of the visualization.
    """
    logging.info(f"Visualizing factor list with title: {title}")
    n_factors = len(factor_list)
    fig, axes = plt.subplots(1, n_factors, figsize=(5 * n_factors, 5))
    if n_factors == 1:
        axes = [axes]
    for i, factor in enumerate(factor_list):
        sns.heatmap(factor, ax=axes[i], cmap='viridis', annot=True, fmt='.2f')
        axes[i].set_title(f'Factor {i+1}')
    fig.suptitle(title)
    os.makedirs('Outputs', exist_ok=True)
    save_path = os.path.join('Outputs', f"{title.replace(' ', '_')}.png")
    plt.savefig(save_path)
    plt.close()
    logging.info(f"Factor list heatmap saved to {save_path}")

def visualize_connectivity(nodes, edges, title='Node Connectivity'):
    """
    Visualize node connectivity using NetworkX.

    Parameters:
    - nodes: List of nodes.
    - edges: List of edges.
    - title: Title of the visualization.
    """
    logging.info(f"Visualizing connectivity with title: {title}")
    G = nx.Graph()
    G.add_nodes_from(nodes)
    G.add_edges_from(edges)
    plt.figure(figsize=(12, 8))
    pos = nx.spring_layout(G)
    nx.draw(G, pos, with_labels=True, node_color='skyblue', node_size=2000, edge_color='gray', linewidths=1, font_size=15)
    plt.title(title)
    os.makedirs('Outputs', exist_ok=True)
    save_path = os.path.join('Outputs', f"{title.replace(' ', '_')}.png")
    plt.savefig(save_path)
    plt.close()
    logging.info(f"Connectivity plot saved to {save_path}")

def visualize_connectivity_matrix(G, save_path='Outputs/connectivity_matrix.png'):
    """
    Visualize the connectivity matrix using NetworkX.

    Parameters:
    - G: NetworkX graph object.
    - save_path: Path to save the visualization.
    """
    logging.info("Visualizing connectivity matrix using NetworkX.")
    plt.figure(figsize=(12, 8))
    pos = nx.spring_layout(G)
    nx.draw(G, pos, with_labels=True, node_color='skyblue', edge_color='gray', node_size=500, font_size=10)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()
    logging.info(f"Connectivity matrix saved to {save_path}")

def log_dysfunction_indices(dysfunction_indices):
    """
    Log dysfunction indices.

    Parameters:
    - dysfunction_indices: Dictionary of dysfunction indices.
    """
    logging.info("Logging dysfunction indices:")
    for variable, index in dysfunction_indices.items():
        logging.info(f"Variable: {variable}, Dysfunction Index: {index}")

def log_dysfunctional_markov_blankets(dmbs):
    """
    Log dysfunctional Markov blankets.

    Parameters:
    - dmbs: Dictionary of dysfunctional Markov blankets.
    """
    logging.info("Logging dysfunctional Markov blankets:")
    for variable, blanket in dmbs.items():
        logging.info(f"Variable: {variable}, Dysfunctional Markov Blanket: {blanket}")

def plot_dmbs_safely(dmbs, title='Dysfunctional Markov Blankets'):
    """
    Safely plot dysfunctional Markov blankets.

    Parameters:
    - dmbs: Dictionary of dysfunctional Markov blankets.
    - title: Title of the plot.
    """
    if not dmbs:
        logging.warning("No DMBs to plot.")
        return
    plot_dmbs(dmbs, title)

def visualize_matrices(matrices, titles, cmap='viridis', fmt='.2f'):
    """
    Visualize a list of matrices with corresponding titles.

    Parameters:
    - matrices: List of 2D numpy arrays to visualize.
    - titles: List of titles for each matrix.
    - cmap: Colormap to use for the heatmaps.
    - fmt: String formatting code to use for annotations.
    """
    logging.info("Visualizing matrices.")
    n_matrices = len(matrices)
    fig, axes = plt.subplots(1, n_matrices, figsize=(5 * n_matrices, 5))
    if n_matrices == 1:
        axes = [axes]
    for i, (matrix, title) in enumerate(zip(matrices, titles)):
        sns.heatmap(matrix, ax=axes[i], cmap=cmap, annot=True, fmt=fmt)
        axes[i].set_title(title)
    fig.suptitle('Matrices Visualization')
    os.makedirs('Outputs', exist_ok=True)
    save_path = os.path.join('Outputs', 'matrices_visualization.png')
    plt.savefig(save_path)
    plt.close()
    logging.info(f"Matrices visualization saved to {save_path}")
