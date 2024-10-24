import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import os
import networkx as nx
from typing import Dict, List, Tuple
from pathlib import Path
import plotly.graph_objs as go
import ipywidgets as widgets
import nbformat
import pytest
from hypothesis import given, strategies as st

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Visualization functions
def create_network_visualization(graph: nx.Graph) -> go.Figure:
    """
    Create an interactive network visualization using Plotly.
    """
    # Implementation details...

def plot_time_series(time: np.ndarray, data: np.ndarray, labels: List[str]) -> go.Figure:
    """
    Create an interactive time-series plot.
    """
    # Implementation details...

def visualize_and_save_state_space(states: np.ndarray, labels: List[str]) -> go.Figure:
    """
    Create a 3D visualization of the state space.
    """
    # Implementation details...

def visualize_and_save_interaction_matrix(interaction_matrix):
    """
    Save and visualize the interaction matrix.
    """
    from PyDMB_visualize import visualize_interaction_matrix, visualize_connectivity
    
    np.save('Outputs/example_interaction_matrix.npy', interaction_matrix)
    logging.info("Example interaction matrix saved to Outputs/example_interaction_matrix.npy")
    visualize_interaction_matrix(interaction_matrix)
    nodes = range(interaction_matrix.shape[0])
    edges = [(i, j) for i in nodes for j in nodes if interaction_matrix[i, j] > 0]
    visualize_connectivity(nodes, edges, title='Example Node Connectivity')

def plot_heatmap(data, title, xlabel, ylabel, cmap='viridis', fmt='.2f'):
    """
    Plot a heatmap of the given data.
    """
    # Implementation details...

def plot_dmbs(dmbs, title='Dysfunctional Markov Blankets'):
    """
    Plot a bar chart of dysfunctional Markov blankets.
    """
    # Implementation details...

# Add other visualization functions here...

# Example Notebooks
def load_example_notebook(notebook_name: str) -> nbformat.NotebookNode:
    """
    Load an example Jupyter notebook.
    """
    # Implementation details...

# Interactive Widgets
class ParameterTuningWidget(widgets.VBox):
    """Custom widget for interactive parameter tuning."""

    def __init__(self, parameters: Dict[str, Tuple[float, float, float]]):
        """
        Initialize the parameter tuning widget.
        """
        super().__init__()
        # Implementation details...

# Testing
@pytest.mark.parametrize("input_data, expected_output", [
    (np.array([1, 2, 3]), np.array([2, 4, 6])),
    (np.array([0, -1, 5]), np.array([0, -2, 10])),
])
def test_example(input_data, expected_output):
    # Test implementation...
    pass

# Add other functions and classes as needed...

def plot_mi_measures_vs_graph_size(p, results, node_counts, output_dir):
    """
    Plot MI measures vs graph size for a given p value.
    """
    # Implementation details...

def create_summary_plot(all_results, node_counts, output_dir):
    """
    Create a summary plot of all results.
    """
    # Implementation details...

def visualize_matrices(matrices, titles, output_path):
    """
    Visualize multiple matrices as heatmaps.

    Args:
    matrices (list): List of 2D numpy arrays to visualize
    titles (list): List of titles for each matrix
    output_path (str): Path to save the output figure

    Returns:
    None
    """
    n = len(matrices)
    fig, axes = plt.subplots(1, n, figsize=(6*n, 5))
    if n == 1:
        axes = [axes]
    
    for ax, matrix, title in zip(axes, matrices, titles):
        sns.heatmap(matrix, ax=ax, cmap='viridis', annot=True, fmt='.2f', cbar=True)
        ax.set_title(title)
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
