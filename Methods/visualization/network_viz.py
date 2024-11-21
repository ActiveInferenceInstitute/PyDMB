"""Network visualization utilities."""
import matplotlib.pyplot as plt
import networkx as nx
import seaborn as sns
import numpy as np
from pathlib import Path
from typing import Dict, List
import logging

logger = logging.getLogger(__name__)

def plot_network_structure(G: nx.Graph, 
                         output_path: Path,
                         title: str = None,
                         node_colors: List = None,
                         node_sizes: List = None) -> None:
    """Plot network structure with enhanced visualization."""
    try:
        plt.figure(figsize=(12, 8))
        pos = nx.spring_layout(G)
        
        # Draw nodes
        nx.draw_networkx_nodes(G, pos,
                             node_color=node_colors or 'lightblue',
                             node_size=node_sizes or 500)
        
        # Draw edges
        nx.draw_networkx_edges(G, pos, alpha=0.5)
        
        # Add labels
        nx.draw_networkx_labels(G, pos)
        
        if title:
            plt.title(title)
            
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        logger.error(f"Error plotting network structure: {str(e)}")

def plot_dynamics_summary(node_values: np.ndarray,
                        output_path: Path,
                        title: str = None) -> None:
    """Plot summary of network dynamics."""
    try:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # Plot node trajectories
        for i in range(node_values.shape[1]):
            ax1.plot(node_values[:, i], alpha=0.5)
        ax1.set_title('Node Trajectories')
        ax1.set_xlabel('Time Step')
        ax1.set_ylabel('State')
        
        # Plot correlation heatmap
        corr_matrix = np.corrcoef(node_values.T)
        sns.heatmap(corr_matrix, ax=ax2, cmap='coolwarm', center=0)
        ax2.set_title('Node Correlations')
        
        if title:
            fig.suptitle(title)
            
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        logger.error(f"Error plotting dynamics summary: {str(e)}") 