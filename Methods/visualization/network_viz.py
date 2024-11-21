"""Network visualization utilities."""
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.animation import PillowWriter
from pathlib import Path
import logging
from typing import Optional
import seaborn as sns
import traceback

logger = logging.getLogger(__name__)

def plot_network_structure(G: nx.Graph,
                         output_path: Path,
                         title: Optional[str] = None) -> None:
    """Plot network structure with improved aesthetics."""
    try:
        plt.figure(figsize=(12, 12))
        pos = nx.spring_layout(G, k=1.5)  # Increased spacing
        
        # Draw edges with alpha based on weight
        edge_weights = [G[u][v].get('weight', 1.0) for u, v in G.edges()]
        nx.draw_networkx_edges(G, pos, alpha=0.2,
                             width=[w * 2 for w in edge_weights])
        
        # Draw nodes with size based on degree
        node_degrees = dict(G.degree())
        node_sizes = [v * 100 + 300 for v in node_degrees.values()]  # Increased base size
        nodes = nx.draw_networkx_nodes(G, pos,
                                     node_size=node_sizes,
                                     node_color=list(node_degrees.values()),
                                     cmap=plt.cm.viridis)
        
        # Add labels with improved style
        nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold')
        
        # Add colorbar with improved style
        cbar = plt.colorbar(nodes, label='Node Degree')
        cbar.ax.tick_params(labelsize=10)
        cbar.set_label('Node Degree', size=12, weight='bold')
        
        plt.title(title or 'Network Structure', 
                 fontsize=14, weight='bold', pad=20)
        plt.axis('off')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        logger.error(f"Error plotting network structure: {str(e)}")

def plot_network_dynamics(node_values: np.ndarray,
                        output_path: Path,
                        title: Optional[str] = None) -> None:
    """Plot network dynamics over time."""
    try:
        plt.figure(figsize=(12, 6))
        
        # Plot individual node trajectories
        for i in range(node_values.shape[1]):
            plt.plot(node_values[:, i], alpha=0.3, label=f'Node {i}')
            
        # Plot mean trajectory
        mean_state = np.mean(node_values, axis=1)
        std_state = np.std(node_values, axis=1)
        plt.plot(mean_state, color='red', linewidth=2, label='Mean State')
        plt.fill_between(range(len(mean_state)),
                        mean_state - std_state,
                        mean_state + std_state,
                        color='red', alpha=0.2)
        
        plt.title(title or 'Network Dynamics')
        plt.xlabel('Time Step')
        plt.ylabel('Node State')
        plt.grid(True, alpha=0.3)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        logger.error(f"Error plotting network dynamics: {str(e)}")

def create_network_animation(node_values: np.ndarray,
                           G: nx.Graph,
                           output_path: Path,
                           interval: int = 100) -> None:
    """Create animation of network dynamics with legend and dynamic node colors."""
    try:
        # Reduce data points for smoother animation
        n_frames = min(100, len(node_values))  # Cap at 100 frames
        frame_indices = np.linspace(0, len(node_values)-1, n_frames, dtype=int)
        node_values_sampled = node_values[frame_indices]
        
        logger.info(f"Creating animation with {n_frames} frames")
        
        # Create figure with enough space for legend
        fig = plt.figure(figsize=(15, 8))
        gs = plt.GridSpec(1, 2, width_ratios=[3, 1])  # Main plot and legend space
        ax = fig.add_subplot(gs[0])
        legend_ax = fig.add_subplot(gs[1])
        legend_ax.axis('off')
        
        # Pre-calculate layout to avoid recalculation
        pos = nx.spring_layout(G, seed=42)  # Fixed seed for consistency
        
        # Create colormap and normalization
        cmap = plt.cm.viridis
        norm = plt.Normalize(vmin=0, vmax=1)
        
        # Create static colorbar
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=legend_ax, label='Node State', 
                          orientation='horizontal', pad=0.1)
        cbar.ax.tick_params(labelsize=10)
        cbar.set_label('Node State', size=12, weight='bold')
        
        # Pre-calculate node positions and sizes
        node_list = list(G.nodes())
        node_size = 700
        edge_alpha = 0.2
        
        # Create static text objects for statistics
        stats_text = legend_ax.text(0.1, 0.8, '',
                                  transform=legend_ax.transAxes,
                                  bbox=dict(facecolor='white', 
                                          alpha=0.8,
                                          edgecolor='gray',
                                          boxstyle='round'),
                                  fontsize=10)
        
        node_text = legend_ax.text(0.1, 0.4, '',
                                 transform=legend_ax.transAxes,
                                 bbox=dict(facecolor='white',
                                         alpha=0.8,
                                         edgecolor='gray',
                                         boxstyle='round'),
                                 fontsize=10)
        
        title = ax.set_title('', fontsize=14, weight='bold', pad=20)
        
        def update(frame):
            ax.clear()
            
            # Draw edges (static)
            nx.draw_networkx_edges(G, pos, alpha=edge_alpha, ax=ax)
            
            # Draw nodes with colors based on current state
            nodes = nx.draw_networkx_nodes(G, pos,
                                         node_color=node_values_sampled[frame],
                                         node_size=node_size,
                                         cmap=cmap,
                                         vmin=0, vmax=1,
                                         ax=ax)
            
            # Add node labels with improved style
            nx.draw_networkx_labels(G, pos, ax=ax, font_size=10, 
                                  font_weight='bold')
            
            # Update title
            title.set_text(f'Network State at Time Step: {frame_indices[frame]}')
            
            # Update statistics text
            stats = {
                'Mean': np.mean(node_values_sampled[frame]),
                'Std Dev': np.std(node_values_sampled[frame]),
                'Min': np.min(node_values_sampled[frame]),
                'Max': np.max(node_values_sampled[frame])
            }
            
            stats_text.set_text('Network Statistics:\n' + 
                              '\n'.join([f"{k}: {v:.2f}" 
                                       for k, v in stats.items()]))
            
            # Update selected node states
            selected_nodes = sorted(G.nodes())[:5]  # Show first 5 nodes
            node_text.set_text('Selected Node States:\n' + 
                             '\n'.join([f"Node {n}: {node_values_sampled[frame][n]:.2f}"
                                      for n in selected_nodes]))
            
            ax.set_xticks([])
            ax.set_yticks([])
            
            return nodes,
            
        # Create animation with optimized settings
        anim = animation.FuncAnimation(
            fig,
            update,
            frames=n_frames,
            interval=interval,
            blit=True,
            cache_frame_data=False  # Reduce memory usage
        )
        
        # Save with optimized settings
        writer = PillowWriter(
            fps=min(30, 1000//interval),  # Adjust FPS based on interval
            metadata=dict(artist='PyDMB'),
            bitrate=2400
        )
        
        logger.info("Saving animation...")
        anim.save(
            output_path,
            writer=writer,
            dpi=150,  # Increased DPI for better quality
            progress_callback=lambda i, n: logger.info(f"Saving frame {i+1}/{n}")
        )
        plt.close()
        
        logger.info(f"Network animation saved to {output_path}")
        
    except Exception as e:
        logger.error(f"Error creating network animation: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

def plot_network_metrics(node_values: np.ndarray,
                        graph_matrix: np.ndarray,
                        output_path: Path) -> None:
    """Plot network metrics over time."""
    try:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # 1. Global Network Metrics
        mean_state = np.mean(node_values, axis=1)
        sync_values = [np.mean(np.abs(np.corrcoef(node_values[t]))) 
                      for t in range(len(node_values))]
        var_values = [np.var(node_values[t]) for t in range(len(node_values))]
        
        ax1.plot(mean_state, label='Mean State', color='blue')
        ax1.plot(sync_values, label='Synchronization', color='red')
        ax1.plot(var_values, label='Variance', color='green')
        ax1.set_title('Global Network Metrics')
        ax1.set_xlabel('Time Step')
        ax1.set_ylabel('Metric Value')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # 2. Node-level Metrics
        node_vars = [np.var(node_values[:, i]) for i in range(node_values.shape[1])]
        node_degrees = np.sum(graph_matrix, axis=1)
        
        ax2.scatter(node_degrees, node_vars, alpha=0.6)
        ax2.set_title('Node Variance vs Degree')
        ax2.set_xlabel('Node Degree')
        ax2.set_ylabel('Node Variance')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        logger.error(f"Error plotting network metrics: {str(e)}")

def plot_network_synchronization(node_values: np.ndarray,
                               output_path: Path) -> None:
    """Plot network synchronization analysis."""
    try:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 1. Pairwise Correlations Heatmap
        corr_matrix = np.corrcoef(node_values.T)
        sns.heatmap(corr_matrix, ax=ax1, cmap='coolwarm',
                   vmin=-1, vmax=1, center=0)
        ax1.set_title('Pairwise Node Correlations')
        
        # 2. Synchronization Over Time
        window_size = min(20, len(node_values) // 10)
        sync_values = []
        
        for t in range(window_size, len(node_values)):
            window = node_values[t-window_size:t]
            sync = np.mean(np.abs(np.corrcoef(window.T)))
            sync_values.append(sync)
            
        ax2.plot(range(window_size, len(node_values)), sync_values)
        ax2.set_title('Network Synchronization')
        ax2.set_xlabel('Time Step')
        ax2.set_ylabel('Synchronization')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        logger.error(f"Error plotting network synchronization: {str(e)}") 