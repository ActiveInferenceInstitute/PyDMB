"""Visualization utilities for Markov Blanket analysis."""
import matplotlib.pyplot as plt
import networkx as nx
import seaborn as sns
import numpy as np
from pathlib import Path
from typing import Dict, List
import logging
import pandas as pd
import json
import traceback
from matplotlib import gridspec
from ..analysis_utils import convert_to_serializable
from ..information_theory.time_series import calculate_mi_timeseries

logger = logging.getLogger(__name__)

def plot_blanket_structure(graph: nx.Graph,
                          node: int,
                          blanket: Dict[str, set],
                          results: Dict,
                          output_dir: Path) -> None:
    """Plot structure of a node's Markov blanket partition.
    
    Args:
        graph: NetworkX graph of the system
        node: Target node index
        blanket: Dictionary containing internal (focal), blanket, and external sets
        results: Dictionary of analysis results
        output_dir: Directory to save visualization
    """
    try:
        # Create structure directory
        structure_dir = output_dir / "structure"
        structure_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subgraph with all nodes
        nodes_to_include = blanket['internal'] | blanket['blanket'] | blanket['external']
        subgraph = graph.subgraph(nodes_to_include)
        
        plt.figure(figsize=(10, 10))
        pos = nx.spring_layout(subgraph, k=1.5)
        
        # Draw different node types with different colors
        # 1. Internal (focal) node
        nx.draw_networkx_nodes(subgraph, pos,
                             nodelist=list(blanket['internal']),
                             node_color='red',
                             node_size=700,
                             label='Internal (Focal)')
        
        # 2. Blanket nodes
        if blanket['blanket']:
            nx.draw_networkx_nodes(subgraph, pos,
                                 nodelist=list(blanket['blanket']),
                                 node_color='lightblue',
                                 node_size=500,
                                 label='Blanket')
        
        # 3. External nodes
        if blanket['external']:
            nx.draw_networkx_nodes(subgraph, pos,
                                 nodelist=list(blanket['external']),
                                 node_color='lightgreen',
                                 node_size=500,
                                 label='External')
        
        # Draw edges
        nx.draw_networkx_edges(subgraph, pos, alpha=0.2)
        
        plt.title(f'Markov Blanket Structure (Node {node})')
        plt.legend()
        plt.axis('off')
        plt.savefig(structure_dir / f"structure_node_{node}.png", 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        logger.error(f"Error plotting blanket structure: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

def plot_blanket_dynamics(node_values: np.ndarray, 
                         node: int,
                         blanket: Dict[str, set],
                         filename: str) -> None:
    """Plot dynamics of a node and its Markov blanket.
    
    Args:
        node_values: Time series data for all nodes
        node: Target node index
        blanket: Dictionary containing internal (focal), blanket, and external sets
        filename: Name of the output file to save the plot
    """
    try:
        plt.figure(figsize=(12, 6))
        
        # Plot focal node dynamics
        time_points = np.arange(len(node_values))
        plt.plot(time_points, node_values[:, node], 
                'r-', label=f'Node {node} (Internal)', 
                linewidth=2, alpha=0.8)
        
        # Plot blanket nodes
        blanket_nodes = list(blanket['blanket'])
        if blanket_nodes:
            blanket_mean = np.mean(node_values[:, blanket_nodes], axis=1)
            blanket_std = np.std(node_values[:, blanket_nodes], axis=1)
            
            plt.plot(time_points, blanket_mean, 
                    'b-', label='Blanket (Mean)', 
                    linewidth=2, alpha=0.8)
            plt.fill_between(time_points, 
                           blanket_mean - blanket_std,
                           blanket_mean + blanket_std,
                           color='blue', alpha=0.2,
                           label='Blanket (Std)')
        
        # Plot external nodes
        external_nodes = list(blanket['external'])
        if external_nodes:
            external_mean = np.mean(node_values[:, external_nodes], axis=1)
            external_std = np.std(node_values[:, external_nodes], axis=1)
            
            plt.plot(time_points, external_mean, 
                    'g-', label='External (Mean)', 
                    linewidth=2, alpha=0.8)
            plt.fill_between(time_points, 
                           external_mean - external_std,
                           external_mean + external_std,
                           color='green', alpha=0.2,
                           label='External (Std)')
        
        plt.title(f'Markov Blanket Dynamics for Node {node}')
        plt.xlabel('Time')
        plt.ylabel('Node State')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        
        # Save the plot
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        logger.error(f"Error plotting blanket dynamics: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

def plot_blanket_information(info_results: Dict, 
                           output_dir: Path, 
                           node: int) -> None:
    """Generate information visualizations for Markov blanket."""
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. Temporal Evolution of MI
        if any(method in info_results for method in ['kraskov_mi', 'gaussian_mi']):
            plt.figure(figsize=(12, 6))
            
            for method in ['kraskov_mi', 'gaussian_mi']:
                if method in info_results and 'temporal' in info_results[method]:
                    temporal_mi = np.array(info_results[method]['temporal'])
                    if len(temporal_mi) > 0:
                        time_points = np.arange(len(temporal_mi))
                        plt.plot(time_points, temporal_mi, 
                                label=f"{method.split('_')[0].capitalize()} MI",
                                alpha=0.7)
                        
                        # Add confidence interval
                        mean_mi = np.mean(temporal_mi)
                        std_mi = np.std(temporal_mi)
                        plt.fill_between(time_points, 
                                       temporal_mi - std_mi,
                                       temporal_mi + std_mi,
                                       alpha=0.2)
            
            plt.title(f'Temporal MI Evolution for Node {node} Blanket')
            plt.xlabel('Time Window')
            plt.ylabel('Mutual Information')
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.savefig(output_dir / f"temporal_mi_node_{node}.png", dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"Generated temporal MI plot for node {node}")
        
        # 2. MI Method Comparison
        methods_data = []
        methods_labels = []
        
        for method in ['kraskov_mi', 'gaussian_mi']:
            if method in info_results and 'temporal' in info_results[method]:
                data = np.array(info_results[method]['temporal'])
                if len(data) > 0:
                    methods_data.append(data)
                    methods_labels.append(method.split('_')[0].capitalize())
        
        if methods_data:
            plt.figure(figsize=(8, 6))
            violin_parts = plt.violinplot(methods_data, showmeans=True)
            
            # Customize violin plot
            for pc in violin_parts['bodies']:
                pc.set_facecolor('lightblue')
                pc.set_alpha(0.7)
            
            plt.xticks(range(1, len(methods_labels) + 1), methods_labels)
            plt.title(f'MI Distribution Comparison for Node {node} Blanket')
            plt.ylabel('Mutual Information')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(output_dir / f"mi_comparison_node_{node}.png", dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"Generated MI comparison plot for node {node}")
        
        # 3. Synchronization Plot
        if 'sync_values' in info_results:
            plt.figure(figsize=(10, 6))
            sync_values = np.array(info_results['sync_values'])
            time_points = np.arange(len(sync_values))
            
            plt.plot(time_points, sync_values, 'b-', label='Synchronization', alpha=0.8)
            
            # Add rolling mean
            window = min(20, len(sync_values) // 10)
            rolling_mean = np.convolve(sync_values, 
                                     np.ones(window)/window, 
                                     mode='valid')
            roll_time = np.arange(len(rolling_mean))
            plt.plot(roll_time, rolling_mean, 'r-', 
                    label=f'Rolling Mean (w={window})', 
                    linewidth=2)
            
            plt.title(f'Blanket Synchronization for Node {node}')
            plt.xlabel('Time Step')
            plt.ylabel('Synchronization')
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.savefig(output_dir / f"sync_node_{node}.png", dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"Generated synchronization plot for node {node}")
        
        # 4. Save numerical results
        with open(output_dir / f"information_metrics_node_{node}.json", 'w') as f:
            json.dump(info_results, f, indent=2)
            
        logger.info(f"Generated all information visualizations for node {node}")
        
    except Exception as e:
        logger.error(f"Error plotting blanket information for node {node}: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

def generate_blanket_summary(dynamics_data: Dict, blanket_info: Dict, output_path: Path) -> None:
    """Generate summary visualization of blanket dynamics and structure."""
    try:
        # Convert dictionary data to DataFrame format for plotting
        plot_data = []
        
        # Process dynamics metrics
        for metric, value in dynamics_data.items():
            if isinstance(value, dict):
                # Flatten nested dictionaries
                for sub_metric, sub_value in value.items():
                    plot_data.append({
                        'Metric': f"{metric}_{sub_metric}",
                        'Value': float(sub_value) if isinstance(sub_value, (int, float)) else 0.0
                    })
            else:
                plot_data.append({
                    'Metric': metric,
                    'Value': float(value) if isinstance(value, (int, float)) else 0.0
                })
        
        # Create DataFrame
        df = pd.DataFrame(plot_data)
        
        # Create visualization
        fig = plt.figure(figsize=(15, 10))
        gs = gridspec.GridSpec(2, 2)
        
        # 1. Blanket Structure Summary
        ax1 = fig.add_subplot(gs[0, 0])
        structure_sizes = {
            'Internal': len(blanket_info['internal']),
            'Blanket': len(blanket_info.get('blanket', ())),
            'External': len(blanket_info['external']),
            'Total': blanket_info.get('total_size', 0)
        }
        ax1.bar(structure_sizes.keys(), structure_sizes.values(), color='skyblue')
        ax1.set_title('Blanket Structure')
        ax1.set_ylabel('Size')
        
        # 2. Information Flow Summary
        ax2 = fig.add_subplot(gs[0, 1])
        if 'information_flow' in dynamics_data:
            flow_data = dynamics_data['information_flow']
            if isinstance(flow_data, dict):
                flow_values = [float(v) if isinstance(v, (int, float)) else 0.0 
                             for v in flow_data.values()]
                flow_labels = list(flow_data.keys())
                ax2.bar(flow_labels, flow_values, color='lightgreen')
                ax2.set_title('Information Flow')
                plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
        
        # 3. Mutual Information Summary
        ax3 = fig.add_subplot(gs[1, 0])
        if 'mutual_information' in dynamics_data:
            mi_data = dynamics_data['mutual_information']
            if isinstance(mi_data, dict):
                mi_values = [float(v) if isinstance(v, (int, float)) else 0.0 
                           for v in mi_data.values()]
                mi_labels = list(mi_data.keys())
                ax3.bar(mi_labels, mi_values, color='salmon')
                ax3.set_title('Mutual Information')
                plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45)
        
        # 4. Dynamics Metrics
        ax4 = fig.add_subplot(gs[1, 1])
        sns.barplot(data=df, x='Value', y='Metric', color='salmon', ax=ax4)
        ax4.set_title('Dynamics Metrics')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        logger.error(f"Error generating blanket summary: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

def plot_blanket_layers(node: int, results: Dict, ax: plt.Axes) -> None:
    """Plot concentric layers of Markov blanket structure with detailed information."""
    try:
        # Get blanket structure
        blanket = results.get('structure', {}).get('nested_structure', {})
        if not blanket:  # If nested_structure is empty, try direct access
            blanket = results.get('structure', {})
            
        # Get node sets
        blanket_nodes = set(n for n in blanket.get('internal', set()) if n != node)  # Blanket nodes excluding focal node
        external = blanket.get('external', set())  # External nodes
        total_nodes = results.get('structure', {}).get('total_nodes', 0)
        
        # Create concentric circles
        center = (0.5, 0.5)
        radii = [0.15, 0.35, 0.5]  # Internal, Blanket, External
        colors = ['red', 'lightblue', 'lightgreen']
        labels = ['Internal\n(Focal Node)', 'Blanket', 'External']
        
        # Draw circles from outside in
        for radius, color, label in zip(reversed(radii), reversed(colors), reversed(labels)):
            circle = plt.Circle(center, radius, color=color, alpha=0.3, label=label)
            ax.add_artist(circle)
        
        # Add detailed text labels
        # Center (Internal - Focal Node)
        ax.text(center[0], center[1], f'Node {node}', 
                ha='center', va='center', fontweight='bold', fontsize=10)
        
        # Blanket Layer
        blanket_text = (f'Blanket\n'
                       f'Size: {len(blanket_nodes)}\n'
                       f'Nodes: {sorted(blanket_nodes)}')
        ax.text(center[0], center[1]-0.2, blanket_text,
                ha='center', va='center', fontsize=8,
                bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))
        
        # External Layer
        external_text = (f'External\n'
                        f'Size: {len(external)}\n'
                        f'Nodes: {sorted(external)}')
        ax.text(center[0], center[1]-0.4, external_text,
                ha='center', va='center', fontsize=8,
                bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))
        
        # Add metrics
        coverage = len(blanket_nodes)/(total_nodes-1) if total_nodes > 1 else 0
        metrics_text = (
            f'Blanket Coverage: {coverage:.2f}\n'
            f'Network Size: {total_nodes}\n'
            f'Total Connected: {len(blanket_nodes) + len(external)}'
        )
        ax.text(0.95, 0.95, metrics_text,
                ha='right', va='top', fontsize=8,
                bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'),
                transform=ax.transAxes)
        
        # Set equal aspect ratio and remove axes
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        
        # Add legend with improved labels
        legend = ax.legend(loc='upper left', fontsize=8, title='Markov Blanket Structure')
        legend.get_frame().set_alpha(0.7)
        
        # Add title with node info
        ax.set_title(f'Markov Blanket Structure - Node {node}\n'
                    f'(Blanket Size: {len(blanket_nodes)}, '
                    f'External Size: {len(external)})',
                    pad=20)
        
    except Exception as e:
        logger.error(f"Error plotting blanket layers: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

def plot_blanket_hierarchy(hierarchy_results: Dict,
                          output_dir: Path,
                          node: int,
                          G: nx.Graph,
                          blanket: List[int]) -> None:
    """Plot hierarchical organization of a Markov blanket."""
    try:
        # 1. Layered Structure Visualization
        plt.figure(figsize=(12, 8))
        pos = nx.spring_layout(G)
        
        # Draw nodes by layer
        layers = hierarchy_results['layered_structure']['layer_distribution']
        colors = plt.cm.viridis(np.linspace(0, 1, len(layers)))
        
        for layer_idx, (layer, nodes) in enumerate(layers.items()):
            nx.draw_networkx_nodes(G, pos,
                                 nodelist=nodes,
                                 node_color=[colors[layer_idx]],
                                 node_size=500,
                                 label=f'Layer {layer}')
        
        # Draw edges
        nx.draw_networkx_edges(G, pos, alpha=0.2)
        nx.draw_networkx_labels(G, pos)
        
        plt.title(f'Hierarchical Structure (Node {node})')
        plt.legend()
        plt.savefig(output_dir / f"hierarchy_node_{node}.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Hierarchy Metrics
        plt.figure(figsize=(10, 6))
        metrics = {k: v for k, v in hierarchy_results.items() 
                  if not isinstance(v, dict)}
        plt.bar(metrics.keys(), metrics.values())
        plt.title(f'Hierarchy Metrics (Node {node})')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(output_dir / f"hierarchy_metrics_node_{node}.png", dpi=300, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        logger.error(f"Error plotting blanket hierarchy: {str(e)}")

def plot_blanket_transitions(transitions: Dict,
                           output_dir: Path,
                           node: int) -> None:
    """Plot transition analysis of a Markov blanket."""
    try:
        # 1. State Changes Plot
        plt.figure(figsize=(12, 6))
        state_changes = transitions[str(node)]['state_changes']
        times = range(len(state_changes))
        
        plt.plot([s['node'] for s in state_changes], 
                label='Node Changes', alpha=0.8)
        plt.plot([s['blanket'] for s in state_changes], 
                label='Blanket Changes', alpha=0.8)
        plt.plot([s['relative'] for s in state_changes], 
                label='Relative Changes', alpha=0.8)
        
        plt.title(f'State Transitions (Node {node})')
        plt.xlabel('Time Window')
        plt.ylabel('Change Magnitude')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(output_dir / f"transitions_node_{node}.png", dpi=300, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        logger.error(f"Error plotting blanket transitions: {str(e)}")

def plot_all_blanket_structures(network: nx.Graph, 
                              blankets: Dict[int, Dict[str, set]],
                              output_dir: Path) -> None:
    """
    Plot all Markov blanket structures in the network.
    
    Args:
        network: NetworkX graph of the system
        blankets: Dictionary mapping nodes to their blanket structures
        output_dir: Directory to save visualization
    """
    try:
        n_nodes = len(blankets)
        n_cols = min(3, n_nodes)
        n_rows = (n_nodes + n_cols - 1) // n_cols
        total_nodes = len(network)  # Use actual graph size
        
        fig = plt.figure(figsize=(6*n_cols, 6*n_rows))
        gs = gridspec.GridSpec(n_rows, n_cols)
        
        for idx, (node, blanket) in enumerate(blankets.items()):
            row = idx // n_cols
            col = idx % n_cols
            ax = fig.add_subplot(gs[row, col])
            
            # Create concentric circles
            center = (0.5, 0.5)
            radii = [0.15, 0.35, 0.5]
            colors = ['red', 'lightblue', 'lightgreen']
            labels = ['Internal\n(Focal Node)', 'Blanket', 'External']
            
            # Draw circles from outside in
            for radius, color, label in zip(reversed(radii), reversed(colors), reversed(labels)):
                circle = plt.Circle(center, radius, color=color, alpha=0.3)
                ax.add_artist(circle)
            
            # Add detailed text labels
            # Center (Internal - Focal Node)
            ax.text(center[0], center[1], f'Node {node}', 
                    ha='center', va='center', fontweight='bold', fontsize=10)
            
            # Blanket Layer
            blanket_nodes = sorted(list(blanket['blanket']))  # Use 'blanket' instead of 'internal'
            blanket_text = (f'Blanket\n'
                          f'Size: {len(blanket_nodes)}\n'
                          f'Nodes: {blanket_nodes}')
            ax.text(center[0], center[1]-0.2, blanket_text,
                    ha='center', va='center', fontsize=8,
                    bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))
            
            # External Layer
            external_nodes = sorted(list(blanket['external']))
            external_text = (f'External Network\n'
                           f'Size: {len(external_nodes)}\n'
                           f'Nodes: {external_nodes}')
            ax.text(center[0], center[1]-0.4, external_text,
                    ha='center', va='center', fontsize=8,
                    bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))
            
            # Add coverage metric
            coverage = len(blanket_nodes) / (total_nodes - 1)  # Exclude self
            ax.text(0.95, 0.95, 
                    f'Network Coverage: {coverage:.2f}\n'
                    f'Network Size: {total_nodes}',
                    ha='right', va='top', fontsize=8,
                    bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'),
                    transform=ax.transAxes)
            
            ax.set_aspect('equal')
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_title(f'Node {node} Markov Blanket', pad=20)
        
        plt.tight_layout()
        plt.savefig(output_dir / "all_blanket_structures.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("Generated visualization of all blanket structures")
        
    except Exception as e:
        logger.error(f"Error plotting all blanket structures: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

def plot_global_structure(network: nx.Graph,
                        blankets: Dict[int, Dict[str, set]],
                        output_dir: Path) -> None:
    """Create comprehensive visualization of global network structure with Markov Blankets.
    
    Args:
        network: NetworkX graph of the system
        blankets: Dictionary of Markov Blanket structures for each node
        output_dir: Directory to save visualizations
    """
    try:
        n_nodes = len(network)
        
        # Create figure with subplots
        fig = plt.figure(figsize=(20, 15))
        gs = gridspec.GridSpec(2, 2, figure=fig)
        
        # 1. Adjacency Matrix with Blanket Structure (top left)
        ax1 = fig.add_subplot(gs[0, 0])
        adjacency_matrix = nx.to_numpy_array(network)
        
        # Create blanket structure matrix
        blanket_matrix = np.zeros((n_nodes, n_nodes))
        for node in range(n_nodes):
            # Mark Internal (diagonal)
            blanket_matrix[node, node] = 1
            # Mark Blanket nodes
            for b in blankets[node]['blanket']:
                blanket_matrix[node, b] = 0.6
            # External nodes remain 0
        
        # Plot adjacency matrix with blanket structure
        im1 = ax1.imshow(blanket_matrix, cmap='YlOrRd', aspect='auto')
        ax1.set_title('Global Blanket Structure')
        ax1.set_xlabel('Node Index')
        ax1.set_ylabel('Node Index')
        
        # Add colorbar
        cbar1 = plt.colorbar(im1, ax=ax1)
        cbar1.set_ticks([0, 0.6, 1])
        cbar1.set_ticklabels(['External', 'Blanket', 'Internal'])
        
        # 2. Network Graph with Blanket Sizes (top right)
        ax2 = fig.add_subplot(gs[0, 1])
        pos = nx.spring_layout(network, k=1.5)
        
        # Node sizes based on blanket size
        node_sizes = [len(blankets[n]['blanket'])*300 for n in range(n_nodes)]
        
        nx.draw_networkx_nodes(network, pos, 
                             node_color='lightblue',
                             node_size=node_sizes,
                             alpha=0.7,
                             ax=ax2)
        nx.draw_networkx_edges(network, pos, 
                             alpha=0.2,
                             ax=ax2)
        
        # Add node labels
        labels = {n: f"{n}\n(B:{len(blankets[n]['blanket'])})" for n in range(n_nodes)}
        nx.draw_networkx_labels(network, pos, labels, ax=ax2)
        
        ax2.set_title('Network Structure\n(Node size proportional to blanket size)')
        ax2.axis('off')
        
        # 3. Blanket Size Distribution (bottom left)
        ax3 = fig.add_subplot(gs[1, 0])
        blanket_sizes = [len(blankets[n]['blanket']) for n in range(n_nodes)]
        
        # Create histogram
        ax3.hist(blanket_sizes, bins=range(min(blanket_sizes), max(blanket_sizes) + 2, 1),
                alpha=0.7, color='lightblue', edgecolor='black')
        ax3.set_title('Distribution of Blanket Sizes')
        ax3.set_xlabel('Number of Nodes in Blanket')
        ax3.set_ylabel('Frequency')
        
        # 4. Partition Composition (bottom right)
        ax4 = fig.add_subplot(gs[1, 1])
        
        # Calculate proportions for each node
        compositions = []
        for node in range(n_nodes):
            total = n_nodes
            blanket_size = len(blankets[node]['blanket'])
            external_size = len(blankets[node]['external'])
            compositions.append([1, blanket_size, external_size])  # [internal, blanket, external]
        
        compositions = np.array(compositions)
        
        # Create stacked bar plot
        bottom = np.zeros(n_nodes)
        colors = ['red', 'lightblue', 'lightgreen']
        labels = ['Internal', 'Blanket', 'External']
        
        for i, (color, label) in enumerate(zip(colors, labels)):
            ax4.bar(range(n_nodes), compositions[:, i], bottom=bottom,
                   color=color, label=label, alpha=0.7)
            bottom += compositions[:, i]
        
        ax4.set_title('Node-wise Partition Composition')
        ax4.set_xlabel('Node Index')
        ax4.set_ylabel('Number of Nodes')
        ax4.legend()
        
        # Adjust layout and save
        plt.tight_layout()
        plt.savefig(output_dir / "global_structure.png", 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("Generated global structure visualization")
        
    except Exception as e:
        logger.error(f"Error plotting global structure: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

def plot_global_dynamics(node_values: np.ndarray,
                        blankets: Dict[int, Dict[str, set]],
                        output_dir: Path) -> None:
    """Plot global dynamics of all nodes and their Markov blankets.
    
    Args:
        node_values: Time series data for all nodes
        blankets: Dictionary of Markov blankets for each node
        output_dir: Directory to save output plots
    """
    try:
        # Ensure output directory exists
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. Plot global state evolution
        plt.figure(figsize=(15, 8))
        for node in range(len(node_values[0])):
            plt.plot(node_values[:, node], alpha=0.5, label=f'Node {node}')
        
        plt.title('Global State Evolution')
        plt.xlabel('Time Step')
        plt.ylabel('State')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / "global_state_evolution.png", 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Plot blanket size distribution
        plt.figure(figsize=(10, 6))
        blanket_sizes = [len(b['internal']) + len(b['external']) 
                        for b in blankets.values()]
        plt.hist(blanket_sizes, bins=range(min(blanket_sizes), 
                max(blanket_sizes) + 2, 1),
                alpha=0.7, rwidth=0.8)
        plt.title('Distribution of Markov Blanket Sizes')
        plt.xlabel('Blanket Size')
        plt.ylabel('Count')
        plt.grid(True, alpha=0.3)
        plt.savefig(output_dir / "blanket_size_distribution.png", 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Plot temporal dynamics heatmap
        plt.figure(figsize=(12, 8))
        sns.heatmap(node_values.T, cmap='viridis', 
                   xticklabels=True, yticklabels=True)
        plt.title('Temporal Dynamics Heatmap')
        plt.xlabel('Time Step')
        plt.ylabel('Node')
        plt.savefig(output_dir / "temporal_dynamics_heatmap.png", 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        raise Exception(f"Error plotting global dynamics: {str(e)}")

def plot_evolution_analysis(evolution_results: Dict,
                          output_dir: Path) -> None:
    """Plot evolution analysis results."""
    try:
        if not evolution_results:
            logger.warning("No evolution results to plot")
            return
            
        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. MI Evolution
        plt.figure(figsize=(12, 6))
        has_data = False
        
        # Create color map for nodes
        n_nodes = len(evolution_results)
        colors = plt.cm.viridis(np.linspace(0, 1, n_nodes))
        
        for idx, (node, results) in enumerate(evolution_results.items()):
            if not results:  # Skip empty results
                continue
                
            temporal_data = results.get('temporal_evolution', {})
            if not temporal_data:  # Skip if no temporal data
                continue
                
            metrics = temporal_data.get('temporal_metrics', [])
            if not metrics:  # Skip if no metrics
                continue
                
            # Extract synchronization values
            sync_values = [m.get('synchronization', 0.0) for m in metrics]
            if sync_values and any(v != 0 for v in sync_values):
                plt.plot(sync_values, 
                        label=f'Node {node}',
                        color=colors[idx],
                        alpha=0.7)
                has_data = True
                
        if has_data:
            plt.title('Evolution of Synchronization')
            plt.xlabel('Time Window')
            plt.ylabel('Synchronization')
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(output_dir / "sync_evolution.png", dpi=300, bbox_inches='tight')
        else:
            logger.warning("No valid synchronization data to plot")
        plt.close()
        
    except Exception as e:
        logger.error(f"Error plotting evolution analysis: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

def plot_relationship_analysis(relationship_results: Dict,
                             graph_matrix: np.ndarray,
                             output_dir: Path) -> None:
    """Plot relationship analysis results."""
    try:
        if not relationship_results:  # Check if results are empty
            logger.warning("No relationship results to plot")
            return
            
        nodes = list(relationship_results.keys())
        n_nodes = len(nodes)
        
        if n_nodes < 2:  # Check if we have enough nodes
            logger.warning("Not enough nodes for relationship analysis")
            return
        
        # 1. Overlap Matrix
        plt.figure(figsize=(10, 8))
        overlap_matrix = np.zeros((n_nodes, n_nodes))
        for i, node1 in enumerate(nodes):
            for j, node2 in enumerate(nodes):
                if node1 != node2:
                    try:
                        overlap_matrix[i, j] = relationship_results[node1][node2].get('overlap_ratio', 0)
                    except (KeyError, AttributeError, TypeError):
                        overlap_matrix[i, j] = 0
        
        # Only create heatmap if we have valid data
        if np.any(overlap_matrix):
            sns.heatmap(overlap_matrix, 
                       xticklabels=nodes,
                       yticklabels=nodes,
                       cmap='viridis',
                       annot=True,
                       fmt='.2f')
            plt.title('Blanket Overlap Ratio Matrix')
            plt.savefig(output_dir / "overlap_matrix.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Distance vs Overlap Scatter
        plt.figure(figsize=(10, 6))
        distances = []
        overlaps = []
        for node1 in nodes:
            for node2 in nodes:
                if node1 != node2:
                    try:
                        rel = relationship_results[node1][node2]
                        if isinstance(rel, dict) and 'distance' in rel and 'overlap_ratio' in rel:
                            dist = rel['distance']
                            ovlp = rel['overlap_ratio']
                            if isinstance(dist, (int, float)) and isinstance(ovlp, (int, float)):
                                distances.append(dist)
                                overlaps.append(ovlp)
                    except (KeyError, AttributeError, TypeError):
                        continue
        
        if distances and overlaps:  # Only plot if we have valid data
            plt.scatter(distances, overlaps, alpha=0.6)
            plt.xlabel('Network Distance')
            plt.ylabel('Overlap Ratio')
            plt.title('Relationship between Distance and Overlap')
            plt.grid(True, alpha=0.3)
            plt.savefig(output_dir / "distance_overlap_relationship.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Save numerical results
        try:
            with open(output_dir / "relationship_metrics.json", 'w') as f:
                json.dump(convert_to_serializable(relationship_results), f, indent=2)
        except Exception as e:
            logger.error(f"Error saving relationship metrics: {str(e)}")
        
    except Exception as e:
        logger.error(f"Error plotting relationship analysis: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

def calculate_internal_flow(node_values: np.ndarray, blanket: Dict[str, set]) -> np.ndarray:
    """Calculate internal information flow within blanket."""
    try:
        # Convert blanket sets to lists for indexing
        internal_nodes = list(blanket['internal'])
        if len(internal_nodes) <= 1:
            return np.zeros(len(node_values))
            
        # Calculate mean pairwise MI over time
        window_size = min(20, len(node_values) // 10)
        flow = np.zeros(len(node_values))
        
        for t in range(window_size, len(node_values)):
            window = node_values[t-window_size:t]
            pairwise_mi = []
            
            for i in range(len(internal_nodes)):
                for j in range(i+1, len(internal_nodes)):
                    pair_data = np.column_stack([
                        window[:, internal_nodes[i]], 
                        window[:, internal_nodes[j]]
                    ])
                    mi = calculate_mi_timeseries(pair_data)
                    if isinstance(mi, np.ndarray):
                        pairwise_mi.append(np.mean(mi))
                    else:
                        pairwise_mi.append(mi)
                        
            flow[t] = np.mean(pairwise_mi) if pairwise_mi else 0.0
            
        return flow
        
    except Exception as e:
        logger.error(f"Error calculating internal flow: {str(e)}")
        return np.zeros(len(node_values))

def calculate_external_flow(node_values: np.ndarray, 
                          blanket_values: np.ndarray) -> np.ndarray:
    """Calculate external information flow between node and blanket."""
    try:
        if len(node_values) == 0 or len(blanket_values) == 0:
            return np.zeros(len(node_values))
            
        # Calculate MI between node and mean blanket state
        window_size = min(20, len(node_values) // 10)
        flow = np.zeros(len(node_values))
        
        for t in range(window_size, len(node_values)):
            node_window = node_values[t-window_size:t]
            blanket_window = blanket_values[t-window_size:t]
            
            pair_data = np.column_stack([node_window, blanket_window])
            mi = calculate_mi_timeseries(pair_data)
            
            flow[t] = np.mean(mi) if isinstance(mi, np.ndarray) else mi
            
        return flow
        
    except Exception as e:
        logger.error(f"Error calculating external flow: {str(e)}")
        return np.zeros(len(node_values))

def calculate_pairwise_information_flow(node1_values: np.ndarray,
                                      node2_values: np.ndarray,
                                      window_size: int = 20) -> float:
    """Calculate pairwise information flow between two nodes."""
    try:
        if len(node1_values) != len(node2_values):
            return 0.0
            
        # Calculate MI using time series
        pair_data = np.column_stack([node1_values, node2_values])
        mi = calculate_mi_timeseries(pair_data)
        
        if isinstance(mi, np.ndarray):
            return float(np.mean(mi))
        return float(mi)
        
    except Exception as e:
        logger.error(f"Error calculating pairwise information flow: {str(e)}")
        return 0.0

def validate_sync_data(results: Dict) -> List[Dict]:
    """Validate and extract synchronization data from results."""
    sync_data = []
    try:
        for node, node_results in results.items():
            if not isinstance(node_results, dict):
                logger.warning(f"Invalid results format for node {node}")
                continue
                
            dynamics = node_results.get('dynamics', {})
            if not isinstance(dynamics, dict):
                logger.warning(f"Invalid dynamics format for node {node}")
                continue
                
            temporal = dynamics.get('temporal_evolution', {})
            if not isinstance(temporal, dict):
                logger.warning(f"Invalid temporal evolution format for node {node}")
                continue
                
            metrics = temporal.get('temporal_metrics', [])
            if not isinstance(metrics, list):
                logger.warning(f"Invalid metrics format for node {node}")
                continue
                
            for metric in metrics:
                if not isinstance(metric, dict):
                    continue
                    
                sync_value = metric.get('synchronization')
                if isinstance(sync_value, (int, float)) and sync_value != 0:
                    sync_data.append({
                        'node': int(node),
                        'time': metric.get('time', 0),
                        'synchronization': sync_value
                    })
                    
        if not sync_data:
            logger.warning("No valid synchronization data found")
            logger.debug("Results structure:")
            for node, results in results.items():
                logger.debug(f"Node {node} results structure: {results.keys()}")
        else:
            logger.info(f"Found {len(sync_data)} valid synchronization data points")
            
        return sync_data
        
    except Exception as e:
        logger.error(f"Error validating sync data: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return []

def plot_blanket_information_flow(node_values: np.ndarray,
                                node: int,
                                blanket: Dict[str, set],
                                metrics: Dict,
                                output_dir: Path) -> None:
    """Plot information flow analysis for a node's Markov blanket.
    
    Visualizes relationships between:
    - Internal state (focal node)
    - Blanket states (direct connections + co-parents)
    - External states (remaining nodes)
    """
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        fig = plt.figure(figsize=(20, 15))
        gs = gridspec.GridSpec(3, 2)

        # 1. Information Flow Measures (top left)
        ax1 = fig.add_subplot(gs[0, 0])
        flow_metrics = metrics.get('information_flow', {})
        mi_metrics = metrics.get('mutual_information', {})
        
        # Prepare data with clearer labels
        flow_labels = [
            'Internal→Blanket', 'Blanket→Internal',
            'Internal→External', 'External→Internal',
            'Blanket→External', 'External→Blanket'
        ]
        flow_values = [
            float(flow_metrics.get('node_to_internal', 0)),
            float(flow_metrics.get('internal_to_node', 0)),
            float(flow_metrics.get('node_to_external', 0)),
            float(flow_metrics.get('external_to_node', 0)),
            float(flow_metrics.get('internal_to_external', 0)),
            float(flow_metrics.get('external_to_internal', 0))
        ]
        
        # Color scheme for different relationships
        colors = {
            'internal_blanket': ['#2ecc71', '#a9dfbf'],  # Green shades
            'internal_external': ['#e74c3c', '#f5b7b1'],  # Red shades
            'blanket_external': ['#3498db', '#aed6f1']   # Blue shades
        }
        
        bar_colors = []
        for i in range(0, len(flow_values), 2):
            if i == 0:
                bar_colors.extend(colors['internal_blanket'])
            elif i == 2:
                bar_colors.extend(colors['internal_external'])
            else:
                bar_colors.extend(colors['blanket_external'])
        
        # Create bar plot
        x_pos = np.arange(len(flow_labels))
        bars = ax1.bar(x_pos, flow_values, color=bar_colors, width=0.7)
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax1.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.3f}',
                        ha='center', va='bottom',
                        fontsize=10)
        
        # Customize axes
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(flow_labels, rotation=45, ha='right')
        ax1.set_title('Information Flow Between Node Types\n(Transfer Entropy)', pad=20)
        ax1.set_ylabel('Transfer Entropy (nats)')
        
        # Add grid and set limits
        ax1.grid(True, axis='y', linestyle='--', alpha=0.3)
        max_val = max(flow_values) if max(flow_values) > 0 else 1
        ax1.set_ylim(0, max_val * 1.2)
        
        # Add legend for relationship types
        legend_elements = [
            plt.Rectangle((0,0),1,1, facecolor=colors['internal_blanket'][0], 
                         label='Internal-Blanket Flow'),
            plt.Rectangle((0,0),1,1, facecolor=colors['internal_external'][0], 
                         label='Internal-External Flow'),
            plt.Rectangle((0,0),1,1, facecolor=colors['blanket_external'][0], 
                         label='Blanket-External Flow')
        ]
        # Below the mutual-information text, which fills the upper right corner
        ax1.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.0, 0.78))
        
        # Add net flow values as text
        net_flows = {
            'Internal-Blanket': flow_values[0] - flow_values[1],
            'Internal-External': flow_values[2] - flow_values[3],
            'Blanket-External': flow_values[4] - flow_values[5]
        }
        net_flow_text = 'Net Information Flows:\n' + '\n'.join(
            f'{k}: {v:.3f} nats' for k, v in net_flows.items()
        )
        ax1.text(0.02, 0.98, net_flow_text,
                transform=ax1.transAxes,
                verticalalignment='top',
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=1.0),
                fontsize=10)
        
        # Add MI values with clearer labels
        mi_values = [
            ('Internal-Blanket', mi_metrics.get('node_internal', 0)),
            ('Internal-External', mi_metrics.get('node_external', 0)),
            ('Blanket-External', mi_metrics.get('internal_external', 0))
        ]
        mi_text = 'Mutual Information:\n' + '\n'.join(
            f'{name}: {value:.3f} bits' for name, value in mi_values
        )
        ax1.text(0.98, 0.98, mi_text,
                transform=ax1.transAxes,
                verticalalignment='top',
                horizontalalignment='right',
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=1.0),
                fontsize=10)

        # 2. Blanket Synchronization Matrix (top right)
        ax2 = fig.add_subplot(gs[0, 1])
        blanket_nodes = list(blanket.get('blanket', set()))
        
        if len(blanket_nodes) > 1:
            blanket_data = node_values[:, blanket_nodes]
            sync_matrix = np.corrcoef(blanket_data.T)
            mask = np.isnan(sync_matrix)
            
            sns.heatmap(sync_matrix, 
                       ax=ax2, 
                       cmap='coolwarm',
                       center=0,
                       vmin=-1, 
                       vmax=1,
                       mask=mask,
                       square=True,
                       xticklabels=[f'Blanket {n}' for n in blanket_nodes],
                       yticklabels=[f'Blanket {n}' for n in blanket_nodes])
            ax2.set_title('Blanket States Synchronization Matrix')
        else:
            ax2.text(0.5, 0.5, 'Insufficient blanket nodes\nfor synchronization analysis',
                    ha='center', va='center')
            ax2.set_title('Blanket States Synchronization (N/A)')

        # 3. Node-Blanket Dynamics (bottom)
        ax3 = fig.add_subplot(gs[1, :])
        node_data = node_values[:, node]
        
        if blanket_nodes:
            blanket_data = node_values[:, blanket_nodes]
            blanket_mean = np.mean(blanket_data, axis=1)
            blanket_std = np.std(blanket_data, axis=1)
            
            time_points = np.arange(len(node_data))
            ax3.plot(time_points, node_data, 
                    label=f'Internal State (Node {node})', 
                    color='red', 
                    linewidth=2)
            ax3.plot(time_points, blanket_mean, 
                    label='Blanket States (Mean)', 
                    color='blue', 
                    linewidth=2)
            ax3.fill_between(time_points,
                           blanket_mean - blanket_std,
                           blanket_mean + blanket_std,
                           color='blue', 
                           alpha=0.2,
                           label='Blanket States (±1σ)')
            
            corr = np.corrcoef(node_data, blanket_mean)[0, 1]
            ax3.text(0.02, 0.98, 
                    f'Internal-Blanket Correlation: {corr:.3f}',
                    transform=ax3.transAxes,
                    verticalalignment='top',
                    bbox=dict(facecolor='white', alpha=0.8))
            
            ax3.set_title('Internal State and Blanket States Dynamics')
            ax3.set_xlabel('Time Steps')
            ax3.set_ylabel('Normalized State Values')
            ax3.legend(loc='upper right')
            ax3.grid(True, alpha=0.3)
        else:
            ax3.text(0.5, 0.5, 'No blanket states available',
                    ha='center', va='center')
            ax3.set_title('Internal-Blanket Dynamics (N/A)')

        # Add overall title
        fig.suptitle(f'Markov Blanket Analysis for Node {node}\n' + 
                    f'(Internal: 1, Blanket: {len(blanket_nodes)}, ' +
                    f'External: {len(blanket.get("external", set()))} nodes)',
                    fontsize=14, y=0.95)

        plt.tight_layout()
        plt.savefig(output_dir / f"information_flow_node_{node}.png", 
                   dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Saved enhanced information flow visualization for node {node}")

    except Exception as e:
        logger.error(f"Error plotting blanket information flow: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

def plot_global_blanket_summary(all_results: Dict,
                              node_values: np.ndarray,
                              graph_matrix: np.ndarray,
                              output_dir: Path) -> None:
    """Generate comprehensive summary of all blankets."""
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        n_nodes = len(graph_matrix)
        
        # Extract synchronization data with better validation
        sync_data = []
        for node, results in all_results.items():
            try:
                if isinstance(results, dict) and 'dynamics' in results:
                    dynamics = results['dynamics']
                    if isinstance(dynamics, dict) and 'temporal_evolution' in dynamics:
                        temporal = dynamics['temporal_evolution']
                        if isinstance(temporal, dict) and 'temporal_metrics' in temporal:
                            metrics = temporal['temporal_metrics']
                            if isinstance(metrics, list):
                                for metric in metrics:
                                    if isinstance(metric, dict) and 'synchronization' in metric:
                                        sync_value = metric.get('synchronization', 0.0)
                                        if isinstance(sync_value, (int, float)) and sync_value != 0:
                                            sync_data.append({
                                                'node': int(node),
                                                'time': metric.get('time', 0),
                                                'synchronization': sync_value
                                            })
            except Exception as e:
                logger.error(f"Error processing sync data for node {node}: {str(e)}")
                continue

        if sync_data:
            logger.info(f"Found {len(sync_data)} valid synchronization data points")
            
            # Convert to DataFrame for easier plotting
            import pandas as pd
            sync_df = pd.DataFrame(sync_data)
            
            # 1. Synchronization Evolution Plot
            plt.figure(figsize=(12, 6))
            for node in sorted(sync_df['node'].unique()):
                node_data = sync_df[sync_df['node'] == node]
                if not node_data.empty:
                    plt.plot(node_data['time'], node_data['synchronization'],
                            label=f'Node {node}', alpha=0.7)
            
            plt.title('Blanket Synchronization Evolution')
            plt.xlabel('Time')
            plt.ylabel('Synchronization')
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(output_dir / "sync_evolution.png", dpi=300, bbox_inches='tight')
            plt.close()
            
            # 2. Synchronization Distribution
            plt.figure(figsize=(10, 6))
            sns.histplot(data=sync_df, x='synchronization', hue='node', 
                        multiple="stack", bins=20)
            plt.title('Distribution of Synchronization Values')
            plt.xlabel('Synchronization')
            plt.ylabel('Count')
            plt.tight_layout()
            plt.savefig(output_dir / "sync_distribution.png", dpi=300, bbox_inches='tight')
            plt.close()
            
            # 3. Synchronization Heatmap
            pivot_df = sync_df.pivot(index='time', columns='node', values='synchronization')
            plt.figure(figsize=(12, 8))
            sns.heatmap(pivot_df, cmap='viridis', 
                       xticklabels=True, yticklabels=True)
            plt.title('Synchronization Heatmap')
            plt.xlabel('Node')
            plt.ylabel('Time')
            plt.tight_layout()
            plt.savefig(output_dir / "sync_heatmap.png", dpi=300, bbox_inches='tight')
            plt.close()
            
            # Save synchronization statistics
            sync_stats = {
                'global_mean': float(sync_df['synchronization'].mean()),
                'global_std': float(sync_df['synchronization'].std()),
                'per_node': {
                    str(node): {
                        'mean': float(node_data['synchronization'].mean()),
                        'std': float(node_data['synchronization'].std()),
                        'max': float(node_data['synchronization'].max()),
                        'min': float(node_data['synchronization'].min())
                    }
                    for node in sync_df['node'].unique()
                }
            }
            
            with open(output_dir / "sync_statistics.json", 'w') as f:
                json.dump(sync_stats, f, indent=2)
                
            logger.info("Generated synchronization visualizations and statistics")
        else:
            logger.warning("No valid synchronization data to plot")
            logger.debug("Results structure:")
            for node, results in all_results.items():
                logger.debug(f"Node {node} results keys: {list(results.keys())}")
                if 'dynamics' in results:
                    logger.debug(f"Node {node} dynamics keys: {list(results['dynamics'].keys())}")

        # Continue with other visualizations...
        # (rest of the function remains the same)

    except Exception as e:
        logger.error(f"Error plotting global blanket summary: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
