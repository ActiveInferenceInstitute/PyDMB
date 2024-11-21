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

def plot_blanket_structure(results: Dict,
                          output_dir: Path,
                          node: int,
                          G: nx.Graph,
                          blanket: List[int]) -> None:
    """Plot structural analysis of a Markov blanket."""
    try:
        # Convert blanket list to tuple for hashing
        blanket_set = tuple(sorted(blanket))  # Make hashable
        
        # 1. Network Structure Plot
        plt.figure(figsize=(10, 10))
        ax = plt.gca()
        pos = nx.spring_layout(G)
        
        # Draw blanket nodes
        blanket_nodes = nx.draw_networkx_nodes(G, pos,
                                             nodelist=list(blanket_set),  # Convert back to list
                                             node_color='lightblue',
                                             node_size=500,
                                             label='Blanket')
        
        # Draw central node
        central_node = nx.draw_networkx_nodes(G, pos,
                                            nodelist=[node],
                                            node_color='red',
                                            node_size=700,
                                            label='Target Node')
        
        # Draw edges with different colors
        blanket_edges = [(u, v) for u, v in G.edges() 
                        if u in blanket_set and v in blanket_set]
        external_edges = [(u, v) for u, v in G.edges() 
                        if u == node or v == node]
        
        nx.draw_networkx_edges(G, pos, edgelist=blanket_edges, alpha=0.2)
        nx.draw_networkx_edges(G, pos, edgelist=external_edges, 
                             edge_color='red', alpha=0.5)
        
        plt.title(f'Markov Blanket Structure (Node {node})')
        plt.legend()
        plt.savefig(output_dir / f"structure_node_{node}.png", 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Metrics Summary
        plt.figure(figsize=(10, 6))
        # Convert results to simple types for DataFrame
        metrics_data = {
            'Metric': [],
            'Value': []
        }
        for key, value in results.items():
            if isinstance(value, (int, float)):  # Only plot numeric metrics
                metrics_data['Metric'].append(str(key))
                metrics_data['Value'].append(float(value))
                
        metrics_df = pd.DataFrame(metrics_data)
        if not metrics_df.empty:
            sns.barplot(data=metrics_df, x='Value', y='Metric')
            plt.title(f'Structural Metrics (Node {node})')
            plt.tight_layout()
            plt.savefig(output_dir / f"metrics_node_{node}.png", 
                       dpi=300, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        logger.error(f"Error plotting blanket structure: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

def plot_blanket_dynamics(dynamics_results: Dict,
                         node_values: np.ndarray,
                         output_dir: Path,
                         node: int,
                         blanket: List[int]) -> None:
    """Plot dynamics analysis of a Markov blanket."""
    try:
        # 1. Time Series Plot
        plt.figure(figsize=(12, 6))
        
        # Plot node dynamics
        plt.plot(node_values[:, node], 
                label='Node', color='red', linewidth=2)
        
        # Plot blanket members
        for b in blanket:
            plt.plot(node_values[:, b], 
                    alpha=0.3, color='blue', linewidth=1)
            
        # Plot mean blanket dynamics
        blanket_mean = np.mean(node_values[:, blanket], axis=1)
        plt.plot(blanket_mean, 
                label='Blanket Mean', color='blue', 
                linewidth=2, linestyle='--')
        
        plt.title(f'Node and Blanket Dynamics (Node {node})')
        plt.xlabel('Time Step')
        plt.ylabel('State')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(output_dir / f"dynamics_node_{node}.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Synchronization Analysis
        plt.figure(figsize=(12, 6))
        sync_values = dynamics_results.get('synchronization', [])
        if sync_values:
            plt.plot(sync_values, label='Synchronization')
            plt.title(f'Blanket Synchronization (Node {node})')
            plt.xlabel('Time Step')
            plt.ylabel('Synchronization')
            plt.grid(True, alpha=0.3)
            plt.savefig(output_dir / f"sync_node_{node}.png", dpi=300, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        logger.error(f"Error plotting blanket dynamics: {str(e)}")

def plot_blanket_information(info_results: Dict,
                           output_dir: Path,
                           node: int) -> None:
    """Plot information analysis of a Markov blanket."""
    try:
        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Extract MI data with validation
        pairwise_scores = info_results.get('pairwise_mi', {})
        temporal_data = info_results.get('temporal_mi', {})
        has_valid_values = info_results.get('valid_values', False)
        
        if not has_valid_values:
            logger.debug(f"Node {node}: No valid MI scores found")
            return
            
        # Collect valid MI scores
        mi_scores = [score for score in pairwise_scores.values() 
                    if isinstance(score, (int, float)) and score > 0]
                
        if mi_scores:
            # 1. MI Distribution
            plt.figure(figsize=(10, 6))
            sns.histplot(mi_scores, bins='auto', kde=True)
            mean_mi = info_results.get('mean_mi', 0)
            plt.axvline(mean_mi, color='red', linestyle='--',
                       label=f'Mean MI: {mean_mi:.3f}')
            plt.title(f'Distribution of Pairwise MI (Node {node})')
            plt.xlabel('Mutual Information')
            plt.ylabel('Count')
            plt.legend()
            plt.savefig(output_dir / f"mi_dist_node_{node}.png", dpi=300, bbox_inches='tight')
            plt.close()
            
            # 2. Temporal MI Evolution
            if temporal_data and len(temporal_data.get('time', [])) > 0:
                plt.figure(figsize=(12, 6))
                times = temporal_data['time']
                means = temporal_data['mean']
                stds = temporal_data.get('std', [0] * len(means))
                
                plt.plot(times, means, label='Mean MI', color='blue', linewidth=2)
                plt.fill_between(times,
                               np.array(means) - np.array(stds),
                               np.array(means) + np.array(stds),
                               alpha=0.2, color='blue',
                               label='±1 std')
                
                plt.title(f'Temporal Evolution of MI (Node {node})')
                plt.xlabel('Time Step')
                plt.ylabel('Mutual Information')
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.savefig(output_dir / f"temporal_mi_node_{node}.png", dpi=300, bbox_inches='tight')
                plt.close()
                
            # Save numerical results
            results_file = output_dir / f"information_metrics_node_{node}.json"
            with open(results_file, 'w') as f:
                json.dump(convert_to_serializable(info_results), f, indent=2)
                
    except Exception as e:
        logger.error(f"Error plotting blanket information for node {node}: {str(e)}")

def generate_blanket_summary(results: Dict, output_dir: Path, node: int) -> None:
    """Generate comprehensive summary visualizations for a node's blanket."""
    try:
        fig = plt.figure(figsize=(20, 15))
        gs = gridspec.GridSpec(3, 2)

        # 1. Structure Metrics
        ax1 = fig.add_subplot(gs[0, 0])
        structure_df = pd.DataFrame({
            'Metric': ['Size', 'Density', 'Efficiency', 'Modularity', 'Centrality'],
            'Value': [
                results['structure'].get('size', 0),
                results['structure'].get('density', 0),
                results['structure'].get('efficiency', 0),
                results['structure'].get('modularity', 0),
                results['structure'].get('node_centrality', 0)
            ]
        })
        sns.barplot(data=structure_df, x='Value', y='Metric', ax=ax1)
        ax1.set_title('Structural Metrics')

        # 2. Dynamics Metrics
        ax2 = fig.add_subplot(gs[0, 1])
        dynamics_df = pd.DataFrame({
            'Metric': ['Variance', 'Synchronization', 'Stability'],
            'Value': [
                results['dynamics'].get('variance', 0),
                results['dynamics'].get('synchronization', 0),
                results['dynamics'].get('stability', 0)
            ]
        })
        sns.barplot(data=dynamics_df, x='Value', y='Metric', ax=ax2)
        ax2.set_title('Dynamic Metrics')

        # 3. Temporal Evolution
        ax3 = fig.add_subplot(gs[1, :])
        temporal_metrics = results['dynamics'].get('temporal_evolution', {}).get('temporal_metrics', [])
        
        if temporal_metrics:
            times = [m['time'] for m in temporal_metrics]
            sync_values = [m['synchronization'] for m in temporal_metrics]
            node_var = [m['node_variance'] for m in temporal_metrics]
            blanket_var = [m['blanket_variance'] for m in temporal_metrics]
            
            ax3.plot(times, sync_values, label='Synchronization', color='blue')
            ax3.plot(times, node_var, label='Node Variance', color='red')
            ax3.plot(times, blanket_var, label='Blanket Variance', color='green')
            
        ax3.set_title('Temporal Evolution')
        ax3.set_xlabel('Time')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 4. Information Flow Summary
        ax4 = fig.add_subplot(gs[2, 0])
        info_df = pd.DataFrame({
            'Metric': ['Mean MI', 'Forward TE', 'Backward TE', 'TE Ratio'],
            'Value': [
                results['information'].get('mutual_information', {}).get('mean_mi', 0),
                results['information'].get('transfer_entropy', {}).get('forward_te', 0),
                results['information'].get('transfer_entropy', {}).get('backward_te', 0),
                results['information'].get('transfer_entropy', {}).get('te_ratio', 0)
            ]
        })
        sns.barplot(data=info_df, x='Value', y='Metric', ax=ax4)
        ax4.set_title('Information Flow Metrics')

        # 5. MI Evolution
        ax5 = fig.add_subplot(gs[2, 1])
        mi_values = results['information'].get('information_flow', {}).get('temporal_evolution', {}).get('mi_values', [])
        if mi_values:
            ax5.plot(mi_values, color='purple')
        ax5.set_title('MI Evolution')
        ax5.set_xlabel('Time Window')
        ax5.set_ylabel('Mutual Information')
        ax5.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_dir / f"blanket_summary_node_{node}.png", 
                   dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Generated summary visualization for node {node}")

    except Exception as e:
        logger.error(f"Error generating blanket summary: {str(e)}")
        logger.error(f"Results structure: {results}")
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

def plot_global_structure(graph_matrix: np.ndarray, 
                         blankets: Dict[int, List[int]], 
                         output_dir: Path) -> None:
    """Plot global structural analysis of all Markov blankets."""
    try:
        # 1. Overall Network Structure with Blankets
        plt.figure(figsize=(15, 15))
        G = nx.from_numpy_array(graph_matrix)
        pos = nx.spring_layout(G)
        
        # Draw base network
        nx.draw_networkx_edges(G, pos, alpha=0.1)
        
        # Draw each blanket with different colors
        colors = plt.cm.tab20(np.linspace(0, 1, len(blankets)))
        for idx, (node, blanket) in enumerate(blankets.items()):
            # Draw blanket nodes
            nx.draw_networkx_nodes(G, pos,
                                 nodelist=blanket,
                                 node_color=[colors[idx]],
                                 node_size=300,
                                 alpha=0.6,
                                 label=f'Blanket {node}')
            # Draw central node
            nx.draw_networkx_nodes(G, pos,
                                 nodelist=[node],
                                 node_color=[colors[idx]],
                                 node_size=500,
                                 node_shape='s')
        
        plt.title('Global Markov Blanket Structure')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.savefig(output_dir / "global_structure.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Blanket Size Distribution
        plt.figure(figsize=(10, 6))
        blanket_sizes = [len(b) for b in blankets.values()]
        sns.histplot(blanket_sizes, bins='auto')
        plt.axvline(np.mean(blanket_sizes), color='red', linestyle='--',
                   label=f'Mean Size: {np.mean(blanket_sizes):.2f}')
        plt.title('Distribution of Markov Blanket Sizes')
        plt.xlabel('Blanket Size')
        plt.ylabel('Count')
        plt.legend()
        plt.savefig(output_dir / "blanket_size_distribution.png", dpi=300, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        logger.error(f"Error plotting global structure: {str(e)}")

def plot_global_dynamics(node_values: np.ndarray,
                        blankets: Dict[int, List[int]],
                        output_dir: Path) -> None:
    """Plot global dynamics analysis."""
    try:
        # 1. Global State Evolution
        plt.figure(figsize=(15, 8))
        
        # Plot individual node trajectories with low alpha
        for i in range(node_values.shape[1]):
            plt.plot(node_values[:, i], alpha=0.2, color='gray')
            
        # Plot mean and std of network state
        mean_state = np.mean(node_values, axis=1)
        std_state = np.std(node_values, axis=1)
        plt.plot(mean_state, color='blue', linewidth=2, label='Network Mean')
        plt.fill_between(range(len(mean_state)),
                        mean_state - std_state,
                        mean_state + std_state,
                        alpha=0.3, color='blue', label='±1 std')
        
        plt.title('Global Network State Evolution')
        plt.xlabel('Time Step')
        plt.ylabel('State')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(output_dir / "global_state_evolution.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Blanket-wise State Distribution
        plt.figure(figsize=(12, 6))
        blanket_means = []
        for node, blanket in blankets.items():
            blanket_mean = np.mean(node_values[:, blanket], axis=1)
            blanket_means.append(blanket_mean)
        
        plt.boxplot(blanket_means, labels=[f'B{i}' for i in range(len(blankets))])
        plt.title('Distribution of Blanket States')
        plt.xlabel('Blanket ID')
        plt.ylabel('State')
        plt.savefig(output_dir / "blanket_state_distribution.png", dpi=300, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        logger.error(f"Error plotting global dynamics: {str(e)}")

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

def plot_blanket_information_flow(node_values: np.ndarray,
                                node: int,
                                blanket: List[int],
                                output_dir: Path) -> None:
    """Plot comprehensive information flow analysis for a blanket."""
    try:
        # Ensure output directory exists
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create figure with multiple subplots
        fig = plt.figure(figsize=(20, 15))
        gs = gridspec.GridSpec(3, 2)

        # 1. Internal vs External Information Flow
        ax1 = fig.add_subplot(gs[0, 0])
        internal_flow = calculate_internal_flow(node_values[:, blanket])
        external_flow = calculate_external_flow(node_values[:, [node]], 
                                             node_values[:, blanket])
        
        if len(internal_flow) > 0 and len(external_flow) > 0:
            times = range(len(internal_flow))
            ax1.plot(times, internal_flow, label='Internal Flow', color='blue')
            ax1.plot(times, external_flow, label='External Flow', color='red')
            ax1.set_title('Information Flow Comparison')
            ax1.set_xlabel('Time')
            ax1.set_ylabel('Information Flow')
            ax1.legend()
            ax1.grid(True, alpha=0.3)

        # 2. Blanket Synchronization Matrix
        ax2 = fig.add_subplot(gs[0, 1])
        if len(blanket) > 1:  # Only create heatmap if we have multiple nodes
            sync_matrix = np.corrcoef(node_values[:, blanket].T)
            sns.heatmap(sync_matrix, ax=ax2, cmap='coolwarm', center=0,
                       vmin=-1, vmax=1)
            ax2.set_title('Blanket Synchronization Matrix')

        # 3. Node-Blanket Relationship
        ax3 = fig.add_subplot(gs[1, :])
        node_data = node_values[:, node]
        if len(blanket) > 0:
            blanket_mean = np.mean(node_values[:, blanket], axis=1)
            blanket_std = np.std(node_values[:, blanket], axis=1)
            
            ax3.plot(node_data, label='Node', color='red', linewidth=2)
            ax3.plot(blanket_mean, label='Blanket Mean', color='blue', linewidth=2)
            ax3.fill_between(range(len(blanket_mean)),
                            blanket_mean - blanket_std,
                            blanket_mean + blanket_std,
                            color='blue', alpha=0.2)
            ax3.set_title('Node-Blanket Dynamics')
            ax3.set_xlabel('Time')
            ax3.set_ylabel('State')
            ax3.legend()
            ax3.grid(True, alpha=0.3)

        # 4. Information Flow Network
        ax4 = fig.add_subplot(gs[2, :])
        if len(blanket) > 0:
            # Create network
            G = nx.Graph()
            G.add_node(node, node_type='target')
            for b in blanket:
                G.add_node(b, node_type='blanket')
                G.add_edge(node, b)

            # Calculate edge weights based on MI
            edge_weights = []
            for b in blanket:
                pair_data = np.column_stack([node_values[:, node], 
                                           node_values[:, b]])
                mi = calculate_mi_timeseries(pair_data)
                if isinstance(mi, np.ndarray):
                    weight = float(np.mean(mi))
                else:
                    weight = float(mi)
                edge_weights.append(weight)

            # Normalize weights for visualization
            max_weight = max(edge_weights) if edge_weights else 1.0
            edge_weights = [w/max_weight for w in edge_weights]

            # Calculate layout
            pos = nx.spring_layout(G, k=2.0, iterations=50)
            
            # Draw edges with weights
            nx.draw_networkx_edges(G, pos, ax=ax4,
                                 width=[w*3 for w in edge_weights], 
                                 alpha=0.6,
                                 edge_color='gray')
            
            # Draw nodes with different colors and sizes
            node_colors = ['red' if n == node else 'lightblue' for n in G.nodes()]
            node_sizes = [1000 if n == node else 700 for n in G.nodes()]
            
            nx.draw_networkx_nodes(G, pos, ax=ax4,
                                 node_color=node_colors,
                                 node_size=node_sizes)
            
            # Add labels with better formatting
            labels = {n: f'Node {n}' for n in G.nodes()}
            nx.draw_networkx_labels(G, pos, ax=ax4,
                                  labels=labels,
                                  font_size=10,
                                  font_weight='bold')
            
            # Add edge weight labels
            edge_labels = {(node, b): f'{w:.2f}' 
                          for b, w in zip(blanket, edge_weights)}
            nx.draw_networkx_edge_labels(G, pos,
                                       edge_labels=edge_labels,
                                       font_size=8)
            
            ax4.set_title('Information Flow Network')

        plt.tight_layout()
        plt.savefig(output_dir / f"information_flow_node_{node}.png", 
                   dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Saved information flow visualization to {output_dir / f'information_flow_node_{node}.png'}")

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

def calculate_internal_flow(blanket_values: np.ndarray) -> np.ndarray:
    """Calculate internal information flow within blanket."""
    try:
        n_nodes = blanket_values.shape[1]
        if n_nodes <= 1:
            return np.zeros(len(blanket_values))
            
        # Calculate mean pairwise MI over time
        window_size = min(20, len(blanket_values) // 10)
        flow = np.zeros(len(blanket_values))
        
        for t in range(window_size, len(blanket_values)):
            window = blanket_values[t-window_size:t]
            pairwise_mi = []
            
            for i in range(n_nodes):
                for j in range(i+1, n_nodes):
                    pair_data = np.column_stack([window[:, i], window[:, j]])
                    mi = calculate_mi_timeseries(pair_data)
                    if isinstance(mi, np.ndarray):
                        pairwise_mi.append(np.mean(mi))
                    else:
                        pairwise_mi.append(mi)
                        
            flow[t] = np.mean(pairwise_mi) if pairwise_mi else 0.0
            
        return flow
        
    except Exception as e:
        logger.error(f"Error calculating internal flow: {str(e)}")
        return np.array([])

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
            blanket_window = np.mean(blanket_values[t-window_size:t], axis=1)
            
            pair_data = np.column_stack([node_window, blanket_window])
            mi = calculate_mi_timeseries(pair_data)
            
            flow[t] = np.mean(mi) if isinstance(mi, np.ndarray) else mi
            
        return flow
        
    except Exception as e:
        logger.error(f"Error calculating external flow: {str(e)}")
        return np.array([])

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