"""
Visualization Module for Selectability Analysis

This module provides visualization tools for analyzing and displaying selectability patterns
in complex networks. It includes functions for plotting:

1. Network-Level Selectability:
   - Global selectability evolution
   - Optimal vs actual trajectories
   - Steady-state distributions

2. Node-Level Patterns:
   - Individual node selectability
   - Blanket-specific patterns
   - Temporal evolution

3. Multi-scale Analysis:
   - Hierarchical organization
   - Scale-dependent patterns
   - Cross-scale interactions

4. Comparative Visualizations:
   - Node-to-network comparisons
   - Blanket-to-external contrasts
   - Temporal correlations
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging
import traceback
from typing import Dict, Optional
import networkx as nx
import pandas as pd
from matplotlib import gridspec

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SelectabilityVisualizer:
    """
    Handles visualization of selectability analysis results.
    
    Attributes:
        output_dir: Directory for saving visualizations
        dpi: Resolution for saved figures
        style: Visual style settings
    """
    
    def __init__(self, output_dir: Path, dpi: int = 300):
        """Initialize visualizer with output settings."""
        self.output_dir = output_dir
        self.dpi = dpi
        self.style = {
            'figsize': (12, 8),
            'cmap': 'viridis',
            'alpha': 0.7,
            'grid_alpha': 0.3
        }
        
    def plot_network_selectability(self, results: Dict, node: int) -> None:
        """
        Plot comprehensive network-level selectability analysis.
        
        Visualizes:
        1. Global Selectability Evolution
        2. Network Efficiency Analysis
        3. Network Structure Metrics
        4. Component Analysis
        5. Temporal Evolution Components
        """
        try:
            if 'network' in results:
                # Extract network metrics directly from results
                network_metrics = {
                    'Density': results['network'].get('density', 0.0),
                    'Modularity': results['network'].get('modularity', 0.0),
                    'Hierarchy': results['network'].get('hierarchy', 0.0),
                    'Clustering': results['network'].get('avg_clustering', 0.0),
                    'Path Length': results['network'].get('avg_path_length', 0.0)
                }
                
                # Extract component data
                n_components = results['network'].get('n_components', 1)
                largest_component = results['network'].get('largest_component_size', 0.0)
                
                # Extract selectability data
                net_sel = results['network'].get('network_selectability', {})
                
                # Create figure with subplots
                fig = plt.figure(figsize=(15, 12))
                gs = gridspec.GridSpec(3, 2, figure=fig)
                
                # 1. Global Selectability Evolution (top left)
                ax1 = fig.add_subplot(gs[0, 0])
                time_series = np.array(net_sel.get('time_series', []))
                optimal = np.array(net_sel.get('optimal', []))
                time_steps = np.arange(len(time_series))
                
                ax1.plot(time_steps, time_series, label='Network', alpha=self.style['alpha'])
                ax1.plot(time_steps, optimal, label='Optimal', alpha=self.style['alpha'],
                        linestyle='--')
                ax1.set_title('Network Selectability Evolution')
                ax1.set_xlabel('Time Step')
                ax1.set_ylabel('Selectability')
                ax1.grid(True, alpha=self.style['grid_alpha'])
                ax1.legend()
                
                # Add global statistics
                global_stats = (
                    f"Mean: {net_sel.get('mean', 0):.3f}\n"
                    f"Max: {net_sel.get('max_achieved', 0):.3f}\n"
                    f"Theoretical Max: {net_sel.get('theoretical_max', 0):.3f}"
                )
                ax1.text(0.95, 0.95, global_stats,
                        transform=ax1.transAxes,
                        verticalalignment='top',
                        horizontalalignment='right',
                        bbox=dict(facecolor='white', alpha=0.8))
                
                # 2. Network Efficiency Analysis (top right)
                ax2 = fig.add_subplot(gs[0, 1])
                efficiency = time_series / (optimal + 1e-10)
                ax2.plot(time_steps, efficiency, color='green', alpha=0.7)
                ax2.set_title('Network Efficiency Ratio')
                ax2.set_xlabel('Time Step')
                ax2.set_ylabel('Efficiency (Actual/Optimal)')
                ax2.grid(True, alpha=self.style['grid_alpha'])
                
                # Add efficiency metrics
                eff_stats = (
                    f"Mean Efficiency: {np.mean(efficiency):.3f}\n"
                    f"Final Efficiency: {efficiency[-1]:.3f}\n"
                    f"Stability: {net_sel.get('variance', 0):.3f}"
                )
                ax2.text(0.95, 0.95, eff_stats,
                        transform=ax2.transAxes,
                        verticalalignment='top',
                        horizontalalignment='right',
                        bbox=dict(facecolor='white', alpha=0.8))
                
                # 3. Network Structure Metrics (middle left)
                ax3 = fig.add_subplot(gs[1, 0])
                metrics_values = list(network_metrics.values())
                x_pos = np.arange(len(metrics_values))
                colors = ['#2ecc71', '#3498db', '#e74c3c', '#f1c40f', '#9b59b6']
                
                bars = ax3.bar(x_pos, metrics_values, alpha=0.7, color=colors)
                ax3.set_xticks(x_pos)
                ax3.set_xticklabels(network_metrics.keys(), rotation=45, ha='right')
                ax3.set_title('Network Structure Metrics')
                ax3.set_ylabel('Value')
                
                # Add value labels on bars
                for bar in bars:
                    height = bar.get_height()
                    ax3.text(bar.get_x() + bar.get_width()/2., height,
                            f'{height:.3f}',
                            ha='center', va='bottom')
                
                # Add interpretation text
                metrics_text = (
                    "Density: Network connectivity\n"
                    "Modularity: Community structure\n"
                    "Hierarchy: Organizational levels\n"
                    "Clustering: Local grouping\n"
                    "Path Length: Avg. node distance"
                )
                ax3.text(1.02, 0.5, metrics_text,
                        transform=ax3.transAxes,
                        verticalalignment='center',
                        horizontalalignment='left',
                        bbox=dict(facecolor='white', alpha=0.8))
                
                # 4. Component Analysis (middle right)
                ax4 = fig.add_subplot(gs[1, 1])
                
                if n_components > 1:
                    sizes = [largest_component, 1 - largest_component]
                    labels = [f'Largest\nComponent\n{sizes[0]*100:.1f}%', 
                             f'Other\nComponents\n{sizes[1]*100:.1f}%']
                    colors = ['#3498db', '#e74c3c']
                    
                    wedges, texts, autotexts = ax4.pie(sizes, labels=labels,
                                                      colors=colors,
                                                      autopct='%1.1f%%',
                                                      pctdistance=0.85)
                    plt.setp(autotexts, weight='bold')
                    plt.setp(texts, size=8)
                    
                    # Add component statistics
                    comp_stats = (
                        f"Number of Components: {n_components}\n"
                        f"Largest Component: {largest_component*100:.1f}%\n"
                        "Network State: "
                        f"{'Fragmented' if n_components > 1 else 'Connected'}"
                    )
                    ax4.text(1.2, 0.5, comp_stats,
                            transform=ax4.transAxes,
                            verticalalignment='center',
                            horizontalalignment='left',
                            bbox=dict(facecolor='white', alpha=0.8))
                else:
                    ax4.text(0.5, 0.5, "Single Connected\nComponent",
                            ha='center', va='center',
                            bbox=dict(facecolor='lightgreen', alpha=0.1))
                
                ax4.set_title('Network Component Analysis')
                
                # 5. Temporal Evolution Summary (bottom)
                ax5 = fig.add_subplot(gs[2, :])
                
                # Calculate stability and adaptability
                window = min(20, len(time_series) // 4)
                stability = np.array([np.std(time_series[max(0, i-window):min(len(time_series), i+window)])
                                    for i in range(len(time_series))])
                adaptability = np.abs(np.diff(time_series, prepend=time_series[0]))
                
                # Plot temporal components
                ax5.plot(time_steps, stability, label='Network Stability', alpha=0.7)
                ax5.plot(time_steps, adaptability, label='Network Adaptability', alpha=0.7)
                ax5.set_title('Network Temporal Evolution')
                ax5.set_xlabel('Time Step')
                ax5.set_ylabel('Component Magnitude')
                ax5.grid(True, alpha=self.style['grid_alpha'])
                ax5.legend()
                
                # Add temporal evolution summary
                temporal_stats = (
                    f"Mean Stability: {np.mean(stability):.3f}\n"
                    f"Mean Adaptability: {np.mean(adaptability):.3f}\n"
                    "Balance indicates\nrobust network dynamics"
                )
                ax5.text(0.95, 0.95, temporal_stats,
                        transform=ax5.transAxes,
                        verticalalignment='top',
                        horizontalalignment='right',
                        bbox=dict(facecolor='white', alpha=0.8))
                
                plt.tight_layout()
                save_path = self.output_dir / 'network' / 'network_selectability.png'
                plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
                plt.close()
                logger.info(f"Generated comprehensive network selectability plot: {save_path}")
            else:
                logger.warning("No network selectability data found in results")
                
        except Exception as e:
            logger.error(f"Error plotting network selectability: {str(e)}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            plt.close()
                
    def plot_node_selectability(self, results: Dict, node: int) -> None:
        """Plot node-specific selectability patterns."""
        try:
            if 'nodes' in results:
                node_data = results['nodes'].get(str(node), {})
                if 'selectability' in node_data:
                    plt.figure(figsize=self.style['figsize'])
                    sel_data = node_data['selectability']
                    
                    time_series = sel_data.get('time_series', [])
                    optimal = sel_data.get('optimal', [])
                    
                    plt.plot(time_series, label='Actual', alpha=self.style['alpha'])
                    plt.plot(optimal, label='Optimal', alpha=self.style['alpha'],
                            linestyle='--')
                    
                    plt.title(f'Node {node} Selectability')
                    plt.xlabel('Time Step')
                    plt.ylabel('Selectability')
                    plt.legend()
                    plt.grid(True, alpha=self.style['grid_alpha'])
                    
                    save_path = self.output_dir / 'nodes' / f'node_{node}_selectability.png'
                    plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
                    plt.close()
                    logger.info(f"Generated node selectability plot: {save_path}")
                else:
                    logger.warning(f"No selectability data found for node {node}")
            else:
                logger.warning("No node data found in results")
                
        except Exception as e:
            logger.error(f"Error plotting node selectability: {str(e)}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            plt.close()
                    
    def plot_temporal_evolution(self, results: Dict, node: int) -> None:
        """
        Plot temporal evolution of selectability metrics and dynamic components.
        
        Visualizes:
        1. Free Energy Component
        2. Complexity Component
        3. Stability Analysis
        4. Exploration Dynamics
        5. Effective Potential
        
        Args:
            results: Analysis results dictionary
            node: Target node index
        """
        try:
            if 'nodes' in results and str(node) in results['nodes']:
                node_data = results['nodes'][str(node)]
                if 'derivatives' in node_data:
                    deriv_data = node_data['derivatives']
                    
                    if 'components' not in deriv_data:
                        logger.warning("No component data found in derivatives")
                        return
                        
                    # Create figure with subplots
                    fig = plt.figure(figsize=(15, 12))
                    gs = gridspec.GridSpec(3, 2, figure=fig)
                    
                    # 1. Free Energy Component (top left)
                    ax1 = fig.add_subplot(gs[0, 0])
                    fe_data = deriv_data['components']['free_energy']
                    ax1.plot(fe_data['raw'], label='Raw', alpha=0.5)
                    ax1.plot(fe_data['weighted'], label='Weighted', alpha=0.8)
                    ax1.set_title('Free Energy Component')
                    ax1.set_xlabel('Time Step')
                    ax1.set_ylabel('dS/dF')
                    ax1.grid(True, alpha=self.style['grid_alpha'])
                    ax1.legend()
                    
                    # Add statistics annotation
                    stats_text = f"Mean: {fe_data['mean']:.3f}\nStd: {fe_data['std']:.3f}"
                    ax1.text(0.95, 0.95, stats_text,
                            transform=ax1.transAxes,
                            verticalalignment='top',
                            horizontalalignment='right',
                            bbox=dict(facecolor='white', alpha=0.8))
                    
                    # 2. Complexity Component (top right)
                    ax2 = fig.add_subplot(gs[0, 1])
                    c_data = deriv_data['components']['complexity']
                    ax2.plot(c_data['raw'], label='Raw', alpha=0.5)
                    ax2.plot(c_data['weighted'], label='Weighted', alpha=0.8)
                    ax2.set_title('Complexity Component')
                    ax2.set_xlabel('Time Step')
                    ax2.set_ylabel('dS/dC')
                    ax2.grid(True, alpha=self.style['grid_alpha'])
                    ax2.legend()
                    
                    # Add complexity value annotation
                    c_text = f"C = {c_data['value']:.3f}\nMean: {c_data['mean']:.3f}"
                    ax2.text(0.95, 0.95, c_text,
                            transform=ax2.transAxes,
                            verticalalignment='top',
                            horizontalalignment='right',
                            bbox=dict(facecolor='white', alpha=0.8))
                    
                    # 3. Stability Analysis (middle left)
                    ax3 = fig.add_subplot(gs[1, 0])
                    s_data = deriv_data['components']['stability']
                    ax3.plot(s_data['values'], label='Stability', color='green', alpha=0.8)
                    ax3.set_title('Local Stability')
                    ax3.set_xlabel('Time Step')
                    ax3.set_ylabel('Stability')
                    ax3.grid(True, alpha=self.style['grid_alpha'])
                    
                    # Add stability metrics
                    s_text = (f"Mean: {s_data['mean']:.3f}\n"
                             f"Temporal Corr: {s_data['temporal']:.3f}")
                    ax3.text(0.95, 0.95, s_text,
                            transform=ax3.transAxes,
                            verticalalignment='top',
                            horizontalalignment='right',
                            bbox=dict(facecolor='white', alpha=0.8))
                    
                    # 4. Exploration Dynamics (middle right)
                    ax4 = fig.add_subplot(gs[1, 1])
                    e_data = deriv_data['components']['exploration']
                    
                    # Plot noise scale in log scale
                    ax4.semilogy(e_data['noise_scale'], label='Noise Scale', color='purple', alpha=0.8)
                    ax4.set_title('Exploration Dynamics (Log Scale)')
                    ax4.set_xlabel('Time Step')
                    ax4.set_ylabel('Adaptive Noise Scale (log)')
                    ax4.grid(True, alpha=self.style['grid_alpha'])
                    
                    # Add exploration metrics and explanation
                    e_text = (
                        f"Mean: {e_data['mean']:.2e}\n"  # Scientific notation
                        f"Diffusion: {e_data['diffusion']:.2e}\n"
                        "Smaller values indicate\n"
                        "exploitation phase"
                    )
                    ax4.text(0.95, 0.95, e_text,
                            transform=ax4.transAxes,
                            verticalalignment='top',
                            horizontalalignment='right',
                            bbox=dict(facecolor='white', alpha=0.8))
                    
                    # 5. Effective Potential and Optimal Selectability (bottom)
                    ax5 = fig.add_subplot(gs[2, :])
                    temporal = deriv_data['temporal_evolution']
                    
                    # Plot both potential and optimal trajectory
                    ax5.plot(temporal['time_steps'], temporal['potential'],
                            label='Effective Potential', color='red', alpha=0.8)
                    
                    # Add optimal selectability explanation
                    stats = deriv_data['statistics']
                    stats_text = (
                        f"Initial S_max: {stats['S_max']:.3f}\n"
                        "Decline indicates transition\n"
                        "from exploration to exploitation\n"
                        f"Final potential: {temporal['potential'][-1]:.3f}"
                    )
                    ax5.text(0.95, 0.95, stats_text,
                            transform=ax5.transAxes,
                            verticalalignment='top',
                            horizontalalignment='right',
                            bbox=dict(facecolor='white', alpha=0.8))
                    
                    ax5.set_title('Effective Potential Landscape & Optimal Trajectory')
                    ax5.set_xlabel('Time Step')
                    ax5.set_ylabel('U(S)')
                    ax5.grid(True, alpha=self.style['grid_alpha'])
                    ax5.legend()
                    
                    plt.tight_layout()
                    save_path = self.output_dir / 'temporal' / f'node_{node}_derivatives.png'
                    plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
                    plt.close()
                    logger.info(f"Generated derivatives plot: {save_path}")
                else:
                    logger.warning(f"No derivatives data found for node {node}")
            else:
                logger.warning(f"No data found for node {node}")
                
        except Exception as e:
            logger.error(f"Error plotting temporal evolution: {str(e)}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            plt.close()
                    
    def plot_blanket_selectability(self, results: Dict, node: int) -> None:
        """Plot Markov blanket selectability patterns with comprehensive analysis."""
        try:
            if 'nodes' in results and str(node) in results['nodes']:
                node_data = results['nodes'][str(node)]
                if node_data.get('blanket_selectability') == {}:
                    logger.info(f"Node {node} has no blanket; skipping its blanket plot")
                elif 'blanket_selectability' in node_data:
                    # Create figure with subplots
                    fig = plt.figure(figsize=(15, 12))
                    gs = gridspec.GridSpec(3, 2, figure=fig)
                    
                    blanket_data = node_data['blanket_selectability']
                    time_series = blanket_data.get('time_series', [])
                    optimal = blanket_data.get('optimal', [])
                    time_steps = np.arange(len(time_series))
                    
                    # 1. Main Selectability Plot (top left)
                    ax1 = fig.add_subplot(gs[0, 0])
                    ax1.plot(time_steps, time_series, label='Actual', alpha=self.style['alpha'])
                    ax1.plot(time_steps, optimal, label='Optimal', alpha=self.style['alpha'],
                            linestyle='--')
                    ax1.set_title(f'Node {node} Blanket Selectability')
                    ax1.set_xlabel('Time Step')
                    ax1.set_ylabel('Selectability')
                    ax1.grid(True, alpha=self.style['grid_alpha'])
                    ax1.legend()
                    
                    # Add summary statistics
                    stats_text = (
                        f"Mean: {blanket_data.get('mean', 0):.3f}\n"
                        f"Max: {blanket_data.get('max_achieved', 0):.3f}\n"
                        f"Theoretical Max: {blanket_data.get('theoretical_max', 0):.3f}"
                    )
                    ax1.text(0.95, 0.95, stats_text,
                            transform=ax1.transAxes,
                            verticalalignment='top',
                            horizontalalignment='right',
                            bbox=dict(facecolor='white', alpha=0.8))
                    
                    # 2. Selectability Gap Analysis (top right)
                    ax2 = fig.add_subplot(gs[0, 1])
                    gap = np.array(optimal) - np.array(time_series)
                    ax2.plot(time_steps, gap, color='red', alpha=0.7)
                    ax2.fill_between(time_steps, gap, alpha=0.3, color='red')
                    ax2.set_title('Selectability Gap (Optimal - Actual)')
                    ax2.set_xlabel('Time Step')
                    ax2.set_ylabel('Gap')
                    ax2.grid(True, alpha=self.style['grid_alpha'])
                    
                    # Add gap analysis
                    gap_text = (
                        f"Mean Gap: {np.mean(gap):.3f}\n"
                        f"Max Gap: {np.max(gap):.3f}\n"
                        "Smaller gap indicates\nbetter optimization"
                    )
                    ax2.text(0.95, 0.95, gap_text,
                            transform=ax2.transAxes,
                            verticalalignment='top',
                            horizontalalignment='right',
                            bbox=dict(facecolor='white', alpha=0.8))
                    
                    # 3. Efficiency Ratio (middle left)
                    ax3 = fig.add_subplot(gs[1, 0])
                    efficiency = np.array(time_series) / (np.array(optimal) + 1e-10)
                    ax3.plot(time_steps, efficiency, color='green', alpha=0.7)
                    ax3.set_title('Selectability Efficiency (Actual/Optimal)')
                    ax3.set_xlabel('Time Step')
                    ax3.set_ylabel('Efficiency Ratio')
                    ax3.grid(True, alpha=self.style['grid_alpha'])
                    
                    # Add efficiency analysis
                    eff_text = (
                        f"Mean Efficiency: {np.mean(efficiency):.3f}\n"
                        f"Final Efficiency: {efficiency[-1]:.3f}\n"
                        "Ratio closer to 1.0\nindicates better performance"
                    )
                    ax3.text(0.95, 0.95, eff_text,
                            transform=ax3.transAxes,
                            verticalalignment='top',
                            horizontalalignment='right',
                            bbox=dict(facecolor='white', alpha=0.8))
                    
                    # 4. Phase Space (middle right)
                    ax4 = fig.add_subplot(gs[1, 1])
                    ax4.scatter(optimal[:-1], time_series[1:], alpha=0.5, 
                              c=time_steps[:-1], cmap='viridis')
                    ax4.plot([0, max(optimal)], [0, max(optimal)], 'r--', alpha=0.5)
                    ax4.set_title('Phase Space Analysis')
                    ax4.set_xlabel('Optimal Selectability (t)')
                    ax4.set_ylabel('Actual Selectability (t+1)')
                    ax4.grid(True, alpha=self.style['grid_alpha'])
                    
                    # Add phase space interpretation
                    phase_text = (
                        "Points above line:\nover-selective\n"
                        "Points below line:\nunder-selective\n"
                        "Color indicates time"
                    )
                    ax4.text(0.95, 0.05, phase_text,
                            transform=ax4.transAxes,
                            verticalalignment='bottom',
                            horizontalalignment='right',
                            bbox=dict(facecolor='white', alpha=0.8))
                    
                    # 5. Temporal Evolution Components (bottom)
                    ax5 = fig.add_subplot(gs[2, :])
                    
                    # Calculate components
                    window = min(20, len(time_series) // 4)
                    stability = np.array([np.std(time_series[max(0, i-window):min(len(time_series), i+window)])
                                        for i in range(len(time_series))])
                    adaptability = np.abs(np.diff(time_series, prepend=time_series[0]))
                    
                    # Plot components
                    ax5.plot(time_steps, stability, label='Stability', alpha=0.7)
                    ax5.plot(time_steps, adaptability, label='Adaptability', alpha=0.7)
                    ax5.set_title('Temporal Evolution Components')
                    ax5.set_xlabel('Time Step')
                    ax5.set_ylabel('Component Magnitude')
                    ax5.grid(True, alpha=self.style['grid_alpha'])
                    ax5.legend()
                    
                    # Add component interpretation
                    comp_text = (
                        "Stability: Local variance\n"
                        "Adaptability: Rate of change\n"
                        f"Stability Mean: {np.mean(stability):.3f}\n"
                        f"Adapt. Mean: {np.mean(adaptability):.3f}"
                    )
                    ax5.text(0.95, 0.95, comp_text,
                            transform=ax5.transAxes,
                            verticalalignment='top',
                            horizontalalignment='right',
                            bbox=dict(facecolor='white', alpha=0.8))
                    
                    plt.tight_layout()
                    save_path = self.output_dir / 'multi_scale' / f'node_{node}_blanket_selectability.png'
                    plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
                    plt.close()
                    logger.info(f"Generated enhanced blanket selectability plot: {save_path}")
                else:
                    logger.warning(f"No blanket selectability data found for node {node}")
            else:
                logger.warning(f"No data found for node {node}")
                
        except Exception as e:
            logger.error(f"Error plotting blanket selectability: {str(e)}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            plt.close()
                    
    def plot_steady_state(self, results: Dict, node: int) -> None:
        """Plot steady-state distribution of selectability."""
        try:
            if 'nodes' in results and str(node) in results['nodes']:
                node_data = results['nodes'][str(node)]
                if 'selectability' in node_data:
                    plt.figure(figsize=self.style['figsize'])
                    sel_data = node_data['selectability']
                    
                    if 'steady_state' in sel_data:
                        steady_state = sel_data['steady_state']
                        if isinstance(steady_state, dict):
                            # Extract distribution and bin edges
                            distribution = steady_state.get('distribution', [])
                            bin_edges = steady_state.get('bin_edges', [])
                            
                            if distribution and bin_edges:
                                # Plot histogram using bin edges
                                plt.bar(bin_edges[:-1], distribution, 
                                      width=np.diff(bin_edges),
                                      alpha=self.style['alpha'])
                                
                                # Add statistics annotation
                                stats = steady_state.get('statistics', {})
                                if stats:
                                    stats_text = (
                                        f"Mean Dev: {stats.get('mean_deviation', 0):.3f}\n"
                                        f"Std Dev: {stats.get('std_deviation', 0):.3f}\n"
                                        f"Stability: {stats.get('stability', 0):.3f}\n"
                                        f"Conv. Rate: {stats.get('convergence_rate', 0):.3f}"
                                    )
                                    plt.text(0.95, 0.95, stats_text,
                                           transform=plt.gca().transAxes,
                                           verticalalignment='top',
                                           horizontalalignment='right',
                                           bbox=dict(facecolor='white', alpha=0.8))
                                
                                plt.title(f'Node {node} Steady State Distribution')
                                plt.xlabel('Deviation from Optimal')
                                plt.ylabel('Probability Density')
                                plt.grid(True, alpha=self.style['grid_alpha'])
                                
                                save_path = self.output_dir / 'nodes' / f'node_{node}_steady_state.png'
                                plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
                                plt.close()
                                logger.info(f"Generated steady state distribution plot: {save_path}")
                            else:
                                logger.warning(f"No valid distribution data found for node {node}")
                        else:
                            logger.warning(f"Invalid steady state data format for node {node}")
                    else:
                        logger.warning(f"No steady state data found for node {node}")
                else:
                    logger.warning(f"No selectability data found for node {node}")
            else:
                logger.warning(f"No data found for node {node}")
                
        except Exception as e:
            logger.error(f"Error plotting steady state: {str(e)}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            plt.close()
                        
    def generate_all_visualizations(self, results: Dict, node: int) -> None:
        """Generate all selectability visualizations for a node."""
        try:
            # Create visualization directories
            for subdir in ['network', 'nodes', 'temporal', 'multi_scale']:
                (self.output_dir / subdir).mkdir(parents=True, exist_ok=True)
                logger.info(f"Created visualization directory: {self.output_dir / subdir}")
                
            # Generate all plots
            self.plot_network_selectability(results, node)
            self.plot_node_selectability(results, node)
            self.plot_temporal_evolution(results, node)
            self.plot_blanket_selectability(results, node)
            self.plot_steady_state(results, node)
            
            logger.info(f"Generated all selectability visualizations for node {node}")
            
        except Exception as e:
            logger.error(f"Error generating visualizations: {str(e)}")
            logger.error(f"Traceback: {traceback.format_exc()}")

def plot_selectability_analysis(results: Dict, 
                              output_dir: Path,
                              node: int,
                              dpi: int = 300) -> None:
    """
    High-level function to generate all selectability visualizations.
    
    Args:
        results: Dictionary containing analysis results
        output_dir: Directory for saving visualizations
        node: Target node index
        dpi: Resolution for saved figures
    """
    try:
        visualizer = SelectabilityVisualizer(output_dir, dpi)
        visualizer.generate_all_visualizations(results, node)
    except Exception as e:
        logger.error(f"Error in selectability visualization: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}") 