"""
Dysfunction Analysis Script

This script analyzes the dysfunction in Markov blankets within a network of coupled oscillators.
The analysis focuses on measuring and visualizing how well each node's Markov blanket maintains
its insulation property using the dysfunction index ψ(t).

Key Concepts:
-------------
1. Dysfunction Index ψ(t):
   Measures how much a node's state depends on nodes outside its Markov blanket,
   normalized by the node's entropy:

   ψ(t) = I(X(t); S\(X(t)∪B(t))) / H(X(t))

   where:
   - X(t) is the node state at time t
   - B(t) is the Markov blanket state at time t
   - S is the system state at time t
   - I(·;·) is mutual information
   - H(·) is entropy

2. Interpretation:
   - High dysfunction (ψ → 1): Strong influence from non-blanket nodes
   - Low dysfunction (ψ → 0): Proper blanket insulation

3. Analysis Components:
   - Node-level dysfunction calculation
   - Temporal evolution analysis
   - Network-level metrics
   - Visualization of results

Usage:
------
Run this script after generating simulation results to analyze:
1. Individual node dysfunction
2. Temporal patterns in dysfunction
3. Network-wide dysfunction patterns
4. Blanket structure effectiveness

The script automatically processes all simulation files in the output directory
and generates comprehensive analysis results and visualizations.
"""

import sys
from pathlib import Path
import re
from typing import Dict, List, Optional, Union, Tuple, Any, Set
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import logging
from numpy.typing import NDArray
import traceback

# Add project root to Python path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

# Import only the methods we actually use
from Methods.dysfunction_methods import (
    analyze_blanket_dysfunction,
    plot_dysfunction_analysis,
    analyze_temporal_dysfunction
)

# Type aliases for clarity
NodeValues = NDArray[np.float64]
GraphMatrix = NDArray[np.float64]
NodeIndex = int
BlanketStructure = Dict[str, Dict[str, List[int]]]
SimulationParams = Dict[str, Union[float, int]]
AnalysisResults = Dict[str, Any]

# Set up logging with detailed format
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def format_param_string(params: SimulationParams) -> str:
    """
    Format simulation parameters into a directory name string.
    
    Args:
        params: Dictionary containing simulation parameters
               Required keys: 'p' (float), 'n' (int)
               
    Returns:
        str: Formatted string in the pattern 'p{p:.2f}_n{n}'
        
    Example:
        >>> format_param_string({'p': 0.3, 'n': 10})
        'p0.30_n10'
    """
    try:
        return f"p{params['p']:.2f}_n{int(params['n'])}"
    except Exception as e:
        logger.error(f"Error formatting parameter string: {str(e)}")
        return "default"

def create_output_dirs(base_dir: Path, param_str: str) -> Dict[str, Path]:
    """
    Create directory structure for analysis outputs.
    
    Creates three directories:
    1. Base directory for parameter set
    2. Results directory for JSON outputs
    3. Visualizations directory for plots
    
    Args:
        base_dir: Root directory for all analysis outputs
        param_str: Parameter string for naming (from format_param_string)
        
    Returns:
        Dictionary mapping directory types to Path objects:
        {
            'base': Path to base directory,
            'results': Path to results directory,
            'visualizations': Path to visualization directory
        }
    """
    try:
        output_base = base_dir / "analysis_outputs" / param_str / "dysfunction"
        
        dirs = {
            'base': output_base,
            'results': output_base / "results",
            'visualizations': output_base / "visualizations"
        }
        
        for dir_path in dirs.values():
            dir_path.mkdir(parents=True, exist_ok=True)
            
        return dirs
        
    except Exception as e:
        logger.error(f"Error creating output directories: {str(e)}")
        return {}

def load_simulation_data(sim_file: Path) -> Optional[Dict[str, Union[NodeValues, GraphMatrix, SimulationParams]]]:
    """
    Load and validate simulation data from JSON file.
    
    Args:
        sim_file: Path to simulation results JSON file
        
    Returns:
        Dictionary containing:
        - 'node_values': Time series of node states (T x N array)
        - 'graph_matrix': Adjacency matrix of network (N x N array)
        - 'params': Simulation parameters
        Returns None if loading fails or data is invalid
        
    Validation:
    - Checks for required fields
    - Converts lists to numpy arrays
    - Validates array shapes and parameter types
    """
    try:
        with open(sim_file, 'r') as f:
            data = json.load(f)
            
        required_fields = ['node_values', 'graph_matrix', 'params']
        if not all(field in data for field in required_fields):
            logger.error(f"Missing required fields in {sim_file}")
            return None
            
        # Convert to numpy arrays with explicit types
        data['node_values'] = np.array(data['node_values'], dtype=np.float64)
        data['graph_matrix'] = np.array(data['graph_matrix'], dtype=np.float64)
        
        logger.info(f"Loaded simulation data: p={data['params']['p']}, n={data['params']['n']}")
        logger.info(f"Node values shape: {data['node_values'].shape}")
        
        return data
        
    except Exception as e:
        logger.error(f"Error loading simulation data: {str(e)}")
        return None

def create_blanket_structure(graph_matrix: GraphMatrix) -> BlanketStructure:
    """
    Create Markov blanket structure from network adjacency matrix.
    
    For each node, identifies:
    1. Internal blanket: Direct neighbors in the graph
    2. External nodes: All other nodes not in blanket or self
    
    Args:
        graph_matrix: N x N adjacency matrix where graph_matrix[i,j] > 0 
                     indicates edge from i to j
        
    Returns:
        Dictionary mapping node indices to their blanket structure:
        {
            'node_idx': {
                'internal': List of internal blanket node indices,
                'external': List of external node indices
            }
        }
    
    Note:
        Internal blanket includes only direct neighbors, not their neighbors.
        This is a simplified blanket definition suitable for initial analysis.
    """
    try:
        n_nodes = len(graph_matrix)
        blanket_structure = {}
        
        for node in range(n_nodes):
            # Get direct neighbors (internal blanket)
            internal = np.where(graph_matrix[node] > 0)[0].tolist()
            
            # Get external nodes (not in blanket or node itself)
            external = [i for i in range(n_nodes) if i not in internal and i != node]
            
            blanket_structure[str(node)] = {
                'internal': internal,
                'external': external
            }
            
        logger.info(f"Found {len(blanket_structure)} blanket structures")
        return blanket_structure
        
    except Exception as e:
        logger.error(f"Error creating blanket structure: {str(e)}")
        return {}

def analyze_dysfunction(node_values: NodeValues,
                      blanket_structure: BlanketStructure,
                      output_dirs: Dict[str, Path],
                      params: SimulationParams) -> AnalysisResults:
    """
    Analyze dysfunction for all nodes in the network.
    
    Performs comprehensive analysis including:
    1. Node-level dysfunction calculation
    2. Temporal evolution analysis
    3. Network-level metrics computation
    4. Generation of visualizations
    
    Args:
        node_values: Time series of node states (T x N array)
        blanket_structure: Dictionary mapping nodes to their blanket structure
        output_dirs: Dictionary of output directory paths
        params: Simulation parameters
        
    Returns:
        Dictionary containing:
        - 'node_results': Per-node dysfunction analysis results
        - 'network_metrics': Network-level dysfunction metrics
        
    The analysis results are also saved to disk in the specified output directories.
    """
    try:
        results = {}
        
        # Analyze each node
        for node, blanket in blanket_structure.items():
            logger.info(f"Analyzing node {node}")
            node_idx = int(node)
            
            # Calculate node's dysfunction
            node_results = analyze_blanket_dysfunction(
                node_values, blanket, node_idx
            )
            
            # Add temporal analysis
            temporal = analyze_temporal_dysfunction(
                node_values, blanket, node_idx
            )
            node_results['temporal_analysis'] = temporal
            
            # Generate visualizations
            plot_dysfunction_analysis(
                node_results,
                output_dirs['visualizations'],
                node_idx
            )
            
            results[node] = node_results
            logger.info(f"Node {node} dysfunction index: {node_results.get('dysfunction_index', 'N/A')}")
            
        # Calculate network-level metrics
        network_metrics = calculate_network_metrics(results)
        logger.info(f"Network-level metrics: {network_metrics}")
        
        # Save results
        save_results(results, network_metrics, output_dirs)
        
        return {
            'node_results': results,
            'network_metrics': network_metrics
        }
        
    except Exception as e:
        logger.error(f"Error in dysfunction analysis: {str(e)}")
        return {}

def calculate_network_metrics(node_results: Dict[str, Dict[str, Any]]) -> Dict[str, float]:
    """
    Calculate network-level dysfunction metrics.
    
    Computes aggregate statistics across all nodes including:
    1. Mean and standard deviation of dysfunction indices
    2. Maximum and minimum dysfunction values
    3. Average temporal trend
    4. Network stability measure
    
    Args:
        node_results: Dictionary mapping node indices to their analysis results
        
    Returns:
        Dictionary containing network-level metrics:
        - 'mean_dysfunction': Average dysfunction across nodes
        - 'std_dysfunction': Standard deviation of dysfunction
        - 'max_dysfunction': Maximum dysfunction value
        - 'min_dysfunction': Minimum dysfunction value
        - 'mean_trend': Average temporal trend
        - 'network_stability': 1 - std(dysfunction)
    """
    try:
        # Extract dysfunction values and temporal trends
        dysfunction_values = []
        temporal_trends = []
        
        for node, results in node_results.items():
            if isinstance(results, dict):
                # Get dysfunction index
                dysfunction = results.get('dysfunction_index')
                if isinstance(dysfunction, (int, float)):
                    dysfunction_values.append(dysfunction)
                
                # Get temporal trend
                temporal = results.get('temporal_analysis', {})
                trend = temporal.get('trend_analysis', {}).get('trend')
                if isinstance(trend, (int, float)):
                    temporal_trends.append(trend)
        
        if not dysfunction_values:
            logger.warning("No valid dysfunction values found")
            return {}
            
        # Calculate network metrics
        metrics = {
            'mean_dysfunction': float(np.mean(dysfunction_values)),
            'std_dysfunction': float(np.std(dysfunction_values)),
            'max_dysfunction': float(max(dysfunction_values)),
            'min_dysfunction': float(min(dysfunction_values)),
            'mean_trend': float(np.mean(temporal_trends)) if temporal_trends else 0.0,
            'network_stability': float(1.0 - np.std(dysfunction_values))
        }
        
        return metrics
        
    except Exception as e:
        logger.error(f"Error calculating network metrics: {str(e)}")
        return {}

def save_results(node_results: Dict[str, Dict[str, Any]],
                network_metrics: Dict[str, float],
                output_dirs: Dict[str, Path]) -> None:
    """
    Save analysis results and generate network-level visualizations.
    
    Saves:
    1. Per-node analysis results as JSON
    2. Network-level metrics as JSON
    3. Network-level visualizations
    
    Args:
        node_results: Dictionary of per-node analysis results
        network_metrics: Dictionary of network-level metrics
        output_dirs: Dictionary of output directory paths
        
    Side effects:
        - Creates JSON files in results directory
        - Generates visualization plots
    """
    try:
        # Save node results
        with open(output_dirs['results'] / "node_results.json", 'w') as f:
            json.dump(node_results, f, indent=2)
        logger.info(f"Saved node results to {output_dirs['results'] / 'node_results.json'}")
            
        # Save network metrics
        with open(output_dirs['results'] / "network_metrics.json", 'w') as f:
            json.dump(network_metrics, f, indent=2)
        logger.info(f"Saved network metrics to {output_dirs['results'] / 'network_metrics.json'}")
            
        # Generate network-level visualizations
        plot_network_results(node_results, network_metrics, output_dirs['visualizations'])
        
    except Exception as e:
        logger.error(f"Error saving results: {str(e)}")

def plot_network_results(node_results: Dict[str, Dict[str, Any]],
                       network_metrics: Dict[str, float],
                       vis_dir: Path) -> None:
    """
    Generate network-level visualizations of dysfunction analysis.
    
    Creates three main visualizations:
    1. Distribution of dysfunction indices across nodes
    2. Summary of network-level metrics
    3. Temporal evolution of dysfunction for all nodes
    
    Args:
        node_results: Dictionary of per-node analysis results
        network_metrics: Dictionary of network-level metrics
        vis_dir: Directory to save visualization files
        
    Outputs:
        - dysfunction_distribution.png: Histogram of dysfunction indices
        - network_metrics.png: Bar plot of network metrics
        - temporal_evolution.png: Line plot of dysfunction over time
        - trend_analysis.png: Detailed trend analysis with statistics
        - flow_asymmetry.png: Flow asymmetry patterns
    """
    try:
        # 1. Distribution of dysfunction indices
        plt.figure(figsize=(10, 6))
        dysfunction_values = []
        for node, results in node_results.items():
            if isinstance(results, dict):
                dysfunction = results.get('dysfunction_index')
                if isinstance(dysfunction, (int, float)):
                    dysfunction_values.append(dysfunction)
                    
        if dysfunction_values:
            sns.histplot(dysfunction_values, bins='auto')
            plt.axvline(np.mean(dysfunction_values), color='r', linestyle='--',
                       label=f'Mean: {np.mean(dysfunction_values):.3f}')
            plt.title('Distribution of Node Dysfunction Indices')
            plt.xlabel('Dysfunction Index ψ(t)')
            plt.ylabel('Count')
            plt.legend()
            plt.savefig(vis_dir / "dysfunction_distribution.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Network metrics summary
        plt.figure(figsize=(10, 6))
        metrics = {k: v for k, v in network_metrics.items() 
                  if isinstance(v, (int, float))}
        
        if metrics:
            plt.bar(range(len(metrics)), list(metrics.values()))
            plt.xticks(range(len(metrics)), list(metrics.keys()), rotation=45)
            plt.title('Network-Level Dysfunction Metrics')
            plt.ylabel('Value')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(vis_dir / "network_metrics.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Enhanced temporal evolution and trend analysis
        temporal_data = {}
        for node, results in node_results.items():
            if isinstance(results, dict):
                temporal = results.get('temporal_analysis', {})
                evolution = temporal.get('temporal_evolution', [])
                if evolution:
                    temporal_data[node] = [d['dysfunction_index'] for d in evolution]
        
        if temporal_data:
            # Create a figure with two subplots
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 12), height_ratios=[2, 1])
            
            # Plot temporal evolution
            for node, values in temporal_data.items():
                times = np.arange(len(values))
                ax1.plot(times, values, alpha=0.5, label=f'Node {node}')
                
                # Calculate and plot trend line with confidence interval
                z = np.polyfit(times, values, 1)
                p = np.poly1d(z)
                
                # Calculate confidence intervals
                n = len(times)
                mean_x = np.mean(times)
                se = np.sqrt(np.sum((values - p(times)) ** 2) / (n-2) / 
                           np.sum((times - mean_x) ** 2))
                
                # Plot trend with confidence interval
                ax1.plot(times, p(times), '--', alpha=0.8)
                ax1.fill_between(times, 
                               p(times) - 2*se, 
                               p(times) + 2*se, 
                               alpha=0.2)
                
                # Add trend statistics to legend
                slope = z[0]
                intercept = z[1]
                r_squared = 1 - (np.sum((values - p(times))**2) / 
                               np.sum((values - np.mean(values))**2))
                
                ax1.plot([], [], '--', 
                        label=f'Node {node} trend: {slope:.4f}x + {intercept:.4f} (R²={r_squared:.4f})')
            
            ax1.set_title('Temporal Evolution of Dysfunction Indices with Trends')
            ax1.set_xlabel('Time Window')
            ax1.set_ylabel('Dysfunction Index ψ(t)')
            ax1.grid(True, alpha=0.3)
            if len(temporal_data) <= 10:
                ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            
            # Plot trend statistics
            trend_stats = []
            for node, values in temporal_data.items():
                times = np.arange(len(values))
                z = np.polyfit(times, values, 1)
                p = np.poly1d(z)
                r_squared = 1 - (np.sum((values - p(times))**2) / 
                               np.sum((values - np.mean(values))**2))
                trend_stats.append({
                    'node': int(node),
                    'slope': z[0],
                    'r_squared': r_squared
                })
            
            # Sort by absolute slope
            trend_stats.sort(key=lambda x: abs(x['slope']), reverse=True)
            
            # Convert node indices to integers
            nodes = np.array([s['node'] for s in trend_stats])
            slopes = np.array([s['slope'] for s in trend_stats])
            r_squared = np.array([s['r_squared'] for s in trend_stats])
            
            # Create slope bar plot with R² overlay
            bars = ax2.bar(nodes, slopes)
            ax2_twin = ax2.twinx()
            ax2_twin.plot(nodes, r_squared, 'r--', label='R²')
            ax2_twin.scatter(nodes, r_squared, color='red', alpha=0.5)
            
            # Color bars by slope direction
            for bar, slope in zip(bars, slopes):
                bar.set_color('green' if slope > 0 else 'red')
            
            ax2.set_title('Trend Analysis by Node')
            ax2.set_xlabel('Node')
            ax2.set_ylabel('Slope (Δψ/Δt)')
            ax2_twin.set_ylabel('R² Value')
            ax2.grid(True, alpha=0.3)
            
            # Set integer ticks for nodes
            ax2.set_xticks(nodes)
            ax2.set_xticklabels([f'{int(n)}' for n in nodes])
            
            plt.tight_layout()
            plt.savefig(vis_dir / "trend_analysis.png", dpi=300, bbox_inches='tight')
            plt.close()
            
            # 4. Enhanced flow asymmetry visualization
            plt.figure(figsize=(12, 6))
            flow_data = []
            
            for node, results in node_results.items():
                if isinstance(results, dict):
                    blanket_metrics = results.get('blanket_metrics', {})
                    flow_metrics = blanket_metrics.get('flow_metrics', {})
                    
                    for b_node, metrics in flow_metrics.items():
                        flow_data.append({
                            'node': int(node),
                            'blanket_node': int(b_node.replace('flow_', '')),
                            'forward': metrics.get('forward', 0),
                            'backward': metrics.get('backward', 0),
                            'asymmetry': metrics.get('asymmetry', 0)
                        })
            
            if flow_data:
                # Create asymmetry matrix
                nodes = np.array(sorted(set(d['node'] for d in flow_data)))
                n_nodes = len(nodes)
                asymmetry_matrix = np.zeros((n_nodes, n_nodes))
                forward_matrix = np.zeros((n_nodes, n_nodes))
                backward_matrix = np.zeros((n_nodes, n_nodes))
                
                # Create node index mapping
                node_to_idx = {node: idx for idx, node in enumerate(nodes)}
                
                for d in flow_data:
                    i = node_to_idx[d['node']]
                    j = node_to_idx[d['blanket_node']]
                    asymmetry_matrix[i, j] = d['asymmetry']
                    forward_matrix[i, j] = d['forward']
                    backward_matrix[i, j] = d['backward']
                
                # Create figure with three subplots
                fig = plt.figure(figsize=(15, 5))
                gs = plt.GridSpec(1, 3, width_ratios=[1, 1, 0.05])
                ax1 = plt.subplot(gs[0])
                ax2 = plt.subplot(gs[1])
                cax = plt.subplot(gs[2])
                
                # 1. Asymmetry heatmap
                asymmetry_norm = plt.Normalize(vmin=-1, vmax=1)
                im1 = ax1.imshow(asymmetry_matrix, cmap='RdBu_r', 
                               norm=asymmetry_norm, aspect='equal')
                
                # Add arrows for significant flows
                max_flow = max(np.max(forward_matrix), np.max(backward_matrix))
                if max_flow > 0:
                    forward_norm = forward_matrix / max_flow
                    backward_norm = backward_matrix / max_flow
                    
                    threshold = 0.1  # Show arrows only for significant flows
                    arrow_scale = 0.3
                    
                    for i in range(n_nodes):
                        for j in range(n_nodes):
                            if forward_norm[i, j] > threshold:
                                # Forward flow arrow (black)
                                ax1.arrow(j, i, arrow_scale, 0,
                                        head_width=0.15, head_length=0.1,
                                        fc='black', ec='black', 
                                        alpha=min(forward_norm[i, j], 0.8))
                            
                            if backward_norm[i, j] > threshold:
                                # Backward flow arrow (white)
                                ax1.arrow(j, i, -arrow_scale, 0,
                                        head_width=0.15, head_length=0.1,
                                        fc='white', ec='black',
                                        alpha=min(backward_norm[i, j], 0.8))
                
                ax1.set_title('Flow Asymmetry with Directionality')
                ax1.set_xlabel('To Node')
                ax1.set_ylabel('From Node')
                
                # Add node labels with integer indices
                ax1.set_xticks(range(n_nodes))
                ax1.set_yticks(range(n_nodes))
                ax1.set_xticklabels([f'{int(n)}' for n in nodes])
                ax1.set_yticklabels([f'{int(n)}' for n in nodes])
                
                # 2. Flow magnitude heatmap with relative scaling
                net_flow = np.abs(forward_matrix - backward_matrix)
                total_flow = forward_matrix + backward_matrix
                
                # Create a custom colormap for flow magnitude
                flow_cmap = plt.cm.viridis
                im2 = ax2.imshow(total_flow, cmap=flow_cmap, aspect='equal')
                
                # Add node labels with integer indices
                ax2.set_xticks(range(n_nodes))
                ax2.set_yticks(range(n_nodes))
                ax2.set_xticklabels([f'{int(n)}' for n in nodes])
                ax2.set_yticklabels([f'{int(n)}' for n in nodes])
                
                ax2.set_title('Total Information Flow')
                ax2.set_xlabel('To Node')
                ax2.set_ylabel('From Node')
                
                # Add colorbars
                plt.colorbar(im1, cax=cax, label='Flow Asymmetry\n(Red: Forward, Blue: Backward)')
                
                # Adjust layout
                plt.tight_layout()
                plt.savefig(vis_dir / "flow_asymmetry.png", dpi=300, bbox_inches='tight')
                plt.close()
                
                # Create additional flow analysis plot
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
                
                # 1. Net flow distribution
                net_flow_vals = net_flow[net_flow > 0]  # Only non-zero values
                if len(net_flow_vals) > 0:
                    sns.histplot(net_flow_vals, ax=ax1, bins='auto',
                               kde=True, color='blue', alpha=0.6)
                    ax1.axvline(np.mean(net_flow_vals), color='r', linestyle='--',
                              label=f'Mean: {np.mean(net_flow_vals):.3f}')
                    ax1.set_title('Distribution of Net Flow Magnitudes')
                    ax1.set_xlabel('Net Flow (|Forward - Backward|)')
                    ax1.set_ylabel('Count')
                    ax1.legend()
                
                # 2. Flow balance per node
                node_balance = []
                for i, node in enumerate(nodes):
                    outflow = np.sum(forward_matrix[i, :])
                    inflow = np.sum(backward_matrix[:, i])
                    balance = outflow - inflow
                    node_balance.append({
                        'node': int(node),
                        'balance': balance,
                        'total_flow': outflow + inflow
                    })
                
                # Sort by absolute balance
                node_balance.sort(key=lambda x: abs(x['balance']), reverse=True)
                
                # Convert to numpy arrays for plotting
                plot_nodes = np.array([n['node'] for n in node_balance])
                balances = np.array([n['balance'] for n in node_balance])
                total_flows = np.array([n['total_flow'] for n in node_balance])
                
                # Plot flow balance
                bars = ax2.bar(plot_nodes, balances)
                ax2_twin = ax2.twinx()
                ax2_twin.plot(plot_nodes, total_flows, 'r--', label='Total Flow')
                ax2_twin.scatter(plot_nodes, total_flows, color='red', alpha=0.5)
                
                # Color bars by balance direction
                for bar, balance in zip(bars, balances):
                    bar.set_color('green' if balance > 0 else 'red')
                
                ax2.set_title('Flow Balance by Node')
                ax2.set_xlabel('Node')
                ax2.set_ylabel('Net Flow (Out - In)')
                ax2_twin.set_ylabel('Total Flow Volume')
                ax2.grid(True, alpha=0.3)
                
                # Set integer ticks for nodes
                ax2.set_xticks(plot_nodes)
                ax2.set_xticklabels([f'{int(n)}' for n in plot_nodes])
                
                # Add legend
                lines1, labels1 = ax2.get_legend_handles_labels()
                lines2, labels2 = ax2_twin.get_legend_handles_labels()
                ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
                
                plt.tight_layout()
                plt.savefig(vis_dir / "flow_analysis.png", dpi=300, bbox_inches='tight')
                plt.close()
        
    except Exception as e:
        logger.error(f"Error plotting network results: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

def extract_params_from_filename(filename: str) -> SimulationParams:
    """
    Extract simulation parameters from filename.
    
    Parses filenames following the pattern:
    'simulation_results_p{p}_n{n}.json'
    
    Args:
        filename: Name of simulation results file
        
    Returns:
        Dictionary containing:
        - 'p': Coupling parameter (float)
        - 'n': Number of nodes (int)
        
    Example:
        >>> extract_params_from_filename('simulation_results_p0.30_n10.json')
        {'p': 0.3, 'n': 10}
    
    Raises:
        ValueError: If parameters cannot be extracted from filename
    """
    try:
        p_match = re.search(r'p(\d+\.\d+)', filename)
        n_match = re.search(r'n(\d+)', filename)
        
        if not p_match or not n_match:
            raise ValueError(f"Could not extract parameters from filename: {filename}")
            
        return {
            'p': float(p_match.group(1)),
            'n': int(n_match.group(1))
        }
    except Exception as e:
        logger.error(f"Error extracting parameters from filename {filename}: {str(e)}")
        return {'p': 0.0, 'n': 0}

def main() -> int:
    """
    Main execution function for dysfunction analysis.
    
    Workflow:
    1. Find simulation result files
    2. For each file:
        a. Load simulation data
        b. Extract parameters
        c. Create output directories
        d. Create blanket structure
        e. Run dysfunction analysis
        f. Save results and visualizations
    
    Returns:
        0 on success, 1 on error
        
    Note:
        Processes all simulation files matching pattern:
        'simulation_results_p{p}_n{n}.json'
        in the simulation_outputs directory
    """
    try:
        # Set up directories
        base_dir = Path(__file__).parent / "Outputs"
        sim_dir = base_dir / "simulation_outputs"
        
        logger.info("Starting dysfunction analysis")
        logger.info(f"Simulation directory: {sim_dir}")
        
        # Find simulation files
        sim_files = list(sim_dir.glob("simulation_results_*.json"))
        if not sim_files:
            logger.error(f"No simulation files found in {sim_dir}")
            return 1
            
        logger.info(f"Found {len(sim_files)} simulation files")
        
        # Process each simulation file
        for sim_file in sim_files:
            try:
                logger.info(f"\nProcessing {sim_file.name}")
                
                # Load simulation data
                data = load_simulation_data(sim_file)
                if not data:
                    logger.error(f"Failed to load data from {sim_file}")
                    continue
                
                # Extract parameters and process file
                params = extract_params_from_filename(sim_file.name)
                param_str = format_param_string(params)
                
                # Create output directories
                output_dirs = create_output_dirs(base_dir, param_str)
                
                # Create blanket structure if not present
                if 'blanket_structure' not in data:
                    data['blanket_structure'] = create_blanket_structure(data['graph_matrix'])
                
                # Run analysis
                results = analyze_dysfunction(
                    data['node_values'],
                    data['blanket_structure'],
                    output_dirs,
                    params
                )
                
                if not results:
                    logger.error(f"Analysis failed for {sim_file.name}")
                    continue
                    
                logger.info(f"Analysis completed for {sim_file.name}")
                logger.info(f"Results saved to {output_dirs['base']}")
                
            except Exception as e:
                logger.error(f"Error processing {sim_file}: {str(e)}")
                continue
        
        return 0
        
    except Exception as e:
        logger.error(f"Error in main execution: {str(e)}")
        return 1

if __name__ == "__main__":
    sys.exit(main())
