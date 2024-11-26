"""
Dysfunction Analysis Script

This script analyzes the dysfunction in Markov blankets using the dysfunction index ψ(t).
The dysfunction index measures how much a node's state depends on nodes outside its Markov blanket,
normalized by the node's entropy:

ψ(t) = I(X(t); S\(X(t)∪B(t))) / H(X(t))

where:
- X(t) is the node state at time t
- B(t) is the Markov blanket state at time t
- S is the system state at time t
- I(·;·) is mutual information
- H(·) is entropy

A high dysfunction index (close to 1) indicates that the node's state is strongly influenced
by nodes outside its Markov blanket, suggesting a breakdown of the blanket's insulation property.
A low dysfunction index (close to 0) indicates proper blanket functioning.
"""

import sys
from pathlib import Path
import re

# Add project root to Python path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import logging
from typing import Dict, List, Union, Optional
from glob import glob

# Import only the methods we actually use
from Methods.dysfunction_methods import (
    analyze_blanket_dysfunction,
    plot_dysfunction_analysis,
    calculate_dysfunction_index,
    analyze_temporal_dysfunction
)

# Set up logging with detailed format
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def format_param_string(params: Dict[str, float]) -> str:
    """Format parameters into directory string."""
    try:
        # Format as 'p0.30_n10' without floating point for n
        return f"p{params['p']:.2f}_n{int(params['n'])}"  # Convert n to int before formatting
    except Exception as e:
        logger.error(f"Error formatting parameter string: {str(e)}")
        return "default"

def create_output_dirs(base_dir: Path, param_str: str) -> Dict[str, Path]:
    """Create output directories for analysis results."""
    try:
        # Create base directory for this parameter set
        output_base = base_dir / "analysis_outputs" / param_str / "dysfunction"
        
        # Create subdirectories
        dirs = {
            'base': output_base,
            'results': output_base / "results",
            'visualizations': output_base / "visualizations"
        }
        
        # Create all directories
        for dir_path in dirs.values():
            dir_path.mkdir(parents=True, exist_ok=True)
            
        return dirs
        
    except Exception as e:
        logger.error(f"Error creating output directories: {str(e)}")
        return {}

def load_simulation_data(sim_file: Path) -> Optional[Dict]:
    """Load simulation data from JSON file."""
    try:
        with open(sim_file, 'r') as f:
            data = json.load(f)
            
        # Validate required fields
        required_fields = ['node_values', 'graph_matrix', 'params']
        if not all(field in data for field in required_fields):
            logger.error(f"Missing required fields in {sim_file}")
            return None
            
        # Convert lists to numpy arrays
        data['node_values'] = np.array(data['node_values'])
        data['graph_matrix'] = np.array(data['graph_matrix'])
        
        logger.info(f"Loaded simulation data: p={data['params']['p']}, n={data['params']['n']}")
        logger.info(f"Node values shape: {data['node_values'].shape}")
        
        return data
        
    except Exception as e:
        logger.error(f"Error loading simulation data: {str(e)}")
        return None

def create_blanket_structure(graph_matrix: np.ndarray) -> Dict[str, Dict[str, List[int]]]:
    """Create Markov blanket structure from graph matrix."""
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

def analyze_dysfunction(node_values: np.ndarray,
                       blanket_structure: Dict,
                       output_dirs: Dict[str, Path],
                       params: Dict) -> Dict:
    """Analyze dysfunction for all nodes in the network."""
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

def calculate_network_metrics(node_results: Dict) -> Dict:
    """Calculate network-level dysfunction metrics."""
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

def save_results(node_results: Dict,
                network_metrics: Dict,
                output_dirs: Dict[str, Path]) -> None:
    """Save analysis results and generate network-level visualizations."""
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

def plot_network_results(node_results: Dict,
                        network_metrics: Dict,
                        vis_dir: Path) -> None:
    """Generate network-level visualizations."""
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
        
        # 3. Temporal evolution summary
        temporal_data = {}
        for node, results in node_results.items():
            if isinstance(results, dict):
                temporal = results.get('temporal_analysis', {})
                evolution = temporal.get('temporal_evolution', [])
                if evolution:
                    temporal_data[node] = [d['dysfunction_index'] for d in evolution]
                    
        if temporal_data:
            plt.figure(figsize=(12, 6))
            for node, values in temporal_data.items():
                plt.plot(values, alpha=0.5, label=f'Node {node}')
            plt.title('Temporal Evolution of Dysfunction Indices')
            plt.xlabel('Time Window')
            plt.ylabel('Dysfunction Index ψ(t)')
            plt.grid(True, alpha=0.3)
            if len(temporal_data) <= 10:  # Only show legend if not too crowded
                plt.legend()
            plt.tight_layout()
            plt.savefig(vis_dir / "temporal_evolution.png", dpi=300, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        logger.error(f"Error plotting network results: {str(e)}")

def extract_params_from_filename(filename: str) -> Dict[str, float]:
    """Extract parameters from filename."""
    try:
        # Extract p and n values from filename like 'simulation_results_p0.30_n10.json'
        p_match = re.search(r'p(\d+\.\d+)', filename)
        n_match = re.search(r'n(\d+)', filename)
        
        if not p_match or not n_match:
            raise ValueError(f"Could not extract parameters from filename: {filename}")
            
        return {
            'p': float(p_match.group(1)),
            'n': int(n_match.group(1))  # Convert n to integer
        }
    except Exception as e:
        logger.error(f"Error extracting parameters from filename {filename}: {str(e)}")
        return {'p': 0.0, 'n': 0}

def main() -> int:
    """Main execution function."""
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
