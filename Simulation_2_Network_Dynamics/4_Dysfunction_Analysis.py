import sys
from pathlib import Path
import numpy as np
import logging
import json
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
import pandas as pd
import matplotlib.gridspec as gridspec

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from Methods.analysis_utils import convert_to_serializable
from Methods.utilities import extract_params
from Methods.markov_blanket_methods import analyze_markov_blanket

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Define input/output directories
INPUT_DIR = Path(__file__).parent / "Outputs" / "simulation_outputs"
OUTPUT_DIR = Path(__file__).parent / "Outputs" / "analysis_outputs"

def analyze_dysfunction(node_values: np.ndarray, 
                      graph_matrix: np.ndarray,
                      mb_results: dict = None) -> dict:
    """Analyze network dysfunction patterns."""
    try:
        results = {
            'node_dysfunction': {},
            'temporal_dysfunction': {},
            'structural_dysfunction': {},
            'global_metrics': {}
        }
        
        # 1. Node-level dysfunction analysis
        for node in range(node_values.shape[1]):
            node_dynamics = node_values[:, node]
            
            # Calculate node metrics
            results['node_dysfunction'][str(node)] = {
                'variance': float(np.var(node_dynamics)),
                'temporal_stability': float(1.0 - np.std(np.diff(node_dynamics))),
                'mean_state': float(np.mean(node_dynamics)),
                'state_range': float(np.ptp(node_dynamics)),
                'degree': int(np.sum(graph_matrix[node]))
            }
        
        # 2. Temporal dysfunction analysis
        for t in range(1, len(node_values)):
            state_change = np.mean(np.abs(node_values[t] - node_values[t-1]))
            results['temporal_dysfunction'][str(t)] = {
                'state_change': float(state_change),
                'network_variance': float(np.var(node_values[t])),
                'network_sync': float(np.mean(np.corrcoef(node_values[t])))
            }
        
        # 3. Structural dysfunction analysis
        G = nx.from_numpy_array(graph_matrix)
        results['structural_dysfunction'] = {
            'clustering': float(nx.average_clustering(G)),
            'efficiency': float(nx.global_efficiency(G)),
            'assortativity': float(nx.degree_assortativity_coefficient(G)),
            'modularity': float(nx.algorithms.community.modularity(G, 
                nx.algorithms.community.greedy_modularity_communities(G)))
        }
        
        # 4. Global metrics
        results['global_metrics'] = {
            'mean_dysfunction': float(np.mean([d['variance'] for d in results['node_dysfunction'].values()])),
            'dysfunction_std': float(np.std([d['variance'] for d in results['node_dysfunction'].values()])),
            'temporal_instability': float(np.mean([d['state_change'] for d in results['temporal_dysfunction'].values()])),
            'network_disorder': float(1.0 - results['structural_dysfunction']['modularity'])
        }
        
        return results
        
    except Exception as e:
        logger.error(f"Error in dysfunction analysis: {str(e)}")
        return {}

def plot_dysfunction_analysis(results: dict, output_dir: Path) -> None:
    """Generate comprehensive dysfunction visualizations."""
    try:
        # Create visualization directories
        vis_dir = output_dir / "visualizations"
        vis_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. Node Dysfunction Distribution
        plt.figure(figsize=(10, 6))
        node_vars = [d['variance'] for d in results['node_dysfunction'].values()]
        sns.histplot(node_vars, bins='auto')
        plt.title('Distribution of Node Dysfunction')
        plt.xlabel('Dysfunction (Variance)')
        plt.ylabel('Count')
        plt.savefig(vis_dir / 'node_dysfunction_dist.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Temporal Evolution
        plt.figure(figsize=(12, 6))
        times = list(results['temporal_dysfunction'].keys())
        state_changes = [d['state_change'] for d in results['temporal_dysfunction'].values()]
        plt.plot(times, state_changes)
        plt.title('Temporal Evolution of Network State Changes')
        plt.xlabel('Time Step')
        plt.ylabel('State Change')
        plt.grid(True, alpha=0.3)
        plt.savefig(vis_dir / 'temporal_evolution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Correlation Analysis
        node_metrics = pd.DataFrame(results['node_dysfunction']).T
        plt.figure(figsize=(10, 8))
        sns.heatmap(node_metrics.corr(), annot=True, cmap='coolwarm')
        plt.title('Correlation between Node Metrics')
        plt.tight_layout()
        plt.savefig(vis_dir / 'metric_correlations.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 4. Summary Dashboard
        fig = plt.figure(figsize=(15, 10))
        gs = gridspec.GridSpec(2, 2)
        
        # 4.1 Node Dysfunction vs Degree
        ax1 = fig.add_subplot(gs[0, 0])
        degrees = [d['degree'] for d in results['node_dysfunction'].values()]
        variances = [d['variance'] for d in results['node_dysfunction'].values()]
        ax1.scatter(degrees, variances, alpha=0.6)
        ax1.set_title('Node Dysfunction vs Degree')
        ax1.set_xlabel('Node Degree')
        ax1.set_ylabel('Dysfunction')
        
        # 4.2 Temporal Stability
        ax2 = fig.add_subplot(gs[0, 1])
        stabilities = [d['temporal_stability'] for d in results['node_dysfunction'].values()]
        ax2.hist(stabilities, bins='auto')
        ax2.set_title('Distribution of Temporal Stability')
        ax2.set_xlabel('Stability')
        ax2.set_ylabel('Count')
        
        # 4.3 Network Synchronization
        ax3 = fig.add_subplot(gs[1, :])
        sync_values = [d['network_sync'] for d in results['temporal_dysfunction'].values()]
        ax3.plot(times, sync_values)
        ax3.set_title('Network Synchronization over Time')
        ax3.set_xlabel('Time Step')
        ax3.set_ylabel('Synchronization')
        ax3.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(vis_dir / 'dysfunction_summary.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Generated dysfunction visualizations in {vis_dir}")
        
    except Exception as e:
        logger.error(f"Error generating dysfunction visualizations: {str(e)}")

class DysfunctionAnalyzer:
    """Analyzer for network dysfunction patterns."""
    def __init__(self, input_dir: Path, output_dir: Path):
        self.input_dir = input_dir
        self.output_dir = output_dir
        logger.info(f"Initialized DysfunctionAnalyzer with input dir: {input_dir}")
        logger.info(f"Output directory set to: {output_dir}")
        
    def analyze_simulation_file(self, file_path: Path) -> None:
        """Analyze a single simulation file."""
        try:
            logger.info(f"Analyzing file: {file_path}")
            
            # Extract parameters from filename
            p, n = extract_params(file_path)
            
            # Create output directory
            sim_output_dir = self.output_dir / f"p{p:.2f}_n{n}"
            dysfunction_dir = sim_output_dir / "dysfunction"
            dysfunction_dir.mkdir(parents=True, exist_ok=True)
            
            # Load simulation data
            with open(file_path, 'r') as f:
                sim_data = json.load(f)
                
            # Load Markov blanket results if they exist
            mb_file = sim_output_dir / "markov_blanket" / "markov_blanket_analysis.json"
            if mb_file.exists():
                try:
                    with open(mb_file, 'r') as f:
                        mb_results = json.load(f)
                        logger.info("Loaded Markov blanket results")
                except json.JSONDecodeError as e:
                    logger.error(f"Error reading Markov blanket results: {str(e)}")
                    mb_results = None
            else:
                logger.warning("No Markov blanket results found")
                mb_results = None
                
            # Analyze dysfunction
            dysfunction_results = analyze_dysfunction(
                np.array(sim_data['node_values']),
                np.array(sim_data['graph_matrix']),
                mb_results
            )
            
            # Save results
            results_file = dysfunction_dir / "dysfunction_analysis.json"
            with open(results_file, 'w') as f:
                json.dump(convert_to_serializable(dysfunction_results), f, indent=2)
            logger.info(f"Saved dysfunction analysis to {results_file}")
                
            # Generate visualizations
            plot_dysfunction_analysis(dysfunction_results, dysfunction_dir)
            
            logger.info(f"Completed analysis for p={p:.2f}, n={n}")
            
        except Exception as e:
            logger.error(f"Error analyzing file {file_path}: {str(e)}")
            logger.error("Full traceback:", exc_info=True)

def main():
    """Main function to run dysfunction analysis."""
    logger.info(f"Starting analysis with input directory: {INPUT_DIR}")
    logger.info(f"Output directory set to: {OUTPUT_DIR}")
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Initialize analyzer
    analyzer = DysfunctionAnalyzer(INPUT_DIR, OUTPUT_DIR)
    
    # Get simulation files
    sim_files = list(INPUT_DIR.glob("simulation_results_*.json"))
    logger.info(f"Found {len(sim_files)} simulation files to analyze")
    
    # Process each file
    for sim_file in tqdm(sim_files, desc="Analyzing simulations"):
        try:
            analyzer.analyze_simulation_file(sim_file)
        except Exception as e:
            logger.error(f"Error analyzing file {sim_file}: {str(e)}")
            logger.error("Full traceback:", exc_info=True)
            continue
            
    logger.info("Dysfunction analysis complete")

if __name__ == "__main__":
    main()
