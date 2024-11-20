import numpy as np
import logging
from pathlib import Path
import json
from typing import Dict, List, Tuple, Any
import matplotlib.pyplot as plt
from scipy.stats import entropy
from sklearn.feature_selection import mutual_info_regression
import seaborn as sns
import networkx as nx
from tqdm import tqdm
import re
from sklearn.preprocessing import KBinsDiscretizer
from scipy.stats import pearsonr
from scipy.ndimage import gaussian_filter1d
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap

# Add project root to path
import sys
from pathlib import Path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from Methods.mi_methods import (
    calculate_mi_relationships, plot_mi_relationships,
    plot_mi_relationships_heatmap, plot_markov_blanket_sizes,
    plot_markov_blanket_network
)
from Methods.markov_blanket_methods import (
    MarkovBlanket, analyze_markov_blanket, analyze_blanket_information
)
from Methods.selectability_methods import (
    calculate_selectability,
    calculate_selectability_dynamics
)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def convert_to_serializable(obj: Any) -> Any:
    """Convert numpy types to Python native types for JSON serialization."""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {str(k): convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_serializable(x) for x in obj]
    return obj

class DysfunctionAnalyzer:
    def __init__(self, input_dir: Path, output_dir: Path):
        """Initialize the DysfunctionAnalyzer with input and output directories."""
        self.input_dir = input_dir
        self.output_dir = output_dir
        
        # Initialize the discretizer
        self.discretizer = KBinsDiscretizer(
            n_bins=10, 
            encode='ordinal', 
            strategy='uniform'
        )
        
        logger.info(f"Initialized DysfunctionAnalyzer with input directory: {input_dir}")
        logger.info(f"Output directory set to: {self.output_dir}")

    def calculate_dysfunction_index(self, node: int, 
                                  network: np.ndarray, 
                                  markov_blanket: np.ndarray) -> float:
        """
        Calculate dysfunction index ψ(t) for a node as per paper definition:
        ψ(t) = I(X(t); S \ (X(t) ∪ B(t))) / H(X(t))
        
        The dysfunction index ψ(t) measures how much a node's behavior deviates from
        the Markov blanket principle. In a well-functioning network:
            - A node should primarily interact with its Markov blanket
            - Information exchange with non-blanket nodes should be minimal
        
        Calculation Process:
        1. Identify the external nodes (S \ (X(t) ∪ B(t))) - nodes that are neither
           the target node nor in its Markov blanket
        2. Calculate mutual information I between:
           - The node's own time series X(t)
           - The average activity of external nodes
        3. Normalize by the node's entropy H(X(t)) to get a [0,1] score
        
        Interpretation:
        - Low ψ (close to 0): Well-functioning node
          * Most information exchange is with its Markov blanket
          * Little direct influence from or to external nodes
          * Example: A node in a modular network that mainly interacts within its module
        
        - High ψ (close to 1): Dysfunctional node
          * Significant information exchange with non-blanket nodes
          * Violates the Markov blanket principle
          * Examples:
            - Hub nodes that bypass their blanket to influence distant nodes
            - Nodes receiving unmediated influences from outside their blanket
            - Nodes in a "leaky" information processing system
        
        Edge Cases:
        - Returns 0.0 if node has no external nodes (fully connected to blanket)
        - Returns 0.0 if entropy H(X(t)) is 0 (constant node value)
        - Clips final value to [0,1] range for numerical stability
        
        Implementation Notes:
        - Uses discretization to handle continuous values
        - Averages external node values to capture aggregate influence
        - Adds small epsilon to entropy calculation to avoid division by zero
        """
        logger.debug(f"Calculating dysfunction index for node {node}")
        
        try:
            # Calculate mutual information between node and non-blanket nodes
            non_blanket = ~markov_blanket
            non_blanket[node] = False  # Exclude the node itself
            
            # Ensure we have data to analyze
            if not np.any(non_blanket):
                logger.warning(f"No external nodes found for node {node}")
                return 0.0
            
            # Reshape and prepare data
            node_values = network[:, node].reshape(-1, 1)
            external_values = network[:, non_blanket].mean(axis=1).reshape(-1, 1)
            
            # Handle potential NaN or infinite values
            node_values = np.nan_to_num(node_values, nan=0.0, posinf=0.0, neginf=0.0)
            external_values = np.nan_to_num(external_values, nan=0.0, posinf=0.0, neginf=0.0)
            
            try:
                # Create new discretizer instances for each calculation to avoid data leakage
                node_discretizer = KBinsDiscretizer(n_bins=10, encode='ordinal', strategy='uniform')
                external_discretizer = KBinsDiscretizer(n_bins=10, encode='ordinal', strategy='uniform')
                
                # Discretize data
                node_values_disc = node_discretizer.fit_transform(node_values)
                external_values_disc = external_discretizer.fit_transform(external_values)
                
                # Calculate mutual information
                I = mutual_info_regression(node_values_disc, external_values_disc.ravel())[0]
                
                # Calculate entropy using the node's discretized values
                hist, _ = np.histogram(node_values_disc, bins=10)
                hist = hist / hist.sum()
                H = entropy(hist + np.finfo(float).eps)
                
                # Calculate dysfunction index
                psi = I / H if H > 0 else 0.0
                psi = float(np.clip(psi, 0.0, 1.0))
                
                return psi
                
            except ValueError as ve:
                logger.error(f"Discretization error for node {node}: {ve}")
                return 0.0
            
        except Exception as e:
            logger.error(f"Error calculating dysfunction index for node {node}: {str(e)}")
            return 0.0

    def analyze_network_dysfunction(self, 
                                  network: np.ndarray,
                                  markov_blankets: Dict[int, List[int]]) -> Dict:
        """Analyze dysfunction patterns in the network."""
        results = {
            'node_indices': {},
            'network_metrics': {},
            'temporal_evolution': {}
        }
        
        # Calculate per-node dysfunction indices
        for node, blanket in markov_blankets.items():
            blanket_array = np.zeros(network.shape[1], dtype=bool)
            blanket_array[blanket] = True
            psi = self.calculate_dysfunction_index(node, network, blanket_array)
            results['node_indices'][node] = float(psi)
        
        # Calculate network-level metrics
        results['network_metrics'] = {
            'mean_dysfunction': float(np.mean(list(results['node_indices'].values()))),
            'max_dysfunction': float(np.max(list(results['node_indices'].values()))),
            'min_dysfunction': float(np.min(list(results['node_indices'].values())))
        }
        
        return results

    def plot_dysfunction_bar(self, dysfunction_indices: Dict[int, float], 
                             p: float, n: int, output_path: Path):
        """Plot bar chart of dysfunction indices."""
        plt.figure(figsize=(12, 8))
        
        # Sort dysfunction indices by node
        sorted_indices = sorted(dysfunction_indices.items())
        nodes, indices = zip(*sorted_indices)
        
        plt.bar(nodes, indices, color='skyblue')
        plt.title(f'Dysfunction Indices (p={p:.2f}, n={n})', fontsize=16)
        plt.xlabel('Node', fontsize=14)
        plt.ylabel('Dysfunction Index', fontsize=14)
        plt.xticks(nodes, fontsize=12)
        plt.yticks(fontsize=12)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Dysfunction bar plot saved to {output_path}")

    def analyze_simulation_file(self, file_path: Path):
        """Analyze a single simulation file."""
        logger.info(f"Starting analysis of file: {file_path}")
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
                
            # Get burn-in information
            burn_in = data.get('simulation_params', {}).get('burn_in_steps', 0)
            logger.info(f"Using burn-in period of {burn_in} steps")
            
            # Extract parameters from filename
            match = re.search(r'p([\d.]+)_n(\d+)', file_path.stem)
            if not match:
                raise ValueError(f"Could not extract parameters from filename: {file_path.name}")
            
            p, n = float(match.group(1)), int(match.group(2))
            
            # Load data with burn-in handling
            node_values = np.array(data['node_values'])[burn_in:]  # Remove burn-in period
            graph_matrix = np.array(data['graph_matrix'])
            
            # Create output subfolder within the graph-specific folder
            simulation_dir = self.output_dir / f"p{p:.2f}_n{n}"
            output_subdir = simulation_dir / "dysfunction"
            output_subdir.mkdir(parents=True, exist_ok=True)
            
            # Load Markov blanket analysis results if available
            mb_results_path = simulation_dir / "markov_blanket" / "markov_blanket_analysis.json"
            if mb_results_path.exists():
                with open(mb_results_path, 'r') as f:
                    mb_results = json.load(f)
                    blankets = {int(k): v for k, v in mb_results['blankets'].items()}
            else:
                # If not available, compute blankets (but not full MB analysis)
                blankets = {i: [] for i in range(n)}
                for i in range(n):
                    for j in range(n):
                        if graph_matrix[i,j] != 0 or graph_matrix[j,i] != 0:
                            blankets[i].append(j)
            
            # Calculate dysfunction indices
            dysfunction_indices = {}
            for node in range(n):
                blanket_array = np.zeros(n, dtype=bool)
                blanket_array[blankets[node]] = True
                psi = self.calculate_dysfunction_index(node, node_values, blanket_array)
                dysfunction_indices[node] = float(psi)
            
            # Prepare results
            results = {
                'dysfunction_results': {
                    'node_indices': convert_to_serializable(dysfunction_indices),
                    'network_metrics': {
                        'mean_dysfunction': float(np.mean(list(dysfunction_indices.values()))),
                        'max_dysfunction': float(np.max(list(dysfunction_indices.values()))),
                        'min_dysfunction': float(np.min(list(dysfunction_indices.values())))
                    }
                }
            }
            
            # Save results
            with open(output_subdir / 'dysfunction_analysis.json', 'w') as f:
                json.dump(results, f, indent=2)
            
            # Generate dysfunction-specific visualizations
            self.plot_dysfunction_bar(
                dysfunction_indices, 
                p, n, 
                output_subdir / 'dysfunction_bar.png'
            )
            
            self.plot_temporal_dysfunction(
                node_values,
                dysfunction_indices,
                output_subdir / 'temporal_dysfunction.png'
            )
            
            self.plot_dysfunction_correlation_matrix(
                node_values,
                dysfunction_indices,
                output_subdir / 'dysfunction_correlation_matrix.png'
            )
            
            self.plot_dysfunction_network(
                graph_matrix,
                dysfunction_indices,
                blankets,
                output_subdir / 'dysfunction_network.png'
            )
            
            self.plot_dysfunction_distribution(
                dysfunction_indices,
                blankets,
                output_subdir / 'dysfunction_distribution.png'
            )
            
            self.plot_dysfunction_summary(
                node_values,
                dysfunction_indices,
                blankets,
                output_subdir / 'dysfunction_summary.png'
            )
            
            # Add selectability analysis
            selectability_analysis = self.analyze_selectability_dysfunction(
                node_values, dysfunction_indices
            )
            results['selectability_analysis'] = selectability_analysis
            
            # Add visualization
            if selectability_analysis:
                self.plot_selectability_dysfunction(
                    selectability_analysis,
                    dysfunction_indices,
                    output_subdir / 'selectability_dysfunction.png'
                )
            
            logger.info(f"Completed analysis for p={p:.2f}, n={n}")
            return results
            
        except Exception as e:
            logger.error(f"Error analyzing file {file_path}: {str(e)}")
            logger.exception("Full traceback:")
            return None

    def run_analysis(self):
        """Run dysfunction analysis on all simulation files."""
        simulation_files = list(self.input_dir.glob('simulation_results_*.json'))
        logger.info(f"Found {len(simulation_files)} simulation files to analyze")
        
        all_results = {}
        for file_path in tqdm(simulation_files, desc="Analyzing simulations"):
            try:
                results = self.analyze_simulation_file(file_path)
                if results:
                    # Extract p and n from filename using regex
                    match = re.search(r'p([\d.]+)_n(\d+)', file_path.stem)
                    if match:
                        p, n = float(match.group(1)), int(match.group(2))
                        all_results[f"p{p:.2f}_n{n}"] = results
            except Exception as e:
                logger.error(f"Error processing {file_path}: {str(e)}")
        
        # Save aggregate results
        with open(self.output_dir / 'aggregate_results.json', 'w') as f:
            json.dump(all_results, f, indent=2)
        
        logger.info("Completed dysfunction analysis")
        return all_results

    def plot_temporal_dysfunction(self, node_values: np.ndarray, 
                                dysfunction_indices: Dict[int, float],
                                output_path: Path):
        """Plot dysfunction evolution over time for most and least dysfunctional nodes."""
        plt.figure(figsize=(15, 10))
        
        # Sort nodes by dysfunction index
        sorted_nodes = sorted(dysfunction_indices.items(), key=lambda x: x[1], reverse=True)
        top_5_nodes = sorted_nodes[:5]
        bottom_5_nodes = sorted_nodes[-5:]
        
        # Plot top 5 dysfunctional nodes
        for node, index in top_5_nodes:
            values = gaussian_filter1d(node_values[:, node], sigma=2)  # Smooth the timeseries
            plt.plot(values, label=f'Node {node} (ψ={index:.3f})', linewidth=2)
        
        # Plot bottom 5 dysfunctional nodes (dashed)
        for node, index in bottom_5_nodes:
            values = gaussian_filter1d(node_values[:, node], sigma=2)
            plt.plot(values, '--', label=f'Node {node} (ψ={index:.3f})', linewidth=1)
        
        plt.title('Temporal Evolution of Most/Least Dysfunctional Nodes')
        plt.xlabel('Time Step')
        plt.ylabel('Node Value')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(output_path, bbox_inches='tight')
        plt.close()

    def plot_dysfunction_correlation_matrix(self, node_values: np.ndarray, 
                                          dysfunction_indices: Dict[int, float],
                                          output_path: Path):
        """Plot correlation matrix between node activities, colored by dysfunction."""
        n_nodes = node_values.shape[1]
        corr_matrix = np.zeros((n_nodes, n_nodes))
        
        for i in range(n_nodes):
            for j in range(n_nodes):
                corr, _ = pearsonr(node_values[:, i], node_values[:, j])
                corr_matrix[i, j] = corr
        
        # Create custom colormap
        colors = ['#2c7bb6', '#ffffbf', '#d7191c']  # Blue to yellow to red
        custom_cmap = LinearSegmentedColormap.from_list('custom', colors)
        
        plt.figure(figsize=(12, 10))
        mask = np.triu(np.ones_like(corr_matrix), k=1)
        
        # Plot correlation matrix
        sns.heatmap(corr_matrix, mask=mask, cmap=custom_cmap, 
                    vmin=-1, vmax=1, center=0,
                    square=True, linewidths=0.5)
        
        # Add dysfunction indices to diagonal
        for i in range(n_nodes):
            plt.text(i+0.5, i+0.5, f'ψ={dysfunction_indices[i]:.2f}', 
                    ha='center', va='center')
        
        plt.title('Node Correlation Matrix with Dysfunction Indices')
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()

    def plot_dysfunction_network(self, graph_matrix: np.ndarray,
                               dysfunction_indices: Dict[int, float],
                               markov_blankets: Dict[int, List[int]],
                               output_path: Path):
        """Plot network with nodes colored by dysfunction and sized by blanket size."""
        G = nx.from_numpy_array(graph_matrix)
        pos = nx.spring_layout(G, k=1/np.sqrt(len(G.nodes())), iterations=50)
        
        # Node colors based on dysfunction
        node_colors = [dysfunction_indices[n] for n in G.nodes()]
        
        # Node sizes based on Markov blanket size
        node_sizes = [100 * (1 + len(markov_blankets[n])) for n in G.nodes()]
        
        plt.figure(figsize=(15, 15))
        
        # Draw network
        nx.draw_networkx_edges(G, pos, alpha=0.2)
        nodes = nx.draw_networkx_nodes(G, pos, 
                                     node_color=node_colors,
                                     node_size=node_sizes,
                                     cmap=plt.cm.RdYlBu_r)
        
        # Add colorbar
        plt.colorbar(nodes, label='Dysfunction Index')
        
        # Add labels for highly dysfunctional nodes (using mean as reference)
        mean_dysfunction = np.mean(list(dysfunction_indices.values()))
        labels = {n: f'{n}\nψ={dysfunction_indices[n]:.2f}' 
                 for n in G.nodes() 
                 if dysfunction_indices[n] > mean_dysfunction}
        nx.draw_networkx_labels(G, pos, labels, font_size=8)
        
        plt.title('Network Structure with Dysfunction Indices')
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()

    def plot_dysfunction_distribution(self, dysfunction_indices: Dict[int, float],
                                    markov_blankets: Dict[int, List[int]],
                                    output_path: Path):
        """Plot distribution of dysfunction indices vs blanket sizes."""
        blanket_sizes = [len(blanket) for blanket in markov_blankets.values()]
        dysfunction_values = list(dysfunction_indices.values())
        
        plt.figure(figsize=(12, 8))
        
        # Create scatter plot
        plt.scatter(blanket_sizes, dysfunction_values, alpha=0.6)
        
        # Add trend line
        z = np.polyfit(blanket_sizes, dysfunction_values, 1)
        p = np.poly1d(z)
        plt.plot(blanket_sizes, p(blanket_sizes), "r--", alpha=0.8)
        
        # Calculate correlation
        corr, p_value = pearsonr(blanket_sizes, dysfunction_values)
        
        plt.title(f'Dysfunction Index vs Markov Blanket Size\nCorrelation: {corr:.3f} (p={p_value:.3e})')
        plt.xlabel('Markov Blanket Size')
        plt.ylabel('Dysfunction Index')
        
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()

    def plot_dysfunction_summary(self, node_values: np.ndarray,
                               dysfunction_indices: Dict[int, float],
                               markov_blankets: Dict[int, List[int]],
                               output_path: Path):
        """Create a comprehensive summary plot of dysfunction analysis."""
        fig = plt.figure(figsize=(20, 15))
        gs = gridspec.GridSpec(2, 2)
        
        # 1. Time series of dysfunction evolution
        ax1 = fig.add_subplot(gs[0, 0])
        sorted_nodes = sorted(dysfunction_indices.items(), key=lambda x: x[1], reverse=True)
        top_3_nodes = sorted_nodes[:3]
        
        for node, index in top_3_nodes:
            values = gaussian_filter1d(node_values[:, node], sigma=2)
            ax1.plot(values, label=f'Node {node} (ψ={index:.3f})', linewidth=2)
        
        ax1.set_title('Most Dysfunctional Nodes - Temporal Evolution')
        ax1.set_xlabel('Time Step')
        ax1.set_ylabel('Node Value')
        ax1.legend()
        
        # 2. Dysfunction distribution
        ax2 = fig.add_subplot(gs[0, 1])
        sns.histplot(list(dysfunction_indices.values()), bins=20, ax=ax2)
        ax2.axvline(np.mean(list(dysfunction_indices.values())), color='r', linestyle='--',
                    label='Mean Dysfunction')
        ax2.set_title('Distribution of Dysfunction Indices')
        ax2.set_xlabel('Dysfunction Index')
        ax2.legend()
        
        # 3. Blanket size vs Dysfunction
        ax3 = fig.add_subplot(gs[1, 0])
        blanket_sizes = [len(blanket) for blanket in markov_blankets.values()]
        ax3.scatter(blanket_sizes, list(dysfunction_indices.values()), alpha=0.6)
        
        z = np.polyfit(blanket_sizes, list(dysfunction_indices.values()), 1)
        p = np.poly1d(z)
        ax3.plot(blanket_sizes, p(blanket_sizes), "r--", alpha=0.8)
        
        corr, p_value = pearsonr(blanket_sizes, list(dysfunction_indices.values()))
        ax3.set_title(f'Dysfunction vs Blanket Size\nCorr: {corr:.3f} (p={p_value:.3e})')
        ax3.set_xlabel('Markov Blanket Size')
        ax3.set_ylabel('Dysfunction Index')
        
        # 4. Node activity correlation with dysfunction
        ax4 = fig.add_subplot(gs[1, 1])
        node_vars = np.var(node_values, axis=0)
        ax4.scatter(node_vars, list(dysfunction_indices.values()), alpha=0.6)
        
        z = np.polyfit(node_vars, list(dysfunction_indices.values()), 1)
        p = np.poly1d(z)
        ax4.plot(node_vars, p(node_vars), "r--", alpha=0.8)
        
        corr, p_value = pearsonr(node_vars, list(dysfunction_indices.values()))
        ax4.set_title(f'Dysfunction vs Node Variance\nCorr: {corr:.3f} (p={p_value:.3e})')
        ax4.set_xlabel('Node Variance')
        ax4.set_ylabel('Dysfunction Index')
        
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()

    def analyze_selectability_dysfunction(self, 
                                   node_values: np.ndarray,
                                   dysfunction_indices: Dict[int, float]) -> Dict:
        """Analyze relationship between selectability and dysfunction."""
        try:
            # Calculate free energy proxy
            free_energy = np.sum(np.abs(np.diff(node_values, axis=0)), axis=1)
            
            # Calculate selectability for each node
            node_selectability = {}
            for node in range(node_values.shape[1]):
                selectability = calculate_selectability_dynamics(
                    node_values[:, node].reshape(-1, 1),
                    free_energy
                )
                node_selectability[node] = float(np.mean(selectability))
            
            # Analyze correlation between dysfunction and selectability
            dysfunction_values = list(dysfunction_indices.values())
            selectability_values = list(node_selectability.values())
            correlation = pearsonr(dysfunction_values, selectability_values)[0]
            
            return {
                'node_selectability': node_selectability,
                'dysfunction_selectability_correlation': float(correlation),
                'mean_selectability': float(np.mean(selectability_values)),
                'selectability_variance': float(np.var(selectability_values))
            }
        except Exception as e:
            logger.error(f"Error in selectability dysfunction analysis: {str(e)}")
            return {}

    def plot_selectability_dysfunction(self,
                                 selectability_analysis: Dict,
                                 dysfunction_indices: Dict[int, float],
                                 output_path: Path):
        """Plot relationship between selectability and dysfunction."""
        plt.figure(figsize=(15, 10))
        gs = gridspec.GridSpec(2, 2)
        
        # Plot 1: Scatter plot of selectability vs dysfunction
        ax1 = plt.subplot(gs[0, :])
        x = list(dysfunction_indices.values())
        y = list(selectability_analysis['node_selectability'].values())
        
        ax1.scatter(x, y, alpha=0.6)
        
        # Add trend line
        z = np.polyfit(x, y, 1)
        p = np.poly1d(z)
        ax1.plot(x, p(x), "r--", alpha=0.8)
        
        ax1.set_title(f'Selectability vs Dysfunction (correlation: {selectability_analysis["dysfunction_selectability_correlation"]:.3f})')
        ax1.set_xlabel('Dysfunction Index')
        ax1.set_ylabel('Selectability')
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Selectability Distribution
        ax2 = plt.subplot(gs[1, 0])
        sns.histplot(y, bins=20, ax=ax2)
        ax2.axvline(selectability_analysis['mean_selectability'], 
                    color='r', linestyle='--', label='Mean')
        ax2.set_title('Selectability Distribution')
        ax2.set_xlabel('Selectability')
        ax2.legend()
        
        # Plot 3: Relationship with Variance
        ax3 = plt.subplot(gs[1, 1])
        variance = selectability_analysis['selectability_variance']
        ax3.bar(['Low Dysfunction', 'High Dysfunction'], 
                [np.mean([s for d, s in zip(x, y) if d < np.median(x)]),
                 np.mean([s for d, s in zip(x, y) if d >= np.median(x)])],
                yerr=[variance, variance],
                alpha=0.7)
        ax3.set_title('Mean Selectability by Dysfunction Level')
        ax3.set_ylabel('Mean Selectability')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

def setup_dysfunction_logging(logs_dir: Path) -> logging.Logger:
    """Set up logging for dysfunction analysis."""
    logs_dir.mkdir(exist_ok=True)
    
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.DEBUG)
    
    # File handler
    fh = logging.FileHandler(logs_dir / 'dysfunction_analysis.log')
    fh.setLevel(logging.DEBUG)
    
    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    
    # Formatter
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(name)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger

def main():
    """Main function to run the dysfunction analysis."""
    current_dir = Path(__file__).parent
    logs_dir = current_dir / "logs"
    logger = setup_dysfunction_logging(logs_dir)
    
    input_dir = Path(__file__).parent / "Outputs" / "simulation_outputs"
    output_dir = Path(__file__).parent / "Outputs" / "analysis_outputs"
    
    logger.info(f"Starting analysis with input directory: {input_dir}")
    logger.info(f"Output directory set to: {output_dir}")
    
    analyzer = DysfunctionAnalyzer(input_dir, output_dir)
    results = analyzer.run_analysis()
    
    logger.info("Analysis complete")

if __name__ == "__main__":
    main()
