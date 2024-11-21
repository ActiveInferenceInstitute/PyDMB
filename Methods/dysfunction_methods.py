"""Methods for analyzing network dysfunction."""
import numpy as np
import networkx as nx
import logging
from pathlib import Path
from typing import Dict, Optional
import json
from .markov_blanket_methods import analyze_markov_blanket
from .utilities import extract_params, convert_to_serializable

logger = logging.getLogger(__name__)

def analyze_dysfunction(node_values: np.ndarray, 
                      graph_matrix: np.ndarray,
                      mb_results: Optional[dict] = None) -> dict:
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
            sync_matrix = np.corrcoef(node_values[t].reshape(-1, 1), 
                                    node_values[t].reshape(1, -1))
            sync_value = np.mean(np.abs(sync_matrix - np.eye(sync_matrix.shape[0])))
            
            results['temporal_dysfunction'][str(t)] = {
                'state_change': float(state_change),
                'network_variance': float(np.var(node_values[t])),
                'network_sync': float(sync_value)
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
            
            # Extract parameters and setup directories
            p, n = extract_params(file_path)
            sim_output_dir = self.output_dir / f"p{p:.2f}_n{n}"
            dysfunction_dir = sim_output_dir / "dysfunction"
            dysfunction_dir.mkdir(parents=True, exist_ok=True)
            
            # Load data
            with open(file_path, 'r') as f:
                sim_data = json.load(f)
                
            # Load Markov blanket results if available
            mb_results = self._load_mb_results(sim_output_dir)
                
            # Analyze dysfunction
            dysfunction_results = analyze_dysfunction(
                np.array(sim_data['node_values']),
                np.array(sim_data['graph_matrix']),
                mb_results
            )
            
            # Save results
            self._save_results(dysfunction_results, dysfunction_dir)
            
            logger.info(f"Completed analysis for p={p:.2f}, n={n}")
            
        except Exception as e:
            logger.error(f"Error analyzing file {file_path}: {str(e)}")
            logger.error("Full traceback:", exc_info=True)
            
    def _load_mb_results(self, sim_output_dir: Path) -> Optional[dict]:
        """Load Markov blanket results if they exist."""
        mb_file = sim_output_dir / "markov_blanket" / "markov_blanket_analysis.json"
        if mb_file.exists():
            try:
                with open(mb_file, 'r') as f:
                    mb_results = json.load(f)
                    logger.info("Loaded Markov blanket results")
                    return mb_results
            except json.JSONDecodeError as e:
                logger.error(f"Error reading Markov blanket results: {str(e)}")
        else:
            logger.warning("No Markov blanket results found")
        return None
        
    def _save_results(self, results: dict, output_dir: Path) -> None:
        """Save analysis results."""
        results_file = output_dir / "dysfunction_analysis.json"
        with open(results_file, 'w') as f:
            json.dump(convert_to_serializable(results), f, indent=2)
        logger.info(f"Saved dysfunction analysis to {results_file}") 