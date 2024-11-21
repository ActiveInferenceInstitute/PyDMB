import numpy as np
import networkx as nx
import logging
from typing import Dict, List, Tuple
from .mi_methods import calculate_conditional_mutual_information
from .information_theory.time_series import calculate_mi_timeseries
from sklearn.preprocessing import KBinsDiscretizer

logger = logging.getLogger(__name__)

class MarkovBlanket:
    def __init__(self, interaction_matrix: np.ndarray):
        """Initialize MarkovBlanket instance."""
        self.interaction_matrix = interaction_matrix
        logging.info("MarkovBlanket instance created.")

    def define_blankets(self) -> Dict[int, List[int]]:
        """Define Markov blankets for each variable."""
        blankets = {}
        num_variables = len(self.interaction_matrix)
        for i in range(num_variables):
            neighbors = list(np.where(self.interaction_matrix[i] > 0)[0])
            blankets[i] = neighbors
        logging.info("Blankets defined.")
        return blankets

def analyze_blanket_structure(blankets: Dict[int, List[int]], 
                            graph_matrix: np.ndarray) -> Dict:
    """Analyze structural properties of Markov blankets."""
    try:
        G = nx.from_numpy_array(graph_matrix)
        results = {}
        
        for node, blanket in blankets.items():
            if not blanket:
                results[str(node)] = {
                    'size': 0,
                    'density': 0.0,
                    'clustering': 0.0,
                    'efficiency': 0.0
                }
                continue
                
            blanket_subgraph = G.subgraph(blanket)
            results[str(node)] = {
                'size': len(blanket),
                'density': nx.density(blanket_subgraph),
                'clustering': nx.average_clustering(blanket_subgraph) if len(blanket) > 2 else 0.0,
                'efficiency': nx.global_efficiency(blanket_subgraph) if len(blanket) > 1 else 0.0
            }
            
        return results
    except Exception as e:
        logger.error(f"Error analyzing blanket structure: {str(e)}")
        return {}

def analyze_blanket_dynamics(node_values: np.ndarray,
                           blankets: Dict[int, List[int]]) -> Dict:
    """Analyze temporal dynamics of Markov blankets."""
    try:
        results = {}
        for node, blanket in blankets.items():
            if not blanket:
                results[str(node)] = {
                    'variance': 0.0,
                    'stability': 0.0,
                    'synchronization': 0.0
                }
                continue
                
            node_dynamics = node_values[:, node]
            blanket_dynamics = np.mean(node_values[:, blanket], axis=1)
            
            results[str(node)] = {
                'variance': float(np.var(blanket_dynamics)),
                'stability': float(1.0 - np.std(np.diff(blanket_dynamics))),
                'synchronization': float(np.mean(np.abs(np.corrcoef(
                    node_values[:, [node] + blanket].T
                ))))
            }
            
        return results
    except Exception as e:
        logger.error(f"Error analyzing blanket dynamics: {str(e)}")
        return {}

def analyze_blanket_information(node_values: np.ndarray,
                              blankets: Dict[int, List[int]]) -> Dict:
    """Analyze information flow in Markov blankets."""
    try:
        results = {}
        for node, blanket in blankets.items():
            if not blanket:
                results[str(node)] = {
                    'mean_mi': 0.0,
                    'max_mi': 0.0,
                    'temporal_mi': []
                }
                continue
                
            # Calculate pairwise MI
            mi_scores = []
            for b in blanket:
                pair_values = node_values[:, [node, b]]
                if len(pair_values) > 0:
                    mi = calculate_mi_timeseries(pair_values)
                    if isinstance(mi, np.ndarray):
                        mi_scores.append(float(np.mean(mi)))
            
            results[str(node)] = {
                'mean_mi': float(np.mean(mi_scores)) if mi_scores else 0.0,
                'max_mi': float(np.max(mi_scores)) if mi_scores else 0.0,
                'temporal_mi': [float(x) for x in mi_scores] if mi_scores else []
            }
            
        return results
    except Exception as e:
        logger.error(f"Error calculating MI time series: {str(e)}")
        return {}

def analyze_markov_blanket(graph_matrix: np.ndarray, 
                         node_values: np.ndarray) -> Tuple[Dict, Dict, Dict]:
    """Main Markov blanket analysis function."""
    try:
        mb = MarkovBlanket(graph_matrix)
        blankets = mb.define_blankets()
        
        structure_results = analyze_blanket_structure(blankets, graph_matrix)
        dynamics_results = analyze_blanket_dynamics(node_values, blankets)
        information_results = analyze_blanket_information(node_values, blankets)
        
        return blankets, structure_results, dynamics_results, information_results
        
    except Exception as e:
        logger.error(f"Error in Markov blanket analysis: {str(e)}")
        return {}, {}, {}, {}
