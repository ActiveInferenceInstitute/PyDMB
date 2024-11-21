"""Core analysis methods."""
import numpy as np
import networkx as nx
from typing import Dict, Tuple
import logging
from ..data_structures import AnalysisResult

logger = logging.getLogger(__name__)

def analyze_network_topology(graph_matrix: np.ndarray) -> Dict:
    """Analyze network topological properties."""
    try:
        G = nx.from_numpy_array(graph_matrix)
        
        results = {
            'density': float(nx.density(G)),
            'clustering': float(nx.average_clustering(G)),
            'efficiency': float(nx.global_efficiency(G)),
            'assortativity': float(nx.degree_assortativity_coefficient(G)),
            'modularity': float(nx.algorithms.community.modularity(G,
                nx.algorithms.community.greedy_modularity_communities(G))),
            'node_metrics': {
                str(node): {
                    'degree': int(degree),
                    'clustering': float(clustering),
                    'centrality': float(centrality)
                }
                for node, (degree, clustering, centrality) in enumerate(zip(
                    dict(G.degree()).values(),
                    nx.clustering(G).values(),
                    nx.degree_centrality(G).values()
                ))
            }
        }
        
        return results
        
    except Exception as e:
        logger.error(f"Error analyzing network topology: {str(e)}")
        return {}

def analyze_dynamics(node_values: np.ndarray) -> Dict:
    """Analyze network dynamics."""
    try:
        results = {
            'temporal': {
                str(t): {
                    'mean_state': float(np.mean(node_values[t])),
                    'state_variance': float(np.var(node_values[t])),
                    'synchronization': float(np.mean(np.corrcoef(
                        node_values[t].reshape(-1, 1),
                        node_values[t].reshape(1, -1)
                    )))
                }
                for t in range(len(node_values))
            },
            'node_dynamics': {
                str(node): {
                    'mean_state': float(np.mean(node_values[:, node])),
                    'temporal_variance': float(np.var(node_values[:, node])),
                    'stability': float(1.0 - np.std(np.diff(node_values[:, node])))
                }
                for node in range(node_values.shape[1])
            }
        }
        
        return results
        
    except Exception as e:
        logger.error(f"Error analyzing dynamics: {str(e)}")
        return {} 