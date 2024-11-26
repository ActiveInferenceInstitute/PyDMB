"""Network analysis metrics."""
import numpy as np
import networkx as nx
import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)

def calculate_node_centrality(node: int, graph_matrix: np.ndarray) -> float:
    """Calculate eigenvector centrality of a node."""
    try:
        G = nx.from_numpy_array(graph_matrix)
        centrality = nx.eigenvector_centrality_numpy(G)
        return float(centrality[node])
    except Exception as e:
        logger.error(f"Error calculating node centrality: {str(e)}")
        return 0.0

def calculate_network_metrics(graph_matrix: np.ndarray) -> Dict:
    """Calculate comprehensive network metrics."""
    try:
        G = nx.from_numpy_array(graph_matrix)
        metrics = {
            'density': float(nx.density(G)),
            'transitivity': float(nx.transitivity(G)),
            'average_clustering': float(nx.average_clustering(G)),
            'efficiency': float(nx.global_efficiency(G)),
            'assortativity': float(nx.degree_assortativity_coefficient(G)),
            'average_shortest_path': float(nx.average_shortest_path_length(G))
            if nx.is_connected(G) else 0.0
        }
        
        # Add modularity
        try:
            communities = nx.community.greedy_modularity_communities(G)
            metrics['modularity'] = float(nx.community.modularity(G, communities))
        except:
            metrics['modularity'] = 0.0
            
        return metrics
        
    except Exception as e:
        logger.error(f"Error calculating network metrics: {str(e)}")
        return {}