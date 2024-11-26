import numpy as np
import networkx as nx
import logging
from typing import Dict, List, Tuple, Set
from .information_theory.time_series import calculate_mi_timeseries
import traceback

logger = logging.getLogger(__name__)

"""
Markov Blanket Analysis Methods

This module implements methods for identifying and analyzing Markov blankets in dynamical networks.
A Markov blanket consists of three distinct sets:
1. Internal - The focal node being analyzed
2. Blanket - Direct contacts of the internal node and co-parents of these contacts
3. External - All remaining nodes not in Internal or Blanket sets

Key concepts:
- Markov blanket: The set of nodes that makes a target node conditionally independent of all other nodes
- Statistical independence: P(X|MB,Y) = P(X|MB) where MB is the Markov blanket and Y is any external node
- Information flow: Measured through transfer entropy and mutual information metrics

Mathematical foundations:
- Transfer entropy: TE(X→Y) = ∑ p(y_t+1,y_t,x_t) log[p(y_t+1|y_t,x_t)/p(y_t+1|y_t)]
- Mutual information: I(X;Y) = ∑ p(x,y) log[p(x,y)/(p(x)p(y))]
"""

class MarkovBlanket:
    """
    Identifies and analyzes Markov blankets in network structures.
    
    For each node X, we identify three distinct sets:
    1. Internal: The focal node X itself
    2. Blanket: Direct contacts of X and co-parents of these contacts
    3. External: All other nodes not in Internal or Blanket sets
    
    Args:
        adjacency_matrix (np.ndarray): Binary matrix where entry (i,j) indicates edge i→j
        
    Attributes:
        _adjacency_matrix (np.ndarray): Stored adjacency matrix
        _blankets (dict): Cached blanket structures for each node
    """
    
    def __init__(self, adjacency_matrix: np.ndarray):
        """Initialize MarkovBlanket with network adjacency matrix."""
        self.adjacency_matrix = np.array(adjacency_matrix)
        self.graph = nx.from_numpy_array(self.adjacency_matrix)
        self.n_nodes = len(adjacency_matrix)
        self._blankets = {}
        self._initialize_blankets()
        logger.info("MarkovBlanket instance created.")
        
    def _initialize_blankets(self):
        """Pre-compute all blankets for each node."""
        try:
            for node in range(self.n_nodes):
                # 1. Internal set - just the focal node
                internal = {node}
                
                # 2. Blanket set
                # First get direct contacts
                direct_contacts = set(np.where(self.adjacency_matrix[node] > 0)[0])
                
                # Then get co-parents of these contacts
                coparents = set()
                for contact in direct_contacts:
                    # Get all nodes that connect to this contact
                    coparents.update(np.where(self.adjacency_matrix[:, contact] > 0)[0])
                
                # Combine direct contacts and coparents to form blanket
                blanket = direct_contacts | coparents
                
                # Remove internal node from blanket if present
                blanket -= internal
                
                # 3. External set - all remaining nodes
                all_nodes = set(range(self.n_nodes))
                external = all_nodes - internal - blanket
                
                # Validate the partition
                total_nodes = len(internal) + len(blanket) + len(external)
                if total_nodes != self.n_nodes:
                    logger.error(f"Node {node}: Invalid partition - total nodes {total_nodes} != {self.n_nodes}")
                
                # Check for any overlaps (should never happen with this implementation)
                if len(internal & blanket) > 0 or len(internal & external) > 0 or len(blanket & external) > 0:
                    logger.error(f"Node {node}: Overlap detected between sets")
                
                self._blankets[node] = {
                    'internal': internal,
                    'blanket': blanket,
                    'external': external
                }
                
                # Log partition sizes for verification
                logger.info(f"Node {node} partition - "
                          f"Internal: {len(internal)}, "
                          f"Blanket: {len(blanket)}, "
                          f"External: {len(external)}, "
                          f"Total: {total_nodes}")
                
        except Exception as e:
            logger.error(f"Error initializing blankets: {str(e)}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            
    def get_blanket(self, node: int) -> Dict[str, set]:
        """Get pre-computed partition (internal, blanket, external) for node."""
        return self._blankets.get(node, {'internal': {node}, 'blanket': set(), 'external': set()})
    
    def get_blanket_metrics(self, node: int) -> Dict:
        """Get comprehensive metrics for a node's blanket."""
        try:
            blanket = self.get_blanket(node)
            internal = blanket['internal']
            external = blanket['external']
            
            # Basic metrics that don't require graph operations
            metrics = {
                'internal_nodes': list(internal),
                'external_nodes': list(external),
                'size': len(internal),
                'external_size': len(external),
                'total_size': len(internal) + len(external)
            }
            
            # Graph-based metrics if we have more than one node
            if len(internal) > 1:
                subgraph = self.graph.subgraph(internal)
                metrics.update({
                    'density': nx.density(subgraph),
                    'efficiency': nx.global_efficiency(subgraph) if len(subgraph.edges()) > 0 else 0.0,
                    'clustering': nx.average_clustering(subgraph) if len(subgraph.edges()) > 0 else 0.0
                })
            else:
                metrics.update({
                    'density': 0.0,
                    'efficiency': 0.0,
                    'clustering': 0.0
                })
                
            return metrics
            
        except Exception as e:
            logger.error(f"Error calculating metrics for node {node}: {str(e)}")
            return {
                'internal_nodes': [node],
                'external_nodes': [],
                'size': 1,
                'external_size': 0,
                'total_size': 1,
                'density': 0.0,
                'efficiency': 0.0,
                'clustering': 0.0
            }
            
    def get_all_blankets(self) -> Dict[int, Dict[str, Set[int]]]:
        """Get Markov blankets for all nodes in the network."""
        try:
            if self._blankets is None:  # If not cached
                self._blankets = {}
                for node in range(self.n_nodes):
                    blanket = self.get_blanket(node)
                    self._blankets[node] = blanket
                    logger.info(f"Node {node} blanket size: {len(blanket['internal']) + len(blanket['external'])}")
                logger.info(f"Defined {self.n_nodes} Markov blankets")
                
            return self._blankets
            
        except Exception as e:
            logger.error(f"Error getting all blankets: {str(e)}")
            return {i: {'internal': set(), 'external': set()} for i in range(self.n_nodes)}
            
    def get_blanket_subgraph(self, node: int) -> nx.Graph:
        """Get subgraph induced by a node's Markov blanket."""
        try:
            blanket = self.get_blanket(node)
            return self.graph.subgraph(blanket).copy()
            
        except Exception as e:
            logger.error(f"Error getting blanket subgraph for node {node}: {str(e)}")
            return nx.Graph()  # Return empty graph on error
            
    def get_blanket_relationships(self) -> Dict:
        """Analyze relationships between different Markov blankets."""
        try:
            blankets = self.get_all_blankets()
            relationships = {}
            
            for node1 in blankets:
                relationships[node1] = {}
                blanket1 = set(blankets[node1]['internal']) | set(blankets[node1]['external'])
                
                for node2 in blankets:
                    if node1 != node2:
                        blanket2 = set(blankets[node2]['internal']) | set(blankets[node2]['external'])
                        overlap = len(blanket1 & blanket2)
                        
                        relationships[node1][node2] = {
                            'overlap': overlap,
                            'overlap_ratio': overlap / len(blanket1 | blanket2),
                            'distance': nx.shortest_path_length(self.graph, node1, node2)
                        }
                        
            return relationships
            
        except Exception as e:
            logger.error(f"Error analyzing blanket relationships: {str(e)}")
            return {}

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

def analyze_blanket_information(node_values: np.ndarray, node: int, blanket: Dict) -> Dict:
    """
    Analyzes information flow between a node and its Markov blanket.
    
    Calculates:
    1. Mutual information between node and blanket components
    2. Transfer entropy in both directions
    3. Information flow metrics based on temporal dependencies
    
    Mathematical details:
    - Mutual information: I(X;Y) = H(X) + H(Y) - H(X,Y)
    - Transfer entropy: TE(X→Y) measures reduction in uncertainty about Y given X's history
    - Effective information: EI = I(Past;Future) - min[H(Past),H(Future)]
    
    Args:
        node_values (np.ndarray): Time series data for all nodes (time × nodes)
        node (int): Target node index
        blanket (Dict): Dictionary containing 'internal' and 'external' blanket nodes
        
    Returns:
        Dict: Information metrics including:
            - mutual_information: I(node;blanket)
            - transfer_entropy_in: TE(blanket→node)
            - transfer_entropy_out: TE(node→blanket)
            - effective_information: EI(node↔blanket)
    """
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
        blankets = mb.get_all_blankets()
        
        structure_results = analyze_blanket_structure(blankets, graph_matrix)
        dynamics_results = analyze_blanket_dynamics(node_values, blankets)
        information_results = analyze_blanket_information(node_values, blankets)
        
        return blankets, structure_results, dynamics_results, information_results
        
    except Exception as e:
        logger.error(f"Error in Markov blanket analysis: {str(e)}")
        return {}, {}, {}, {}

def analyze_blanket_relationships(node: int, blanket: Dict[str, Set[int]], graph: nx.Graph) -> Dict:
    """Analyze relationships between a node and its Markov blanket components."""
    try:
        internal_nodes = list(blanket['internal'])
        external_nodes = list(blanket['external'])
        
        relationships = {
            'internal_connectivity': nx.density(graph.subgraph(internal_nodes)) if internal_nodes else 0,
            'external_connectivity': nx.density(graph.subgraph(external_nodes)) if external_nodes else 0,
            'cross_connectivity': _calculate_cross_connectivity(internal_nodes, external_nodes, graph),
            'node_centrality': nx.degree_centrality(graph)[node],
            'internal_influence': len(internal_nodes) / (graph.number_of_nodes() - 1),
            'external_influence': len(external_nodes) / (graph.number_of_nodes() - 1)
        }
        
        return relationships
        
    except Exception as e:
        logger.error(f"Error analyzing blanket relationships: {str(e)}")
        return {}

def calculate_blanket_hierarchy(blanket: Dict[str, Set[int]], graph: nx.Graph) -> Dict:
    """Calculate hierarchical properties of a Markov blanket."""
    try:
        internal_nodes = list(blanket['internal'])
        external_nodes = list(blanket['external'])
        
        hierarchy = {
            'internal_levels': _calculate_hierarchical_levels(internal_nodes, graph),
            'external_levels': _calculate_hierarchical_levels(external_nodes, graph),
            'stratification': _calculate_stratification(internal_nodes, external_nodes, graph)
        }
        
        return hierarchy
        
    except Exception as e:
        logger.error(f"Error calculating blanket hierarchy: {str(e)}")
        return {}

def identify_nested_blankets(node: int, blanket: Dict[str, Set[int]], graph: nx.Graph) -> Dict:
    """Identify nested Markov blanket structures."""
    try:
        mb = MarkovBlanket(nx.to_numpy_array(graph))
        internal_nodes = list(blanket['internal'])
        
        nested_blankets = {
            internal_node: mb.get_blanket(internal_node)
            for internal_node in internal_nodes
        }
        
        nesting = {
            'depth': _calculate_nesting_depth(node, nested_blankets, graph),
            'overlap': _calculate_blanket_overlap(nested_blankets),
            'containment': _calculate_containment_ratios(blanket, nested_blankets)
        }
        
        return nesting
        
    except Exception as e:
        logger.error(f"Error identifying nested blankets: {str(e)}")
        return {}

def _calculate_cross_connectivity(internal_nodes: List[int],
                                external_nodes: List[int],
                                graph: nx.Graph) -> float:
    """Calculate connectivity between internal and external blanket components."""
    if not internal_nodes or not external_nodes:
        return 0.0
        
    edges = graph.edges()
    cross_edges = sum(1 for i in internal_nodes for e in external_nodes 
                     if (i, e) in edges or (e, i) in edges)
    max_possible = len(internal_nodes) * len(external_nodes)
    
    return cross_edges / max_possible if max_possible > 0 else 0.0

def _calculate_hierarchical_levels(nodes: List[int], graph: nx.Graph) -> Dict:
    """Calculate hierarchical levels within a set of nodes."""
    if not nodes:
        return {}
        
    subgraph = graph.subgraph(nodes)
    centrality = nx.degree_centrality(subgraph)
    
    sorted_nodes = sorted(centrality.items(), key=lambda x: x[1], reverse=True)
    levels = {}
    current_level = 0
    current_centrality = sorted_nodes[0][1] if sorted_nodes else 0
    
    for node, cent in sorted_nodes:
        if cent < current_centrality * 0.7:  # Threshold for new level
            current_level += 1
            current_centrality = cent
        levels[node] = current_level
        
    return levels

def _calculate_stratification(internal_nodes: List[int],
                            external_nodes: List[int],
                            graph: nx.Graph) -> float:
    """Calculate stratification between internal and external components."""
    if not internal_nodes or not external_nodes:
        return 0.0
        
    internal_centrality = np.mean([nx.degree_centrality(graph)[n] for n in internal_nodes])
    external_centrality = np.mean([nx.degree_centrality(graph)[n] for n in external_nodes])
    
    return abs(internal_centrality - external_centrality)

def _calculate_nesting_depth(node: int,
                           nested_blankets: Dict[int, Dict[str, Set[int]]],
                           graph: nx.Graph) -> int:
    """Calculate the depth of nested blanket structures."""
    visited = set()
    depth = 0
    current_nodes = {node}
    
    while current_nodes and depth < len(graph):
        next_nodes = set()
        for n in current_nodes:
            if n in nested_blankets:
                next_nodes.update(nested_blankets[n]['internal'])
        
        current_nodes = next_nodes - visited
        visited.update(current_nodes)
        if current_nodes:
            depth += 1
            
    return depth

def _calculate_blanket_overlap(nested_blankets: Dict[int, Dict[str, Set[int]]]) -> float:
    """Calculate overlap between nested blankets."""
    if not nested_blankets:
        return 0.0
        
    all_internal = [b['internal'] for b in nested_blankets.values()]
    total_nodes = set().union(*all_internal) if all_internal else set()
    
    if not total_nodes:
        return 0.0
        
    overlap_count = sum(len(s1 & s2) for i, s1 in enumerate(all_internal)
                       for s2 in all_internal[i+1:])
    max_possible = len(total_nodes) * (len(nested_blankets) * (len(nested_blankets) - 1)) / 2
    
    return overlap_count / max_possible if max_possible > 0 else 0.0

def _calculate_containment_ratios(blanket: Dict[str, Set[int]],
                                nested_blankets: Dict[int, Dict[str, Set[int]]]) -> Dict:
    """Calculate containment ratios between blankets."""
    main_nodes = blanket['internal'] | blanket['external']
    
    ratios = {}
    for node, nested in nested_blankets.items():
        nested_nodes = nested['internal'] | nested['external']
        ratios[node] = len(nested_nodes & main_nodes) / len(main_nodes) if main_nodes else 0
        
    return ratios
