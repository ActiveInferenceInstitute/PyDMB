import numpy as np
import networkx as nx
import logging
from typing import Dict, List, Tuple, Set, Optional, Any, Union
from .mi_methods import estimate_mutual_information
import traceback

logger = logging.getLogger(__name__)

"""
Markov Blanket Analysis Methods.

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
        adjacency_matrix (np.ndarray): Stored adjacency matrix
        graph (nx.Graph): NetworkX graph representation
        n_nodes (int): Number of nodes in the network
        _blankets (Dict[int, Dict[str, Set[int]]]): Cached blanket structures for each node
    """
    
    def __init__(self, adjacency_matrix: np.ndarray) -> None:
        """Initialize MarkovBlanket with network adjacency matrix."""
        self.adjacency_matrix = np.array(adjacency_matrix)
        self.graph = nx.from_numpy_array(self.adjacency_matrix)
        self.n_nodes = len(adjacency_matrix)
        self._blankets: Dict[int, Dict[str, Set[int]]] = {}
        self._initialize_blankets()
        logger.info("MarkovBlanket instance created.")
        
    def _initialize_blankets(self) -> None:
        """Pre-compute all blankets for each node."""
        try:
            for node in range(self.n_nodes):
                # 1. Internal set - just the focal node
                internal: Set[int] = {node}
                
                # 2. Blanket set
                # First get direct contacts
                direct_contacts: Set[int] = set(np.where(self.adjacency_matrix[node] > 0)[0])
                
                # Then get co-parents of these contacts
                coparents: Set[int] = set()
                for contact in direct_contacts:
                    # Get all nodes that connect to this contact
                    coparents.update(np.where(self.adjacency_matrix[:, contact] > 0)[0])
                
                # Combine direct contacts and coparents to form blanket
                blanket: Set[int] = direct_contacts | coparents
                
                # Remove internal node from blanket if present
                blanket -= internal
                
                # 3. External set - all remaining nodes
                all_nodes: Set[int] = set(range(self.n_nodes))
                external: Set[int] = all_nodes - internal - blanket
                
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
            
    def get_blanket(self, node: int) -> Dict[str, Set[int]]:
        """
        Get pre-computed partition (internal, blanket, external) for node.
        
        Args:
            node (int): Target node index
            
        Returns:
            Dict[str, Set[int]]: Dictionary containing internal, blanket, and external sets
        """
        return self._blankets.get(node, {'internal': {node}, 'blanket': set(), 'external': set()})
    
    def get_blanket_metrics(self, node: int) -> Dict[str, Any]:
        """
        Get comprehensive metrics for a node's blanket.
        
        Args:
            node (int): Target node index
            
        Returns:
            Dict[str, Any]: Dictionary containing various blanket metrics including:
                - internal_nodes: List of internal nodes
                - external_nodes: List of external nodes
                - size: Size of internal set
                - external_size: Size of external set
                - total_size: Total number of nodes
                - density: Graph density (if applicable)
                - efficiency: Global efficiency (if applicable)
                - clustering: Average clustering coefficient (if applicable)
        """
        try:
            blanket = self.get_blanket(node)
            internal = blanket['internal']
            external = blanket['external']
            
            # Basic metrics that don't require graph operations
            metrics: Dict[str, Any] = {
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
        """
        Get Markov blankets for all nodes in the network.
        
        Returns:
            Dict[int, Dict[str, Set[int]]]: Dictionary mapping nodes to their blanket structures
        """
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
        """
        Get subgraph induced by a node's Markov blanket.
        
        Args:
            node (int): Target node index
            
        Returns:
            nx.Graph: NetworkX graph of the blanket subgraph
        """
        try:
            blanket = self.get_blanket(node)
            return self.graph.subgraph(blanket['internal'] | blanket['blanket']).copy()
            
        except Exception as e:
            logger.error(f"Error getting blanket subgraph for node {node}: {str(e)}")
            return nx.Graph()  # Return empty graph on error
            
    def get_blanket_relationships(self) -> Dict[int, Dict[int, Dict[str, float]]]:
        """
        Analyze relationships between different Markov blankets.
        
        Returns:
            Dict[int, Dict[int, Dict[str, float]]]: Dictionary containing pairwise blanket relationships with metrics:
                - overlap: Number of shared nodes
                - overlap_ratio: Ratio of shared nodes to total nodes
                - distance: Shortest path length between blankets
        """
        try:
            blankets = self.get_all_blankets()
            relationships: Dict[int, Dict[int, Dict[str, float]]] = {}
            
            for node1 in blankets:
                relationships[node1] = {}
                blanket1 = set(blankets[node1]['internal']) | set(blankets[node1]['external'])
                
                for node2 in blankets:
                    if node1 != node2:
                        blanket2 = set(blankets[node2]['internal']) | set(blankets[node2]['external'])
                        overlap = len(blanket1 & blanket2)
                        
                        relationships[node1][node2] = {
                            'overlap': float(overlap),
                            'overlap_ratio': float(overlap / len(blanket1 | blanket2)),
                            'distance': float(nx.shortest_path_length(self.graph, node1, node2))
                        }
                        
            return relationships
            
        except Exception as e:
            logger.error(f"Error analyzing blanket relationships: {str(e)}")
            return {}

def _blanket_members(node: int, blanket: Union[Dict[str, Set[int]], List[int], Set[int]]) -> List[int]:
    """Return the sorted blanket nodes of a partition (or plain collection), without the focal node."""
    members = blanket['blanket'] if isinstance(blanket, dict) else blanket
    return sorted({int(member) for member in members} - {int(node)})

def _require_time_series(node_values: np.ndarray) -> np.ndarray:
    values = np.asarray(node_values, dtype=float)
    if values.ndim != 2:
        raise ValueError(f"Node values must be a 2D array (timesteps x nodes), got shape {values.shape}")
    return values

def analyze_blanket_structure(blankets: Dict[int, Union[Dict[str, Set[int]], List[int]]],
                            graph_matrix: np.ndarray) -> Dict[str, Dict[str, float]]:
    """
    Analyze structural properties of the subgraph induced by each node's blanket.

    Args:
        blankets: Maps each node to its partition from `MarkovBlanket.get_blanket`,
            or to a plain list of blanket members. The focal node is never counted.
        graph_matrix (np.ndarray): Adjacency matrix of the network. Self-connections
            are ignored, so density stays between 0 and 1.

    Returns:
        Dict[str, Dict[str, float]]: Per node, `size`, `density`, `clustering` and
            `efficiency`. All are zero for an empty blanket.
    """
    G = nx.from_numpy_array(np.asarray(graph_matrix))
    G.remove_edges_from(list(nx.selfloop_edges(G)))
    results: Dict[str, Dict[str, float]] = {}
    for node, blanket in blankets.items():
        members = _blanket_members(node, blanket)
        subgraph = G.subgraph(members)
        results[str(node)] = {
            'size': float(len(members)),
            'density': float(nx.density(subgraph)),
            'clustering': float(nx.average_clustering(subgraph)) if len(members) > 2 else 0.0,
            'efficiency': float(nx.global_efficiency(subgraph)) if len(members) > 1 else 0.0
        }
    return results

def analyze_blanket_dynamics(node_values: np.ndarray,
                           blankets: Dict[int, Union[Dict[str, Set[int]], List[int]]]) -> Dict[str, Dict[str, float]]:
    """
    Analyze temporal dynamics of each node's blanket.

    Args:
        node_values (np.ndarray): Time series, shape (timesteps, nodes)
        blankets: Maps each node to its partition from `MarkovBlanket.get_blanket`,
            or to a plain list of blanket members.

    Returns:
        Dict[str, Dict[str, float]]: Per node, the `variance` and `stability` of the
            mean blanket activity, and `synchronization`: the mean absolute
            correlation over the node and its blanket, including the diagonal. All
            are zero for an empty blanket. Synchronization is NaN if a series is
            constant.
    """
    values = _require_time_series(node_values)
    results: Dict[str, Dict[str, float]] = {}
    for node, blanket in blankets.items():
        members = _blanket_members(node, blanket)
        if not members:
            results[str(node)] = {'variance': 0.0, 'stability': 0.0, 'synchronization': 0.0}
            continue
        blanket_dynamics = np.mean(values[:, members], axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            correlations = np.corrcoef(values[:, [int(node)] + members].T)
        results[str(node)] = {
            'variance': float(np.var(blanket_dynamics)),
            'stability': float(1.0 - np.std(np.diff(blanket_dynamics))),
            'synchronization': float(np.mean(np.abs(correlations)))
        }
    return results

def analyze_blanket_information(node_values: np.ndarray,
                              node: int,
                              blanket: Union[Dict[str, Set[int]], List[int], Set[int]],
                              window_size: int = 20) -> Dict[str, Any]:
    """
    Estimate the mutual information between one node and each member of its blanket.

    Estimates are pairwise, in nats, from the KSG estimator in
    `estimate_mutual_information`. They are not the joint information between the
    node and the whole blanket, and they have no direction.

    Args:
        node_values (np.ndarray): Time series, shape (timesteps, nodes)
        node (int): Focal node index
        blanket: The node's partition from `MarkovBlanket.get_blanket`, or a plain
            collection of blanket members
        window_size (int): Samples per window for `temporal_mi`

    Returns:
        Dict[str, Any]:
            - member_mi: maps each blanket node ID (as text) to its MI with the node,
              over the full series
            - mean_mi, max_mi: mean and maximum of `member_mi`
            - temporal_mi: MI averaged over the members in each consecutive,
              non-overlapping window; an incomplete last window is dropped
            For an empty blanket the values are zero and the collections empty.

    Raises:
        ValueError: If the values are not 2D, a node is out of range, or the window
            is too small or longer than the series.
    """
    values = _require_time_series(node_values)
    members = _blanket_members(node, blanket)
    if any(index < 0 or index >= values.shape[1] for index in [int(node)] + members):
        raise ValueError(f"Node {node} and its blanket {members} must be columns of {values.shape[1]} nodes")
    if not members:
        return {'mean_mi': 0.0, 'max_mi': 0.0, 'member_mi': {}, 'temporal_mi': []}
    if window_size < 4 or window_size > len(values):
        raise ValueError(f"Window size must be from 4 to {len(values)} samples, got {window_size}")

    def member_scores(window: np.ndarray) -> List[float]:
        return [estimate_mutual_information(window[:, int(node)], window[:, member], method='ksg')
                for member in members]

    scores = member_scores(values)
    return {
        'mean_mi': float(np.mean(scores)),
        'max_mi': float(np.max(scores)),
        'member_mi': {str(member): score for member, score in zip(members, scores)},
        'temporal_mi': [
            float(np.mean(member_scores(values[start:start + window_size])))
            for start in range(0, len(values) - window_size + 1, window_size)
        ]
    }

def analyze_markov_blanket(graph_matrix: np.ndarray, 
                         node_values: np.ndarray) -> Tuple[Dict, Dict, Dict, Dict]:
    """
    Main Markov blanket analysis function.
    
    Args:
        graph_matrix (np.ndarray): Adjacency matrix of the network
        node_values (np.ndarray): Time series, shape (timesteps, nodes)
        
    Returns:
        Tuple[Dict, Dict, Dict, Dict]: Tuple containing:
            - blankets: Partition of every node, keyed by node index
            - structure_results: `analyze_blanket_structure`, keyed by node ID as text
            - dynamics_results: `analyze_blanket_dynamics`, keyed by node ID as text
            - information_results: `analyze_blanket_information`, keyed by node ID as text

    Raises:
        ValueError: If the matrix is not square or does not match the node values.
    """
    graph_matrix = np.asarray(graph_matrix)
    values = _require_time_series(node_values)
    if graph_matrix.ndim != 2 or graph_matrix.shape != (values.shape[1], values.shape[1]):
        raise ValueError(f"Graph matrix {graph_matrix.shape} does not match {values.shape[1]} nodes")
    blankets = MarkovBlanket(graph_matrix).get_all_blankets()
    return (
        blankets,
        analyze_blanket_structure(blankets, graph_matrix),
        analyze_blanket_dynamics(values, blankets),
        {str(node): analyze_blanket_information(values, node, blanket)
         for node, blanket in blankets.items()}
    )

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
