import numpy as np
import logging
from typing import Dict, List, Tuple
import networkx as nx
from .mi_methods import calculate_mi_relationships, calculate_conditional_mutual_information
from sklearn.preprocessing import KBinsDiscretizer

logger = logging.getLogger(__name__)

class MarkovBlanket:
    def __init__(self, interaction_matrix: np.ndarray):
        """
        Initialize the MarkovBlanket instance with the given interaction matrix.

        Args:
            interaction_matrix (np.ndarray): The interaction matrix representing the system.
        """
        self.interaction_matrix = interaction_matrix
        logging.info("MarkovBlanket instance created.")

    def define_blankets(self) -> Dict[int, List[int]]:
        """
        Define the Markov blankets for each variable in the interaction matrix.

        Returns:
            Dict[int, List[int]]: A dictionary where keys are variable indices and values are lists of neighbor indices.
        """
        blankets = {}
        num_variables = len(self.interaction_matrix)
        for i in range(num_variables):
            neighbors = list(np.where(self.interaction_matrix[i] > 0)[0])
            blankets[i] = neighbors
        logging.info("Blankets defined.")
        return blankets

    def compute_dysfunction_indices(self, blankets: Dict[int, List[int]], state_data: np.ndarray) -> Dict[int, float]:
        """
        Compute the dysfunction indices based on mutual information between node and its blanket.
        """
        logging.info("Computing dysfunction indices for all Markov blankets")
        dysfunction_indices = {}
        num_variables = state_data.shape[1]
        
        for var in range(num_variables):
            try:
                # Get the node's blanket
                blanket = blankets.get(var, [])
                
                if not blanket:
                    dysfunction_indices[var] = 0.0
                    continue
                    
                # Get the node's state and its blanket's state
                node_state = state_data[:, var]
                blanket_state = state_data[:, blanket].mean(axis=1)
                
                # Calculate MI between node and its blanket
                from sklearn.feature_selection import mutual_info_regression
                node_state_reshaped = node_state.reshape(-1, 1)
                blanket_state_reshaped = blanket_state.reshape(-1, 1)
                
                # Calculate dysfunction index as 1 - normalized MI
                mi = mutual_info_regression(node_state_reshaped, blanket_state)[0]
                max_mi = mutual_info_regression(node_state_reshaped, node_state)[0]
                
                # Normalize dysfunction index to [0,1]
                dysfunction_index = 1.0 - (mi / max_mi if max_mi > 0 else 0.0)
                dysfunction_indices[var] = dysfunction_index
                
                logger.debug(f"Computed dysfunction index for variable {var}: {dysfunction_index}")
                
            except Exception as e:
                logger.error(f"Error computing dysfunction index for variable {var}: {str(e)}")
                dysfunction_indices[var] = 1.0  # Assume maximum dysfunction on error
            
        logging.info("Finished computing all dysfunction indices")
        return dysfunction_indices

    def identify_dmbs(self, dysfunction_indices: Dict[int, float], threshold: float = 0.5) -> Dict[int, float]:
        """
        Identify dysfunctional Markov blankets (DMBs) based on dysfunction indices.

        Args:
            dysfunction_indices (Dict[int, float]): A dictionary of dysfunction indices.
            threshold (float): The threshold for identifying DMBs.

        Returns:
            Dict[int, float]: A dictionary of DMBs.
        """
        dmbs = {var: di for var, di in dysfunction_indices.items() if di > threshold}
        return dmbs

def validate_markov_blanket(blanket: Dict[int, List[int]], 
                          interaction_matrix: np.ndarray,
                          state_data: np.ndarray) -> bool:
    """
    Validate that a Markov blanket satisfies the theoretical requirements.
    
    According to the DMB paper, a valid Markov blanket should:
    1. Include all direct causal parents
    2. Include all direct effects (children)
    3. Include all co-parents of children
    4. Satisfy conditional independence with external nodes
    
    Args:
        blanket: Dictionary mapping nodes to their blanket nodes
        interaction_matrix: Network interaction matrix
        state_data: Time series data for all nodes
        
    Returns:
        bool: True if blanket is valid, False otherwise
    """
    try:
        n_nodes = interaction_matrix.shape[0]
        
        for node, blanket_nodes in blanket.items():
            # Check parents (incoming connections)
            parents = set(np.where(interaction_matrix[:, node] > 0)[0])
            if not parents.issubset(set(blanket_nodes)):
                logger.error(f"Node {node} missing parent nodes in blanket")
                return False
            
            # Check children (outgoing connections)
            children = set(np.where(interaction_matrix[node, :] > 0)[0])
            if not children.issubset(set(blanket_nodes)):
                logger.error(f"Node {node} missing child nodes in blanket")
                return False
            
            # Check co-parents
            for child in children:
                co_parents = set(np.where(interaction_matrix[:, child] > 0)[0])
                co_parents.discard(node)
                if not co_parents.issubset(set(blanket_nodes)):
                    logger.error(f"Node {node} missing co-parent nodes in blanket")
                    return False
            
            # Check conditional independence
            external_nodes = set(range(n_nodes)) - set(blanket_nodes) - {node}
            if external_nodes:
                mi = calculate_conditional_mutual_information(
                    state_data[:, node],
                    state_data[:, list(external_nodes)],
                    state_data[:, blanket_nodes]
                )
                if mi > 0.01:  # Small threshold for numerical stability
                    logger.error(f"Node {node} fails conditional independence test")
                    return False
        
        return True
        
    except Exception as e:
        logger.error(f"Error validating Markov blanket: {str(e)}")
        return False

def analyze_markov_blanket(interaction_matrix: np.ndarray, state_data: np.ndarray) -> Tuple[Dict[int, List[int]], Dict[int, float], Dict[int, float], Dict[str, Dict]]:
    """
    Analyze the Markov blankets using the interaction matrix and state data.

    Args:
        interaction_matrix (np.ndarray): The interaction matrix of the network.
        state_data (np.ndarray): The state data for the variables.

    Returns:
        Tuple containing:
        - Dict[int, List[int]]: Blankets mapping
        - Dict[int, float]: Dysfunction indices
        - Dict[int, float]: DMBs
        - Dict[str, Dict]: Information theoretic analysis results
    """
    mb = MarkovBlanket(interaction_matrix)
    blankets = mb.define_blankets()
    dysfunction_indices = mb.compute_dysfunction_indices(blankets, state_data)
    dmbs = mb.identify_dmbs(dysfunction_indices)
    
    # Perform information theoretic analysis
    info_analysis = analyze_blanket_information(interaction_matrix, state_data, blankets)
    
    return blankets, dysfunction_indices, dmbs, info_analysis

def analyze_blanket_information(interaction_matrix: np.ndarray, state_data: np.ndarray, blankets: Dict[int, List[int]]) -> Dict[str, Dict]:
    """
    Perform information theoretic analysis of Markov blankets.
    """
    from sklearn.feature_selection import mutual_info_regression
    
    analysis_results = {
        'node_analysis': {},
        'blanket_stats': {},
        'information_measures': {}
    }
    
    # Initialize discretizer
    est = KBinsDiscretizer(n_bins=10, encode='ordinal', strategy='uniform')
    
    for node, blanket in blankets.items():
        try:
            # Convert node to int to ensure JSON serializable
            node = int(node)
            # Convert blanket list elements to int
            blanket = [int(b) for b in blanket]
            
            # Get node states
            internal_state = state_data[:, node].reshape(-1, 1)
            blanket_state = state_data[:, blanket].mean(axis=1).reshape(-1, 1) if blanket else np.zeros_like(internal_state)
            
            # Get external nodes (nodes not in blanket or self)
            external_nodes = [int(n) for n in set(range(state_data.shape[1])) - set(blanket) - {node}]
            external_state = state_data[:, external_nodes].mean(axis=1).reshape(-1, 1) if external_nodes else np.zeros_like(internal_state)
            
            # Discretize states for better MI estimation
            internal_state_disc = est.fit_transform(internal_state)
            blanket_state_disc = est.fit_transform(blanket_state) if blanket else np.zeros_like(internal_state)
            external_state_disc = est.fit_transform(external_state) if external_nodes else np.zeros_like(internal_state)
            
            # Calculate information measures
            internal_blanket_mi = mutual_info_regression(
                internal_state_disc,
                blanket_state_disc.ravel()
            )[0] if blanket else 0.0
            
            internal_external_mi = mutual_info_regression(
                internal_state_disc,
                external_state_disc.ravel()
            )[0] if external_nodes else 0.0
            
            blanket_external_mi = mutual_info_regression(
                blanket_state_disc,
                external_state_disc.ravel()
            )[0] if blanket and external_nodes else 0.0
            
            # Separate blanket nodes by type
            upstream = [int(n) for n in blanket if interaction_matrix[n, node] > 0]
            downstream = [int(n) for n in blanket if interaction_matrix[node, n] > 0]
            co_parents = [int(n) for n in set(blanket) - set(upstream) - set(downstream)]
            
            # Store results with converted numpy values to Python native types
            analysis_results['node_analysis'][str(node)] = {
                'states': {
                    'internal': [float(x) for x in internal_state.ravel()],
                    'blanket': [float(x) for x in blanket_state.ravel()],
                    'external': [float(x) for x in external_state.ravel()]
                },
                'blanket_composition': {
                    'upstream': upstream,
                    'downstream': downstream,
                    'co_parents': co_parents
                }
            }
            
            analysis_results['blanket_stats'][str(node)] = {
                'blanket_size': len(blanket),
                'upstream_size': len(upstream),
                'downstream_size': len(downstream),
                'co_parents_size': len(co_parents),
                'external_size': len(external_nodes)
            }
            
            analysis_results['information_measures'][str(node)] = {
                'internal_blanket_mi': float(internal_blanket_mi),
                'internal_external_mi': float(internal_external_mi),
                'blanket_external_mi': float(blanket_external_mi)
            }
            
            logger.debug(f"Completed information analysis for node {node}")
            
        except Exception as e:
            logger.error(f"Error analyzing node {node}: {str(e)}")
            analysis_results['node_analysis'][str(node)] = None
            analysis_results['blanket_stats'][str(node)] = None
            analysis_results['information_measures'][str(node)] = None
    
    return analysis_results
