import numpy as np
import logging
from scipy.sparse import csr_matrix
from .PyDMB_math_methods import estimate_mutual_information, compute_entropy
from typing import Tuple  # Add this import

class MarkovBlanket:
    def __init__(self, interaction_matrix: np.ndarray):
        """
        Initialize the MarkovBlanket instance with the given interaction matrix.

        Args:
            interaction_matrix (np.ndarray): The interaction matrix representing the system.
        """
        self.interaction_matrix = interaction_matrix
        logging.info("MarkovBlanket instance created.")

    def define_blankets(self) -> dict:
        """
        Define the Markov blankets for each variable in the interaction matrix.

        Returns:
            dict: A dictionary where keys are variable indices and values are arrays of neighbor indices.
        """
        blankets = {}
        num_variables = len(self.interaction_matrix)
        for i in range(num_variables):
            neighbors = np.where(self.interaction_matrix[i] > 0)[0]
            blankets[i] = neighbors
        logging.info("Blankets defined.")
        return blankets

    def compute_dysfunction_indices(self, blankets: dict, state_data: np.ndarray) -> dict:
        """
        Compute the dysfunction indices for all Markov blankets.

        Args:
            blankets (dict): A dictionary of Markov blankets.
            state_data (np.ndarray): The state data for the variables.

        Returns:
            dict: A dictionary where keys are variable indices and values are dysfunction indices.
        """
        logging.info("Computing dysfunction indices for all Markov blankets")
        dysfunction_indices = {}
        num_variables = state_data.shape[1]
        
        for var in range(num_variables):
            blanket = blankets[var]
            mb_data = state_data[:, np.append(var, blanket)]
            
            # Ensure mb_data has an even number of dimensions
            if mb_data.shape[1] % 2 != 0:
                mb_data = np.hstack((mb_data, np.zeros((mb_data.shape[0], 1))))
            
            # Compute mutual information
            mi = estimate_mutual_information(mb_data[:, 0], mb_data[:, 1:])
            
            # Compute entropy of the variable
            h = compute_entropy(mb_data[:, 0])
            
            # Compute dysfunction index
            di = 1 - (mi / h) if h != 0 else 1  # Maximum dysfunction when entropy is zero
            
            dysfunction_indices[var] = di
            logging.debug(f"Computed dysfunction index for variable {var}: {di}")
        
        logging.info("Finished computing all dysfunction indices")
        return dysfunction_indices

    def identify_dmbs(self, dysfunction_indices: dict, threshold: float = 0.5) -> dict:
        """
        Identify dysfunctional Markov blankets (DMBs) based on dysfunction indices.

        Args:
            dysfunction_indices (dict): A dictionary of dysfunction indices.
            threshold (float): The threshold for identifying DMBs.

        Returns:
            dict: A dictionary of DMBs.
        """
        dmbs = {var: idx for var, idx in dysfunction_indices.items() if idx > threshold}
        logging.info("DMBs identified.")
        return dmbs

def analyze_markov_blanket(file_path: str) -> Tuple[dict, dict]:
    """
    Analyze the Markov blanket using the interaction matrix and state data.

    Args:
        file_path (str): The base file path for interaction matrix and state data.

    Returns:
        tuple: Dysfunction indices and DMBs.
    """
    from PyDMB_visualize import (
        visualize_state_data, visualize_dysfunction_indices, visualize_dmbs, visualize_markov_blankets
    )
    
    interaction_matrix = load_data(file_path)
    state_data = load_data(file_path.replace('interaction_matrix', 'state_data'))
    
    logging.debug(f"Interaction matrix shape: {interaction_matrix.shape}")
    logging.debug(f"State data shape: {state_data.shape}")
    
    mb = MarkovBlanket(interaction_matrix)
    blankets = mb.define_blankets()
    dysfunction_indices = mb.compute_dysfunction_indices(blankets, state_data)
    dmbs = mb.identify_dmbs(dysfunction_indices)
    
    os.makedirs('Outputs', exist_ok=True)
    
    save_results(dysfunction_indices, 'Outputs/example_data_dysfunction_indices.csv')
    save_results(dmbs, 'Outputs/example_data_dmbs.csv')
    
    logging.info(f"Saved dysfunction indices to Outputs/example_data_dysfunction_indices.csv")
    logging.info(f"Saved DMBs to Outputs/example_data_dmbs.csv")
    
    visualize_state_data(state_data)
    visualize_dysfunction_indices(dysfunction_indices)
    
    if dmbs:  # Check if dmbs is not empty
        visualize_dmbs(dmbs)
    else:
        logging.warning("No DMBs to visualize.")
    
    visualize_markov_blankets(blankets, len(interaction_matrix))
    
    return dysfunction_indices, dmbs

def compute_dysfunction_index(markov_blanket: 'MarkovBlanket') -> float:
    """
    Compute the dysfunction index for a given Markov blanket.
    
    Args:
        markov_blanket (MarkovBlanket): MarkovBlanket object
    
    Returns:
        float: Dysfunction index
    """
    # Placeholder for actual implementation
    return 0.0
