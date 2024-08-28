import numpy as np
import logging
import os
from scipy.stats import entropy

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class MarkovBlanket:
    def __init__(self, interaction_matrix):
        """
        Initialize the MarkovBlanket instance with the given interaction matrix.

        Args:
        - interaction_matrix (np.ndarray): The interaction matrix representing the system.
        """
        self.interaction_matrix = interaction_matrix
        logging.info("MarkovBlanket instance created.")

    def define_blankets(self):
        """
        Define the Markov blankets for each variable in the interaction matrix.

        Returns:
        - blankets (dict): A dictionary where keys are variable indices and values are arrays of neighbor indices.
        """
        blankets = {}
        num_variables = len(self.interaction_matrix)
        for i in range(num_variables):
            neighbors = np.where(self.interaction_matrix[i] > 0)[0]
            blankets[i] = neighbors
        logging.info("Blankets defined.")
        return blankets

    def compute_dysfunction_indices(self, blankets, state_data):
        """
        Compute the dysfunction indices for all Markov blankets.

        Args:
        - blankets (dict): A dictionary of Markov blankets.
        - state_data (np.ndarray): The state data for the variables.

        Returns:
        - dysfunction_indices (dict): A dictionary where keys are variable indices and values are dysfunction indices.
        """
        logging.info("Computing dysfunction indices for all Markov blankets")
        dysfunction_indices = {}
        num_variables = state_data.shape[1]
        
        for var in range(num_variables):
            blanket = blankets[var]
            mb_data = state_data[:, np.append(var, blanket)]
            
            # Compute mutual information
            mi = self.mutual_information(mb_data[:, 0], mb_data[:, 1:])
            
            # Compute entropy of the variable
            h = self.entropy(mb_data[:, 0])
            
            # Compute dysfunction index
            di = 1 - (mi / h) if h != 0 else 1  # Maximum dysfunction when entropy is zero
            
            dysfunction_indices[var] = di
            logging.debug(f"Computed dysfunction index for variable {var}: {di}")
        
        logging.info("Finished computing all dysfunction indices")
        return dysfunction_indices

    def mutual_information(self, X, Y):
        """
        Compute the mutual information between X and each column of Y.

        Args:
        - X (np.ndarray): The variable of interest.
        - Y (np.ndarray): The array of other variables.

        Returns:
        - float: The average mutual information.
        """
        mi_values = []
        for i in range(Y.shape[1]):
            c_xy = np.histogram2d(X, Y[:, i], bins=20)[0]
            mi = entropy(c_xy.sum(axis=1)) + entropy(c_xy.sum(axis=0)) - entropy(c_xy.flatten())
            mi_values.append(max(0, mi))  # Ensure non-negative MI
        
        return np.mean(mi_values)

    def entropy(self, X):
        """
        Compute the entropy of the given variable.

        Args:
        - X (np.ndarray): The variable of interest.

        Returns:
        - float: The entropy of the variable.
        """
        c = np.histogram(X, bins=20)[0]
        return entropy(c)

    def identify_dmbs(self, dysfunction_indices, threshold=0.5):
        """
        Identify dysfunctional Markov blankets (DMBs) based on dysfunction indices.

        Args:
        - dysfunction_indices (dict): A dictionary of dysfunction indices.
        - threshold (float): The threshold for identifying DMBs.

        Returns:
        - dmbs (dict): A dictionary of DMBs.
        """
        dmbs = {var: idx for var, idx in dysfunction_indices.items() if idx > threshold}
        logging.info("DMBs identified.")
        return dmbs

def create_example_interaction_matrix(n_nodes=50):
    """
    Create an example interaction matrix with random values.

    Args:
    - n_nodes (int): The number of nodes in the interaction matrix.

    Returns:
    - np.ndarray: The binarized interaction matrix.
    """
    np.random.seed(42)  # for reproducibility
    matrix = np.random.rand(n_nodes, n_nodes)
    np.fill_diagonal(matrix, 1)  # set diagonal to 1
    logging.info("Example interaction matrix created.")
    return (matrix > 0.5).astype(int)  # binarize the matrix

def save_interaction_matrix(file_path, matrix):
    """
    Save the interaction matrix to a file.

    Args:
    - file_path (str): The path to save the file.
    - matrix (np.ndarray): The interaction matrix to save.
    """
    output_dir = os.path.dirname(file_path)
    if not os.path.exists(output_dir):
        logging.warning(f"Directory {output_dir} not found. Creating directory.")
        os.makedirs(output_dir)
        logging.info(f"Directory {output_dir} created.")
    np.save(file_path, matrix)
    logging.info(f"Interaction matrix saved to {file_path}.npy")

def load_data(file_path):
    """
    Load data from a CSV file.

    Args:
    - file_path (str): The path to the CSV file.

    Returns:
    - np.ndarray: The loaded data.
    """
    try:
        data = np.loadtxt(f"{file_path}.csv", delimiter=',')
    except FileNotFoundError:
        logging.error(f"{file_path}.csv not found.")
        raise
    return data

def save_results(results, file_path):
    """
    Save results to a CSV file.

    Args:
    - results (np.ndarray or dict): The results to save.
    - file_path (str): The path to save the file.
    """
    try:
        if np.isscalar(results) or (isinstance(results, (list, np.ndarray)) and len(results) == 0):
            results = np.array([results])  # Convert scalar or empty list/array to 1D array
        elif isinstance(results, dict):
            results = np.array(list(results.items()))  # Convert dict to 2D array
        os.makedirs('Outputs', exist_ok=True)
        np.savetxt(os.path.join('Outputs', file_path), results, delimiter=',', fmt='%s')
        logging.info(f"Results saved to Outputs/{file_path}")
    except Exception as e:
        logging.error(f"Error saving results to Outputs/{file_path}: {str(e)}")

def ensure_directory_exists(directory):
    """
    Ensure that the specified directory exists, creating it if necessary.

    Args:
    - directory (str): The directory path.
    """
    if not os.path.exists(directory):
        logging.warning(f"Directory {directory} not found. Creating directory.")
        os.makedirs(directory)
        logging.info(f"Directory {directory} created.")

def ensure_file_exists(file_path, save_func, *args, **kwargs):
    """
    Ensure that the specified file exists, creating it if necessary.

    Args:
    - file_path (str): The file path.
    - save_func (function): The function to create the file if it does not exist.
    """
    if not os.path.exists(file_path):
        save_func(*args, **kwargs)
        logging.info(f"File created at {file_path}")
    else:
        logging.info(f"File already exists at {file_path}")

def setup_environment(output_dir, file_path):
    """
    Set up the environment by ensuring necessary directories and files exist.

    Args:
    - output_dir (str): The output directory.
    - file_path (str): The base file path for interaction matrix and CSV.

    Returns:
    - np.ndarray: The example interaction matrix.
    """
    ensure_directory_exists(output_dir)
    interaction_matrix_path = f"{file_path}.npy"
    ensure_file_exists(interaction_matrix_path, save_interaction_matrix, file_path, create_example_interaction_matrix(30))
    example_matrix = np.load(interaction_matrix_path)
    
    csv_path = f"{file_path}.csv"
    ensure_file_exists(csv_path, np.savetxt, csv_path, example_matrix, delimiter=',')
    
    return example_matrix

def analyze_markov_blanket(file_path):
    """
    Analyze the Markov blanket using the interaction matrix and state data.

    Args:
    - file_path (str): The base file path for interaction matrix and state data.

    Returns:
    - tuple: Dysfunction indices and DMBs.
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
    
    save_results(dysfunction_indices, 'example_data_dysfunction_indices.csv')
    save_results(dmbs, 'example_data_dmbs.csv')
    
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

def save_and_visualize_interaction_matrix(interaction_matrix):
    """
    Save and visualize the interaction matrix.

    Args:
    - interaction_matrix (np.ndarray): The interaction matrix to save and visualize.
    """
    from PyDMB_visualize import visualize_interaction_matrix, visualize_connectivity
    
    np.save('Outputs/example_interaction_matrix.npy', interaction_matrix)
    logging.info("Example interaction matrix saved to Outputs/example_interaction_matrix.npy")
    visualize_interaction_matrix(interaction_matrix)
    nodes = range(interaction_matrix.shape[0])
    edges = [(i, j) for i in nodes for j in nodes if interaction_matrix[i, j] > 0]
    visualize_connectivity(nodes, edges, title='Example Node Connectivity')

__all__ = [
    'MarkovBlanket',
    'create_example_interaction_matrix',
    'save_interaction_matrix',
    'load_data',
    'save_results',
    'analyze_markov_blanket',
    'ensure_directory_exists',
    'ensure_file_exists',
    'setup_environment',
    'save_and_visualize_interaction_matrix'
]
