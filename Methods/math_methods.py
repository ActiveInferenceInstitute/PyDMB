import numpy as np
import logging
import os
from typing import Callable, Any, Dict, List, Tuple
import networkx as nx
from sklearn.feature_selection import mutual_info_regression
from sklearn.preprocessing import KBinsDiscretizer

logger = logging.getLogger(__name__)

def create_example_interaction_matrix(n_nodes: int = 50) -> np.ndarray:
    """Create an example interaction matrix with random values."""
    np.random.seed(42)
    matrix = np.random.rand(n_nodes, n_nodes)
    np.fill_diagonal(matrix, 1)
    logging.info("Example interaction matrix created.")
    return (matrix > 0.5).astype(int)

def save_interaction_matrix(file_path: str, matrix: np.ndarray) -> None:
    """Save the interaction matrix to a file."""
    output_dir = os.path.dirname(file_path)
    os.makedirs(output_dir, exist_ok=True)
    np.save(file_path, matrix)
    logging.info(f"Interaction matrix saved to {file_path}.npy")

def calculate_covariance_matrix(data: np.ndarray) -> np.ndarray:
    """Calculate the covariance matrix for the given data."""
    return np.cov(data, rowvar=False)

def calculate_correlation_matrix(data: np.ndarray) -> np.ndarray:
    """Calculate the correlation matrix for the given data."""
    return np.corrcoef(data, rowvar=False)

def calculate_eigenvalues(matrix: np.ndarray) -> np.ndarray:
    """Calculate the eigenvalues of the given matrix."""
    return np.linalg.eigvals(matrix)

def calculate_eigenvectors(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Calculate the eigenvalues and eigenvectors of the given matrix."""
    return np.linalg.eig(matrix)

def matrix_multiplication(matrix1: np.ndarray, matrix2: np.ndarray) -> np.ndarray:
    """Perform matrix multiplication."""
    return np.dot(matrix1, matrix2)

def matrix_inverse(matrix: np.ndarray) -> np.ndarray:
    """Calculate the inverse of the given matrix."""
    return np.linalg.inv(matrix)

def matrix_determinant(matrix: np.ndarray) -> float:
    """Calculate the determinant of the given matrix."""
    return np.linalg.det(matrix)

def matrix_trace(matrix: np.ndarray) -> float:
    """Calculate the trace of the given matrix."""
    return np.trace(matrix)

def matrix_rank(matrix: np.ndarray) -> int:
    """Calculate the rank of the given matrix."""
    return np.linalg.matrix_rank(matrix)

def solve_linear_system(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve the linear system Ax = b."""
    return np.linalg.solve(A, b)

def calculate_matrix_norm(matrix: np.ndarray, ord: Any = None) -> float:
    """Calculate the norm of the given matrix."""
    return np.linalg.norm(matrix, ord=ord)

def calculate_vector_norm(vector: np.ndarray, ord: Any = None) -> float:
    """Calculate the norm of the given vector."""
    return np.linalg.norm(vector, ord=ord)

def calculate_matrix_condition_number(matrix: np.ndarray) -> float:
    """Calculate the condition number of the given matrix."""
    return np.linalg.cond(matrix)

def calculate_matrix_pseudoinverse(matrix: np.ndarray) -> np.ndarray:
    """Calculate the Moore-Penrose pseudoinverse of the given matrix."""
    return np.linalg.pinv(matrix)

def calculate_matrix_power(matrix: np.ndarray, n: int) -> np.ndarray:
    """Calculate the n-th power of the given matrix."""
    return np.linalg.matrix_power(matrix, n)

def calculate_matrix_exponential(matrix: np.ndarray) -> np.ndarray:
    """Calculate the matrix exponential of the given matrix."""
    return np.linalg.expm(matrix)

def calculate_matrix_logarithm(matrix: np.ndarray) -> np.ndarray:
    """Calculate the matrix logarithm of the given matrix."""
    return np.linalg.logm(matrix)

def calculate_matrix_sine(matrix: np.ndarray) -> np.ndarray:
    """Calculate the matrix sine of the given matrix."""
    return np.sin(matrix)

def calculate_matrix_cosine(matrix: np.ndarray) -> np.ndarray:
    """Calculate the matrix cosine of the given matrix."""
    return np.cos(matrix)

def calculate_matrix_tangent(matrix: np.ndarray) -> np.ndarray:
    """Calculate the matrix tangent of the given matrix."""
    return np.tan(matrix)

def calculate_mi(X: np.ndarray, Y: np.ndarray, method: str = 'ksg') -> float:
    """
    Calculate mutual information between X and Y using the specified method.

    Args:
        X (np.ndarray): First variable array.
        Y (np.ndarray): Second variable array.
        method (str): The mutual information estimation method to use.

    Returns:
        float: The estimated mutual information.
    """
    from .PyDMB_information_methods import estimate_mutual_information  # Corrected import
    return estimate_mutual_information(X, Y, method)

def compute_entropy(X: np.ndarray) -> float:
    from .PyDMB_information_methods import compute_entropy  # Local import to prevent circular dependency
    return compute_entropy(X)

def apply_all_MI_measures(G: nx.Graph) -> dict:
    from .PyDMB_information_methods import apply_all_MI_measures  # Local import to prevent circular dependency
    return apply_all_MI_measures(G)

def calculate_mi_matrix(G: nx.Graph, method: str = 'ksg') -> Dict[str, np.ndarray]:
    """
    Calculate the Mutual Information matrix for the given graph G using specified MI estimation methods.

    Args:
        G (nx.Graph): The input graph with simulation traces attached to each node.
        method (str): The mutual information estimation method to use.

    Returns:
        Dict[str, np.ndarray]: A dictionary mapping method names to their corresponding MI matrices.
    """
    from .PyDMB_information_methods import estimate_mutual_information  # Corrected import

    nodes = list(G.nodes())
    n_nodes = len(nodes)
    mi_matrix = np.zeros((n_nodes, n_nodes))

    logging.info(f"Calculating Mutual Information matrix using method: {method}")

    for i in range(n_nodes):
        for j in range(i, n_nodes):
            node_i = nodes[i]
            node_j = nodes[j]
            try:
                X = np.array(G.nodes[node_i]['trace'])
                Y = np.array(G.nodes[node_j]['trace'])
                mi = estimate_mutual_information(X, Y, method=method)
                mi_matrix[i, j] = mi
                mi_matrix[j, i] = mi  # Symmetric matrix
                logging.info(f"MI between Node {node_i} and Node {node_j}: {mi}")
            except Exception as e:
                mi_matrix[i, j] = np.nan
                mi_matrix[j, i] = np.nan
                logging.error(f"Error calculating MI between Node {node_i} and Node {node_j}: {e}")

    return mi_matrix

def node_pair_mi(G: nx.Graph, node1: int, node2: int, method: str = 'ksg') -> float:
    """
    Calculate the Mutual Information between two specific nodes.

    Args:
        G (nx.Graph): The input graph with simulation traces attached to each node.
        node1 (int): The first node.
        node2 (int): The second node.
        method (str): The mutual information estimation method to use.

    Returns:
        float: The estimated mutual information between node1 and node2.
    """
    from .PyDMB_information_methods import estimate_mutual_information  # Corrected import

    try:
        X = np.array(G.nodes[node1]['trace'])
        Y = np.array(G.nodes[node2]['trace'])
        mi = estimate_mutual_information(X, Y, method=method)
        logging.info(f"MI between Node {node1} and Node {node2}: {mi}")
        return mi
    except Exception as e:
        logging.error(f"Error calculating MI between Node {node1} and Node {node2}: {e}")
        return np.nan

def calculate_mutual_information(x: np.ndarray, y: np.ndarray) -> float:
    """
    Calculate mutual information between two continuous variables.

    Args:
        x (np.ndarray): First variable array.
        y (np.ndarray): Second variable array.

    Returns:
        float: Estimated mutual information.
    """
    try:
        # Reshape for sklearn functions
        x_reshaped = x.reshape(-1, 1)
        y = y  # Target variable

        # Calculate MI using mutual_info_regression
        mi = mutual_info_regression(x_reshaped, y, discrete_features=False)[0]
        logger.debug(f"Calculated MI between variables: {mi}")
        return mi
    except Exception as e:
        logger.error(f"Error calculating mutual information: {e}")
        return np.nan

class AlgorithmFactory:
    """Factory class to create algorithm instances based on specified algorithms."""

    @staticmethod
    def get_algorithm(name: str) -> Callable:
        """
        Retrieve the algorithm function by name.

        Args:
            name (str): The name of the algorithm.

        Returns:
            Callable: The corresponding algorithm function.

        Raises:
            ValueError: If the algorithm name is not recognized.
        """
        algorithms = {
            "kl_entropy": kl_entropy,
            "three_kl_mutual_information": three_kl_mutual_information,
            "ksg1_mutual_information": ksg1_mutual_information,
            "ksg2_mutual_information": ksg2_mutual_information,
            "biksg_mutual_information": biksg_mutual_information,
            "gknn_mutual_information": gknn_mutual_information,
            "gknnnew_mutual_information": gknnnew_mutual_information,
            "discrete_continuous_mutual_information": discrete_continuous_mutual_information,
            "ross_discrete_continuous_mutual_information": ross_discrete_continuous_mutual_information,
            "dc_gknn_entropy": dc_gknn_entropy,
            "dc_mi_gknn": dc_mi_gknn,
            "dc_mi_gknn2": dc_mi_gknn2,
            "kldirect": kldirect,
            "kldirect2": kldirect2,
            "multi_kl_new": multi_kl_new,
            "gao_mixed_mutual_information": gao_mixed_mutual_information,
            "discrete_continuous_mi_estimate": discrete_continuous_mi_estimate,
            "adaptive_mutual_information": adaptive_mutual_information,
            "gknnimproved_mutual_information": gknnimproved_mutual_information
        }

        if name in algorithms:
            return algorithms[name]
        else:
            raise ValueError(f"Algorithm '{name}' is not recognized.")

