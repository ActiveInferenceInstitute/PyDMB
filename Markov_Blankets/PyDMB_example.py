import numpy as np
import logging
import networkx as nx
import sys
import os

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PyDMB_utils import (
    setup_environment, analyze_markov_blanket, save_and_visualize_interaction_matrix
)
from PyDMB_visualize import (
    log_dysfunction_indices, log_dysfunctional_markov_blankets, plot_dmbs_safely,
    visualize_matrices
)

# Configure logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

def main():
    file_path = 'Outputs/example_data'
    example_matrix = setup_environment('Outputs', file_path)
    
    dysfunction_indices, dmbs = analyze_markov_blanket(file_path)
    log_dysfunction_indices(dysfunction_indices)
    log_dysfunctional_markov_blankets(dmbs)
    plot_dmbs_safely(dmbs)
    visualize_matrices([example_matrix], ['Example Matrix'])
    
    interaction_matrix = example_matrix.copy()
    logging.info("Example interaction matrix created using the same connectivity as example_matrix.")
    save_and_visualize_interaction_matrix(interaction_matrix)

if __name__ == "__main__":
    main()
