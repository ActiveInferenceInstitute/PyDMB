# Import all submodules using absolute imports
from . import PyDMB_download_repos
from . import PyDMB_dysfunction_methods
from . import PyDMB_information_methods
from . import PyDMB_math_methods
from . import PyDMB_package_methods
from . import PyDMB_visualization_methods
from . import PyMDP_markov_blanket_methods
from . import PyMDP_perturbation_methods

# Import specific classes and functions from submodules
from .PyMDP_markov_blanket_methods import MarkovBlanket, analyze_markov_blanket, compute_dysfunction_index
from .PyDMB_math_methods import estimate_mutual_information, compute_entropy, apply_all_MI_measures, calculate_mi_matrix, AlgorithmFactory, calculate_mi, node_pair_mi
from .PyDMB_visualization_methods import create_network_visualization, plot_time_series, visualize_and_save_state_space, visualize_and_save_interaction_matrix, plot_heatmap, plot_dmbs, plot_mi_measures_vs_graph_size, create_summary_plot, visualize_matrices
from .PyDMB_dysfunction_methods import sliding_window_dysfunction, test_dysfunction_significance, calculate_mutual_information, calculate_entropy, identify_dmb
from .PyMDP_perturbation_methods import adaptive_perturbation, apply_perturbation_constraints, recovery_metric, optimize_perturbation, update_gain_matrix, PerturbationStrategy
from .PyDMB_package_methods import install_requirements, run_pymdp_pull, create_tutorial, run_analysis, load_data, save_results, ensure_file_exists, setup_environment
from .PyDMB_download_repos import clone_and_list_methods, process_python_file
from .PyDMB_information_methods import (
    KL_h, threeKL_MI, KSG1_MI, KSG2_MI, BIKSG_MI, Gknn_h, Gknn_MI, Gknnnew_h, Gknnnew_MI,
    disc_cont_MI, Ross_discrete_continuous_MI_estimate, dc_Gknn_h, dc_MI_gknn, dc_MI_gknn2,
    kldirect, kldirect2, multiKLnew, Gao_Mixed_MI, discrete_continuous_MI_estimate,
    Adaptive_MI, Gknnimproved_MI
)

# Define __all__ for easy importing
__all__ = [
    'MarkovBlanket', 'analyze_markov_blanket', 'compute_dysfunction_index',
    'estimate_mutual_information', 'compute_entropy', 'apply_all_MI_measures', 'calculate_mi_matrix',
    'AlgorithmFactory', 'calculate_mi', 'node_pair_mi',
    'visualize_matrices',
    'create_network_visualization', 'plot_time_series', 'visualize_and_save_state_space',
    'visualize_and_save_interaction_matrix', 'plot_heatmap', 'plot_dmbs',
    'plot_mi_measures_vs_graph_size', 'create_summary_plot',
    'sliding_window_dysfunction', 'test_dysfunction_significance',
    'calculate_mutual_information', 'calculate_entropy', 'identify_dmb',
    'adaptive_perturbation', 'apply_perturbation_constraints', 'recovery_metric',
    'optimize_perturbation', 'update_gain_matrix', 'PerturbationStrategy',
    'install_requirements', 'run_pymdp_pull', 'create_tutorial', 'run_analysis',
    'load_data', 'save_results', 'ensure_file_exists', 'setup_environment',
    'clone_and_list_methods', 'process_python_file',
    'KL_h', 'threeKL_MI', 'KSG1_MI', 'KSG2_MI', 'BIKSG_MI', 'Gknn_h', 'Gknn_MI',
    'Gknnnew_h', 'Gknnnew_MI', 'disc_cont_MI', 'Ross_discrete_continuous_MI_estimate',
    'dc_Gknn_h', 'dc_MI_gknn', 'dc_MI_gknn2', 'kldirect', 'kldirect2', 'multiKLnew',
    'Gao_Mixed_MI', 'discrete_continuous_MI_estimate', 'Adaptive_MI', 'Gknnimproved_MI',
]
