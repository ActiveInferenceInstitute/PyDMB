# PyDMB: Dysfunctional Markov Blankets Framework

## Overview
PyDMB is a Python package designed for analyzing Dysfunctional Markov Blankets (DMBs) as described in the accompanying paper "Dysfunctional Markov Blankets: From Stuck States to Adaptive Perturbations" (DOI: 10.1101/2024.06.03.543046v1). PyDMB builds on PyMDP where possible, offering a comprehensive framework for identifying, quantifying, and addressing dysfunction in complex adaptive systems in terms of information flow across networks. The package aims to emphasize interpretability, efficiency, extensibility, and robust logging.

## Key Features
- **DMB Identification:** Efficient algorithms for detecting dysfunctional Markov blankets.
- **Dysfunction Index Calculation:** Tools for quantifying the degree of dysfunction in a system.
- **Adaptive Perturbation Design:** Methods for suggesting interventions to restore system functionality.
- **Comprehensive Logging:** Detailed logging for debugging and analysis.
- **Visualization Tools:** Built-in tools for visualizing DMBs and their dynamics.
- **Extensible Architecture:** Can we extend the framework with many custom algorithms and components?
- **Integration with Existing Libraries:** Integration with PyMDP, NumPy, SciPy, NetworkX, etc.
- **Validation and Testing:** We aim to have a comprehensive testing suite.

## Core Components
1. **DMB Analysis:** Define and analyze the structure and dynamics of Markov blankets using the `MarkovBlanket` class in `PyDMB_utils.py`.
2. **Dysfunction Index:** Algorithms for calculating the dysfunction index using the `compute_dysfunction_index` method in the `MarkovBlanket` class.
3. **Adaptive Perturbations:** Tools for designing and applying adaptive perturbations.
4. **Utility Functions:** Helper functions for common tasks such as `create_example_interaction_matrix`, `save_interaction_matrix`, `load_data`, `save_results`, `ensure_directory_exists`, `ensure_file_exists`, and `setup_environment` in `PyDMB_utils.py`.
5. **Visualization Tools:** Functions for visualizing states, dysfunction indices, and perturbations using `PyDMB_visualize.py`.
6. **Information Flow Quantification:** Functions for calculating mutual information and entropy.
7. **Simulation Studies:** Tools for conducting simulation studies to validate the framework.
8. **Data Management and Reproducibility:** Tools for ensuring reproducibility using Git, Docker, and Jupyter Notebooks.

## Current Functions
- **Install Requirements:** Install the required packages listed in `requirements.txt` using the `install_requirements` function in `PyDMB_setup.py`.
- **Clone PyMDP:** Clone the PyMDP repository, a more general Active Inference discrete time agent-based modeling framework, and list all functions and their inputs/descriptions using `PyDMB_pull_PyMDP.py`.
- **Stuck States on Static and Dynamic Landscapes:** Analyze static and dynamic 2-well free energy landscapes using `PyDMB_local_stuck_state.py` and `PyDMB_stuck_state_dynamic_landscape.py`.
- **Example Generation and Initial Analysis of Markov Blankets:** Demonstrate various features of the framework with `PyDMB_example.py` (not complete/rigorous with respect to the paper yet).
- **Utility and Visualization Functions:** Provide useful functions for analysis and visualization in `PyDMB_utils.py` and `PyDMB_visualize.py`.

## Usage
PyDMB is designed for researchers, data scientists, and engineers working on complex adaptive systems, neuroscience, and systems biology. It provides a user-friendly interface and detailed documentation to facilitate its use in both academic and industrial settings.

## Installation
To install PyDMB, follow these steps:
1. Clone the repository:
    ```bash
    git clone https://github.com/ActiveInferenceInstitute/pydmb.git
    cd pydmb
    ```
2. Set up a virtual environment:
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use: venv\Scripts\activate
    ```
3. Run the setup script:
    ```bash
    python PyDMB_setup.py
    ```