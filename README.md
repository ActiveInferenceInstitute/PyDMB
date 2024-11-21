# PyDMB: Python Dynamic Markov Blankets

A Python framework for analyzing dynamic Markov blankets in complex networks, with a focus on information theory, dysfunction analysis, and perturbation recovery.

## Overview

PyDMB provides tools for:
- Network dynamics simulation and visualization
- Information-theoretic analysis of node relationships
- Markov blanket identification and analysis
- Network dysfunction detection
- Selectability analysis
- Perturbation and recovery analysis

## Structure

The project is organized into two main components:
1. Core Methods (`Methods/`)
2. Simulation Scripts (`Simulation_2_Network_Dynamics/`)

### Simulation Scripts

The simulation pipeline consists of six sequential analysis scripts:

1. `1_Network_Dynamics_Run.py`
   - Generates network structure and simulates dynamics
   - Creates network visualization and animations
   - Outputs structural metrics and dynamic GIFs
   - Provides baseline network analysis

2. `2_Network_Information_Analysis.py`
   - Calculates mutual information between nodes
   - Analyzes network-level information flow
   - Uses multiple MI estimators (Kraskov, Gaussian, Binned)
   - Generates information-theoretic visualizations

3. `3_Markov_Blanket_Analysis.py`
   - Identifies Markov blankets for each node
   - Analyzes blanket structure and dynamics
   - Calculates information flow within blankets
   - Visualizes blanket relationships

4. `4_Dysfunction_Analysis.py`
   - Detects node and network dysfunction
   - Analyzes temporal stability
   - Measures structural integrity
   - Identifies dysfunction patterns

5. `5_Selectability_Analysis.py`
   - Evaluates node selectability
   - Analyzes blanket autonomy
   - Measures hierarchical organization
   - Quantifies selective openness

6. `6_Perturbation_Recovery.py`
   - Tests network resilience
   - Measures recovery dynamics
   - Analyzes perturbation effects
   - Evaluates system stability

### Running the Analysis

Use `Run_All.py` to execute the complete analysis pipeline:

```bash
python Run_All.py
```

This will:
1. Run all scripts in the correct order
2. Handle dependencies between analyses
3. Generate comprehensive output
4. Provide progress tracking

## Installation

```bash
git clone https://github.com/yourusername/PyDMB.git
cd PyDMB
pip install -r requirements.txt
```

## Dependencies

- NumPy
- NetworkX
- Matplotlib
- SciPy
- Pandas
- Seaborn
- tqdm

## Output Structure

```
Simulation_2_Network_Dynamics/
└── Outputs/
    ├── simulation_outputs/
    │   └── simulation_results_*.json
    └── analysis_outputs/
        ├── network_dynamics/
        ├── information_analysis/
        ├── markov_blankets/
        ├── dysfunction_analysis/
        ├── selectability_analysis/
        └── perturbation_recovery/
```

## Contributing

Contributions are welcome! Please read our contributing guidelines and submit pull requests.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this code in your research, please cite:

```bibtex
@software{PyDMB2024,
  author = {Your Name},
  title = {PyDMB: Python Dynamic Markov Blankets},
  year = {2024},
  url = {https://github.com/yourusername/PyDMB}
}
```
