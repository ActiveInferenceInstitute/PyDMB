from dataclasses import dataclass
from typing import List

@dataclass
class PerturbationConfig:
    """Configuration class for perturbation analysis."""
    p: float  # Connection probability
    n: int    # Number of nodes
    target_nodes: List[int]  # Nodes to perturb
    type: str  # Type of perturbation ('topology', 'dynamics', 'combined')
    magnitude: float  # Magnitude of perturbation

@dataclass
class SimulationConfig:
    """Configuration for simulation parameters"""
    burn_in_steps: int = 10  # Number of timesteps to discard as burn-in
    total_steps: int = 200   # Total simulation steps (including burn-in)
    analysis_steps: int = 190 # Steps used for analysis (total - burn_in)
