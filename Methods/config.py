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
