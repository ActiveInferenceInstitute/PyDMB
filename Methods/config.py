from dataclasses import dataclass, field
from typing import Dict, List, Optional
from pathlib import Path

def get_default_output_structure() -> Dict[str, List[str]]:
    """Factory function for default output structure."""
    return {
        'simulation_outputs': ['visualizations'],
        'analysis_outputs': [
            'mutual_information',
            'markov_blanket',
            'dysfunction',
            'perturbation'
        ]
    }

@dataclass
class AnalysisConfig:
    """Global configuration for analysis pipeline."""
    # Simulation parameters
    burn_in_steps: int = 10
    total_steps: int = 200
    analysis_steps: int = 190
    
    # Network parameters
    node_counts: List[int] = field(default_factory=lambda: [10])
    connectivity_fractions: List[float] = field(default_factory=lambda: [0.1, 0.3])
    
    # Analysis parameters
    mi_window_size: int = 20
    mb_threshold: float = 0.1
    dysfunction_threshold: float = 0.5
    
    # Visualization settings
    plot_dpi: int = 300
    figure_size: tuple = (12, 8)
    
    # Output structure
    output_structure: Dict[str, List[str]] = field(
        default_factory=get_default_output_structure
    )
    
    def validate(self) -> bool:
        """Validate configuration parameters."""
        try:
            assert self.burn_in_steps >= 0
            assert self.total_steps > self.burn_in_steps
            assert self.analysis_steps == self.total_steps - self.burn_in_steps
            return True
        except AssertionError:
            return False

@dataclass
class PerturbationConfig:
    """Configuration for perturbation analysis."""
    p: float  # Connection probability
    n: int    # Number of nodes
    target_nodes: List[int] = field(default_factory=list)
    type: str = 'topology'  # 'topology', 'dynamics', or 'combined'
    magnitude: float = 0.1
    seed: int = 773

@dataclass
class SimulationConfig:
    """Configuration for simulation parameters."""
    burn_in_steps: int = 10
    total_steps: int = 200
    analysis_steps: int = 190
    
    def validate(self) -> bool:
        """Validate simulation parameters."""
        try:
            assert self.burn_in_steps >= 0
            assert self.total_steps > self.burn_in_steps
            assert self.analysis_steps == self.total_steps - self.burn_in_steps
            return True
        except AssertionError:
            return False

@dataclass
class NetworkConfig:
    """Configuration for network parameters."""
    node_counts: List[int] = field(default_factory=lambda: [10])
    connectivity_fractions: List[float] = field(default_factory=lambda: [0.1, 0.3])
    seed: int = 773
    
    def validate(self) -> bool:
        """Validate network parameters."""
        try:
            assert all(n > 0 for n in self.node_counts)
            assert all(0 < p < 1 for p in self.connectivity_fractions)
            return True
        except AssertionError:
            return False
