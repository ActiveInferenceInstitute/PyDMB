# PyDMB API Reference

## Core Components

### Utilities (`Methods.utilities`)

#### Data Management
- `validate_simulation_data(data: Dict, config: SimulationConfig) -> bool`
  Validates simulation data structure and burn-in handling.

#### Visualization
- `visualize_burn_in_phases(data: Dict, output_path: Path) -> None`
  Creates comprehensive visualization of burn-in and analysis phases.

#### Performance
- `@monitor_performance`
  Decorator for monitoring function execution time and memory usage.

### Configuration (`Methods.config`)

#### Classes
- `SimulationConfig`
  Configuration for simulation parameters with validation.
  - `burn_in_steps: int`
  - `total_steps: int`
  - `analysis_steps: int`

#### Usage
```python
config = SimulationConfig(
    burn_in_steps=10,
    total_steps=200,
    analysis_steps=190
)
``` 