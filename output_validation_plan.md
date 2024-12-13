# Output Validation Plan

## 1. Directory Structure Validation
- [ ] Confirm existence and permissions of main output directories
  - [ ] Simulation_1_Stuck_State_Landscape/stuck_state_outputs/
  - [ ] Simulation_2_Network_Dynamics/Outputs/
    - [ ] simulation_outputs/
    - [ ] analysis_outputs/

## 2. File Output Validation
### Simulation Outputs
- [ ] Network state files (*.npy)
- [ ] Network parameters (*.json)
- [ ] Simulation metadata

### Analysis Outputs
- [ ] Information analysis results
  - [ ] MI matrices
  - [ ] TE matrices
  - [ ] Temporal analysis
- [ ] Markov blanket analysis
  - [ ] Blanket structures
  - [ ] Blanket dynamics
  - [ ] Hierarchy analysis
- [ ] Dysfunction analysis
  - [ ] Network dysfunction
  - [ ] Blanket dysfunction
  - [ ] Warning signals
- [ ] Selectability analysis
  - [ ] Internal metrics
  - [ ] Coupling analysis
- [ ] Perturbation analysis
  - [ ] Response trajectories
  - [ ] Recovery metrics

## 3. Visualization Quality Check
### General Checks
- [ ] Figure dimensions and DPI (300 DPI standard)
- [ ] Axis labels and titles
- [ ] Color schemes and contrast
- [ ] Legend clarity and placement

### Specific Visualizations
- [ ] Markov Blanket "onion" visualization
  - [ ] Layer separation clarity
  - [ ] Node placement accuracy
  - [ ] Connection visibility
- [ ] Network dynamics plots
  - [ ] Time series continuity
  - [ ] Check for flat lines
  - [ ] Axis scaling
- [ ] Information flow diagrams
  - [ ] Edge weight representation
  - [ ] Node size scaling
  - [ ] Directional indicators

## 4. Data Integrity
- [ ] JSON file formatting
- [ ] NumPy array shapes
- [ ] No missing or corrupted files
- [ ] Consistent naming conventions

## 5. Documentation
- [ ] Update output directory structure in Technical README
- [ ] Add visualization examples
- [ ] Document any found issues
- [ ] Create validation report

## Validation Process
1. Run complete pipeline with sample data
2. Check each output against this checklist
3. Document any discrepancies
4. Fix identified issues
5. Re-run validation after fixes 