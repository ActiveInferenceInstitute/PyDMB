import os
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

import logging
import time
from Methods.config import SimulationConfig
from Methods.utilities import (
    check_requirements,
    setup_logging,
    run_script,
    summarize_burn_in_effects,
    generate_burn_in_report
)
from Methods.analysis_utils import (
    extract_simulation_params,
    load_and_validate_data,
    create_analysis_directories,
    save_analysis_results,
    convert_to_serializable,
    aggregate_analysis_results
)

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Create global simulation config
SIM_CONFIG = SimulationConfig(
    burn_in_steps=10,
    total_steps=200,
    analysis_steps=190
)

def ensure_directories(base_dir: Path) -> None:
    """Ensure all required directories exist."""
    # Core directories only - analysis directories will be created as needed
    dirs = [
        base_dir / "Outputs/simulation_outputs",
        base_dir / "logs"
    ]
    
    # Create core directories
    for dir_path in dirs:
        dir_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Ensured directory exists: {dir_path}")
    
    # Create base analysis directory
    analysis_base = base_dir / "Outputs/analysis_outputs"
    analysis_base.mkdir(parents=True, exist_ok=True)

def run_analysis_pipeline(input_dir: Path, output_dir: Path) -> None:
    """Run complete analysis pipeline."""
    try:
        # Get simulation files
        sim_files = list(input_dir.glob("simulation_results_*.json"))
        if not sim_files:
            logger.error("No simulation files found")
            return
            
        for sim_file in sim_files:
            try:
                # Extract parameters and load data
                params = extract_simulation_params(sim_file)
                node_values, graph_matrix, data = load_and_validate_data(sim_file)
                
                # Create directories
                dirs = create_analysis_directories(output_dir, params['p'], params['n'])
                
                # Run analyses
                mi_results = run_mi_analysis(node_values, dirs['mi'])
                mb_results = run_mb_analysis(node_values, graph_matrix, dirs['mb'])
                dysfunction_results = run_dysfunction_analysis(
                    node_values, graph_matrix, mb_results, dirs['dysfunction']
                )
                
                # Save results
                for name, results in [
                    ('mi', mi_results),
                    ('mb', mb_results),
                    ('dysfunction', dysfunction_results)
                ]:
                    save_analysis_results(
                        results,
                        dirs[name] / f"{name}_analysis.json"
                    )
                    
            except Exception as e:
                logger.error(f"Error processing {sim_file}: {str(e)}")
                continue
                
    except Exception as e:
        logger.error(f"Error in analysis pipeline: {str(e)}")

def cleanup_empty_directories(base_dir: Path) -> None:
    """Remove empty directories after analysis."""
    try:
        for dir_path in base_dir.rglob('*'):
            if dir_path.is_dir():
                # Check if directory is empty (no files and no non-empty subdirectories)
                has_files = any(dir_path.iterdir())
                if not has_files:
                    dir_path.rmdir()
                    logger.info(f"Removed empty directory: {dir_path}")
    except Exception as e:
        logger.error(f"Error cleaning up directories: {str(e)}")

def main():
    """Main function to run all analysis scripts in sequence."""
    if not check_requirements():
        return
    
    # Setup directories
    current_dir = Path(__file__).parent
    ensure_directories(current_dir)
    
    logs_dir = current_dir / "logs"
    setup_logging(logs_dir)
    
    # Define script order with dependencies
    scripts = [
        ("1_Network_Dynamics_Run.py", []),  # No dependencies
        ("2_Network_Information_Analysis.py", ["1_Network_Dynamics_Run.py"]),
        ("3_Markov_Blanket_Analysis.py", ["1_Network_Dynamics_Run.py"]),
        ("4_Dysfunction_Analysis.py", ["1_Network_Dynamics_Run.py", "3_Markov_Blanket_Analysis.py"]),
        ("5_Perturbation_Recovery.py", ["1_Network_Dynamics_Run.py", "4_Dysfunction_Analysis.py"])
    ]
    
    logger.info("Starting sequential execution of all scripts")
    logger.info(f"Using simulation config: burn_in={SIM_CONFIG.burn_in_steps}, "
               f"total_steps={SIM_CONFIG.total_steps}, "
               f"analysis_steps={SIM_CONFIG.analysis_steps}")
    
    # Run scripts
    total_start_time = time.time()
    successful_scripts = []
    failed_scripts = []
    
    for script, dependencies in scripts:
        script_path = current_dir / script
        if not script_path.exists():
            logger.error(f"Script not found: {script_path}")
            failed_scripts.append(script)
            continue
            
        # Check dependencies
        if not all(dep in successful_scripts for dep in dependencies):
            logger.error(f"Dependencies not met for {script}")
            failed_scripts.append(script)
            continue
            
        logger.info(f"\nExecuting: {script}")
        success, execution_time = run_script(script_path, logs_dir, SIM_CONFIG)
        
        if success:
            successful_scripts.append(script)
            logger.info(f"Successfully completed: {script} in {execution_time:.2f}s")
        else:
            failed_scripts.append(script)
            logger.error(f"Failed to complete {script}")
            break
    
    # Cleanup empty directories
    cleanup_empty_directories(current_dir / "Outputs")
    
    # Generate burn-in analysis report
    output_dir = current_dir / "Outputs"
    if output_dir.exists():
        try:
            report = generate_burn_in_report(output_dir, SIM_CONFIG)
            if report and report["validation_results"]:
                logger.info("\nBurn-in Analysis Summary:")
                for result in report["validation_results"]:
                    status = "✓" if result["valid"] else "✗"
                    logger.info(f"{status} {result['file']}: {result['message']}")
            else:
                logger.warning("No burn-in analysis results available")
        except Exception as e:
            logger.error(f"Error generating burn-in report: {str(e)}")
    
    total_time = time.time() - total_start_time
    logger.info(f"\nAll scripts completed in {total_time:.2f} seconds")
    
    # Print detailed summary
    logger.info("\nExecution Summary:")
    logger.info(f"Total scripts: {len(scripts)}")
    logger.info(f"Successful: {len(successful_scripts)}")
    logger.info(f"Failed: {len(failed_scripts)}")
    
    if failed_scripts:
        logger.info("\nFailed scripts:")
        for script in failed_scripts:
            logger.info(f"  - {script}")
            
    if successful_scripts:
        logger.info("\nSuccessful scripts:")
        for script in successful_scripts:
            logger.info(f"  - {script}")

if __name__ == "__main__":
    main()
