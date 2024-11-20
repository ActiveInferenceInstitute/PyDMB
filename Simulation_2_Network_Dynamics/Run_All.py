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

def main():
    """Main function to run all analysis scripts in sequence."""
    if not check_requirements():
        return
    
    # Setup
    current_dir = Path(__file__).parent
    logs_dir = current_dir / "logs"
    logs_dir.mkdir(exist_ok=True)
    
    setup_logging(logs_dir)
    
    # Define script order
    scripts = [
        "1_Network_Dynamics_Run.py",
        "2_Network_Information_Analysis.py",
        "3_Markov_Blanket_Analysis.py",
        "4_Dysfunction_Analysis.py",
        "5_Perturbation_Recovery.py"
    ]
    
    logger.info("Starting sequential execution of all scripts")
    logger.info(f"Using simulation config: burn_in={SIM_CONFIG.burn_in_steps}, "
               f"total_steps={SIM_CONFIG.total_steps}, "
               f"analysis_steps={SIM_CONFIG.analysis_steps}")
    
    # Run scripts
    total_start_time = time.time()
    successful_scripts = []
    
    for script in scripts:
        script_path = current_dir / script
        logger.info(f"\nExecuting: {script}")
        success, execution_time = run_script(script_path, logs_dir, SIM_CONFIG)
        
        if success:
            successful_scripts.append(script)
            logger.info(f"Successfully completed: {script}")
        else:
            logger.error(f"Failed to complete {script}. Stopping execution.")
            break
    
    # Generate burn-in analysis report
    output_dir = current_dir / "Outputs"
    if output_dir.exists():
        report = generate_burn_in_report(output_dir, SIM_CONFIG)
        
        if report:
            logger.info("\nBurn-in Analysis Summary:")
            for result in report["validation_results"]:
                status = "✓" if result["valid"] else "✗"
                logger.info(f"{status} {result['file']}: {result['message']}")
    
    total_time = time.time() - total_start_time
    logger.info(f"\nAll scripts completed in {total_time:.2f} seconds")

if __name__ == "__main__":
    main()
