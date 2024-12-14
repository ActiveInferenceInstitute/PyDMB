import sys
from pathlib import Path
import logging
import time
import importlib.util

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Analysis scripts in order
SCRIPTS = [
    "1_Network_Dynamics_Run.py",
    "2_Network_Information_Analysis.py", 
    "3_Markov_Blanket_Analysis.py",
    "4_Dysfunction_Analysis.py",
    "5_Selectability_Analysis.py",
    "6_Perturbation_Recovery.py"
]

def main():
    """Run all analysis scripts sequentially."""
    script_dir = Path(__file__).resolve().parent
    
    # Create output directory
    output_dir = script_dir / "Outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Run each script
    for script in SCRIPTS:
        script_path = script_dir / script
        if not script_path.exists():
            logger.error(f"Script not found: {script_path}")
            return 1
            
        logger.info(f"\nRunning {script}")
        start_time = time.time()
        
        try:
            # Import and run script
            spec = importlib.util.spec_from_file_location(script_path.stem, script_path)
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                sys.modules[script_path.stem] = module  # Add to sys.modules
                spec.loader.exec_module(module)
                
                if hasattr(module, 'main'):
                    result = module.main()
                    if result is not None and result != 0:  # Check for non-zero return
                        logger.error(f"Error running {script}")
                        return 1
                        
                exec_time = time.time() - start_time
                logger.info(f"Completed {script} in {exec_time:.2f} seconds")
                
        except Exception as e:
            logger.error(f"Error in {script}: {str(e)}")
            return 1
            
    logger.info("\nAll scripts completed successfully")
    return 0

if __name__ == "__main__":
    sys.exit(main())
