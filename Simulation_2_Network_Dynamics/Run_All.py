import sys
from pathlib import Path
import logging
import time
from typing import List, Tuple
import traceback
import importlib.util
import os

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Analysis scripts in order
ANALYSIS_SCRIPTS = [
    "1_Network_Dynamics_Run.py",
    "2_Network_Information_Analysis.py",
    "3_Markov_Blanket_Analysis.py",
    "4_Dysfunction_Analysis.py",
    "5_Selectability_Analysis.py",
    "6_Perturbation_Recovery.py"
]

def run_script(script_path: Path) -> Tuple[int, float]:
    """Run a single analysis script and return exit code and execution time."""
    try:
        logger.info(f"\n{'='*80}\nRunning {script_path.name}\n{'='*80}")
        start_time = time.time()
        
        # Get absolute path to script
        abs_script_path = script_path.resolve()
        
        # Create module name from script name
        module_name = script_path.stem
        
        # Create spec
        spec = importlib.util.spec_from_file_location(module_name, abs_script_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load script: {script_path}")
            
        # Create module
        module = importlib.util.module_from_spec(spec)
        
        # Set __file__ attribute
        module.__file__ = str(abs_script_path)
        
        # Add script's directory to sys.path temporarily
        original_path = list(sys.path)
        sys.path.insert(0, str(script_path.parent))
        
        try:
            # Execute module
            spec.loader.exec_module(module)
            
            # Run main function if it exists
            if hasattr(module, 'main'):
                exit_code = module.main()
            else:
                logger.warning(f"No main() function found in {script_path.name}")
                exit_code = 0
                
        finally:
            # Restore original sys.path
            sys.path = original_path
            
        execution_time = time.time() - start_time
        logger.info(f"\nCompleted {script_path.name} in {execution_time:.2f} seconds\n{'='*80}\n")
        return exit_code or 0, execution_time
        
    except Exception as e:
        logger.error(f"Error running {script_path.name}: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return 1, 0.0

def main():
    """Run all analysis scripts in sequence."""
    logger.info("\nStarting comprehensive analysis pipeline")
    logger.info(f"Will run {len(ANALYSIS_SCRIPTS)} scripts in sequence:")
    for i, script in enumerate(ANALYSIS_SCRIPTS, 1):
        logger.info(f"{i}. {script}")
    logger.info("\n")
    
    try:
        # Get script directory
        script_dir = Path(__file__).resolve().parent
        
        # Track results
        results = []
        total_start = time.time()
        
        # Run each script
        for script_name in ANALYSIS_SCRIPTS:
            script_path = script_dir / script_name
            if not script_path.exists():
                logger.error(f"Script not found: {script_path}")
                continue
                
            exit_code, exec_time = run_script(script_path)
            results.append({
                'script': script_name,
                'success': exit_code == 0,
                'execution_time': exec_time
            })
            
            # Stop if script fails
            if exit_code != 0:
                logger.error(f"\nAnalysis pipeline stopped due to error in {script_name}")
                break
                
        # Report results
        total_time = time.time() - total_start
        successful = sum(1 for r in results if r['success'])
        
        logger.info("\n" + "="*80)
        logger.info("Analysis Pipeline Summary:")
        logger.info("-" * 40)
        logger.info(f"Total execution time: {total_time:.2f} seconds")
        logger.info(f"Successfully completed: {successful}/{len(results)} scripts")
        logger.info("-" * 40)
        logger.info("\nDetailed Results:")
        
        for result in results:
            status = "✓" if result['success'] else "✗"
            logger.info(f"{status} {result['script']:<30} {result['execution_time']:.2f}s")
        
        logger.info("=" * 80 + "\n")
        
        return 0 if successful == len(results) else 1
        
    except Exception as e:
        logger.error(f"\nFatal error in analysis pipeline: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return 1

if __name__ == "__main__":
    sys.exit(main())
