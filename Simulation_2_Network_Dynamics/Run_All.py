import os
import sys
from pathlib import Path
import subprocess
import logging
import time

# Set up logging for Run_All.py
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('run_all.log')
    ]
)
logger = logging.getLogger(__name__)

def run_script(script_path: Path, log_file: Path) -> bool:
    """
    Run a Python script and return True if successful, False otherwise.
    
    Args:
        script_path (Path): Path to the Python script to run
        log_file (Path): Path to the log file for this script
        
    Returns:
        bool: True if script ran successfully, False otherwise
    """
    try:
        logger.info(f"Starting {script_path.name}")
        start_time = time.time()
        
        # Run the script using the same Python interpreter
        # Redirect stderr to stdout to capture all output
        with open(log_file, 'w') as f:
            process = subprocess.Popen(
                [sys.executable, str(script_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1  # Line buffered
            )
            
            # Real-time output processing
            while True:
                line = process.stdout.readline()
                if not line and process.poll() is not None:
                    break
                if line:
                    # Write to log file
                    f.write(line)
                    f.flush()
                    # Print to console
                    print(line.rstrip())
                    sys.stdout.flush()
            
            return_code = process.wait()
            
        execution_time = time.time() - start_time
        logger.info(f"Completed {script_path.name} in {execution_time:.2f} seconds")
        
        return return_code == 0
        
    except Exception as e:
        logger.error(f"Unexpected error running {script_path.name}: {str(e)}")
        return False

def main():
    # Get the directory containing this script
    current_dir = Path(__file__).parent
    
    # Create logs directory if it doesn't exist
    logs_dir = current_dir / "logs"
    logs_dir.mkdir(exist_ok=True)
    
    # Define the scripts to run in order with their corresponding log files
    scripts_and_logs = [
        # Network simulation and basic analysis
        (current_dir / "1_Network_Dynamics_Run.py", logs_dir / "script_1.log"),
        
        # Information theoretic analysis
        (current_dir / "2_Network_Information_Analysis.py", logs_dir / "script_2.log"),
        
        # Markov blanket analysis
        (current_dir / "3_Markov_Blanket_Analysis.py", logs_dir / "script_3.log"),
        
        # Dysfunction analysis
        (current_dir / "4_Dysfunction_Analysis.py", logs_dir / "script_4.log"),
        
        # Perturbation and recovery analysis
        (current_dir / "5_Perturbation_Recovery.py", logs_dir / "script_5.log")
    ]
    
    logger.info("Starting sequential execution of all scripts")
    logger.info("Analysis pipeline:")
    logger.info("1. Network Dynamics Simulation")
    logger.info("2. Network Information Analysis")
    logger.info("3. Markov Blanket Analysis")
    logger.info("4. Dysfunction Analysis")
    logger.info("5. Perturbation Recovery Analysis")
    
    start_time = time.time()
    
    # Run each script in sequence
    for script_path, log_file in scripts_and_logs:
        if not script_path.exists():
            logger.error(f"Script not found: {script_path}")
            sys.exit(1)
            
        logger.info(f"\nExecuting: {script_path.name}")
        logger.info(f"Log file: {log_file}")
        
        if not run_script(script_path, log_file):
            logger.error(f"Failed to complete {script_path.name}. Stopping execution.")
            sys.exit(1)
        
        logger.info(f"Successfully completed: {script_path.name}")
    
    total_time = time.time() - start_time
    logger.info(f"\nAll scripts completed successfully in {total_time:.2f} seconds")
    logger.info(f"Individual script logs can be found in: {logs_dir}")
    
    # Print summary of outputs
    logger.info("\nOutput Summary:")
    output_dir = current_dir / "Outputs" / "analysis_outputs"
    if output_dir.exists():
        for p_dir in output_dir.glob("p*_n*"):
            logger.info(f"\nNetwork configuration: {p_dir.name}")
            for analysis_dir in p_dir.iterdir():
                if analysis_dir.is_dir():
                    n_files = len(list(analysis_dir.glob("**/*")))
                    logger.info(f"- {analysis_dir.name}: {n_files} files")

if __name__ == "__main__":
    main()
