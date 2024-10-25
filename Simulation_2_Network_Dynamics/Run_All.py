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
        (current_dir / "1_Network_Dynamics_Run.py", logs_dir / "script_1.log"),
        (current_dir / "2_Network_Information_Analysis.py", logs_dir / "script_2.log"),
        (current_dir / "3_Markov_Blanket_Analysis.py", logs_dir / "script_3.log")
    ]
    
    logger.info("Starting sequential execution of all scripts")
    start_time = time.time()
    
    # Run each script in sequence
    for script_path, log_file in scripts_and_logs:
        if not script_path.exists():
            logger.error(f"Script not found: {script_path}")
            sys.exit(1)
            
        if not run_script(script_path, log_file):
            logger.error(f"Failed to complete {script_path.name}. Stopping execution.")
            sys.exit(1)
    
    total_time = time.time() - start_time
    logger.info(f"All scripts completed successfully in {total_time:.2f} seconds")
    logger.info(f"Individual script logs can be found in: {logs_dir}")

if __name__ == "__main__":
    main()
