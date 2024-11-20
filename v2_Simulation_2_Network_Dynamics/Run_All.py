import os
import sys
from pathlib import Path
import subprocess
import logging
import time
from typing import List, Tuple
import traceback

# Set up logging first, at module level
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s'
)
logger = logging.getLogger(__name__)

def check_requirements() -> bool:
    """Check if all required packages are installed."""
    required_packages = {
        'numpy': 'numpy',
        'networkx': 'networkx',
        'sklearn': 'scikit-learn',
        'matplotlib': 'matplotlib',
        'seaborn': 'seaborn',
        'tqdm': 'tqdm'
    }
    
    missing_packages = []
    
    for import_name, package_name in required_packages.items():
        try:
            __import__(import_name)
        except ImportError:
            missing_packages.append(package_name)
    
    if missing_packages:
        logger.error("Missing required packages: " + ", ".join(missing_packages))
        logger.error("Please install missing packages using:")
        logger.error(f"pip install {' '.join(missing_packages)}")
        return False
    return True

def setup_logging(logs_dir: Path) -> None:
    """
    Set up logging configuration to use the logs directory.
    
    Args:
        logs_dir (Path): Directory for log files
    """
    logs_dir.mkdir(exist_ok=True)
    
    # Add file handler to the root logger
    file_handler = logging.FileHandler(logs_dir / 'run_all.log')
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(name)s - %(message)s'))
    logging.getLogger().addHandler(file_handler)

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
        
        # Validate script exists
        if not script_path.exists():
            logger.error(f"Script not found: {script_path}")
            return False
        
        # Run the script using the same Python interpreter
        with open(log_file, 'w') as f:
            process = subprocess.Popen(
                [sys.executable, str(script_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1  # Line buffered
            )
            
            # Real-time output processing with error checking
            while True:
                line = process.stdout.readline()
                if not line and process.poll() is not None:
                    break
                if line:
                    # Check for error indicators in output
                    if 'error' in line.lower() or 'exception' in line.lower():
                        logger.error(f"Error detected in {script_path.name}: {line.strip()}")
                    
                    # Write to log file
                    f.write(line)
                    f.flush()
                    # Print to console
                    print(line.rstrip())
                    sys.stdout.flush()
            
            return_code = process.wait()
            
            if return_code != 0:
                logger.error(f"{script_path.name} failed with return code {return_code}")
                return False
            
        execution_time = time.time() - start_time
        logger.info(f"Completed {script_path.name} in {execution_time:.2f} seconds")
        
        return True
        
    except Exception as e:
        logger.error(f"Unexpected error running {script_path.name}: {str(e)}")
        logger.error(traceback.format_exc())
        return False

def validate_outputs(output_dir: Path) -> bool:
    """
    Validate that expected output files exist and are not empty.
    
    Args:
        output_dir (Path): Directory containing output files
        
    Returns:
        bool: True if validation passes, False otherwise
    """
    try:
        if not output_dir.exists():
            logger.error(f"Output directory not found: {output_dir}")
            return False
            
        # Check for expected output files
        expected_dirs = ['simulation_outputs', 'analysis_outputs']
        for dir_name in expected_dirs:
            dir_path = output_dir / dir_name
            if not dir_path.exists():
                logger.error(f"Expected directory not found: {dir_path}")
                return False
                
            # Check if directory contains files
            if not any(dir_path.iterdir()):
                logger.error(f"No files found in {dir_path}")
                return False
                
        return True
        
    except Exception as e:
        logger.error(f"Error validating outputs: {str(e)}")
        return False

def main():
    # Get the directory containing this script
    current_dir = Path(__file__).parent
    logs_dir = current_dir / "logs"
    
    # Setup logging first
    setup_logging(logs_dir)
    
    # Check requirements first
    if not check_requirements():
        sys.exit(1)
        
    # Define the scripts to run in order with their corresponding log files
    scripts_and_logs: List[Tuple[Path, Path]] = [
        (current_dir / "1_Network_Dynamics_Run.py", logs_dir / "script_1.log"),
        (current_dir / "2_Network_Information_Analysis.py", logs_dir / "script_2.log"),
        (current_dir / "3_Markov_Blanket_Analysis.py", logs_dir / "script_3.log"),
        (current_dir / "4_Dysfunction_Analysis.py", logs_dir / "script_4.log"),
        (current_dir / "5_Perturbation_Recovery.py", logs_dir / "script_5.log")
    ]
    
    logger.info("Starting sequential execution of all scripts")
    logger.info("Analysis pipeline:")
    for i, (script, _) in enumerate(scripts_and_logs, 1):
        logger.info(f"{i}. {script.stem.replace('_', ' ').title()}")
    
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
    
    # Validate outputs
    output_dir = current_dir / "Outputs"
    if not validate_outputs(output_dir):
        logger.error("Output validation failed")
        sys.exit(1)
    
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
