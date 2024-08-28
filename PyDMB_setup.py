import subprocess
import sys
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def install_requirements():
    """
    Install the required packages from requirements.txt.
    """
    try:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'])
        logging.info("Successfully installed all required packages.")
    except subprocess.CalledProcessError as e:
        logging.error(f"Error installing requirements: {e}")
        sys.exit(1)

def run_pymdp_pull():
    """
    Run the PyDMB_pull_PyMDP.py script to clone the pymdp repository and list methods.
    """
    try:
        subprocess.check_call([sys.executable, 'PyDMB_pull_PyMDP.py'])
        logging.info("Successfully ran PyDMB_pull_PyMDP.py.")
    except subprocess.CalledProcessError as e:
        logging.error(f"Error running PyDMB_pull_PyMDP.py: {e}")
        sys.exit(1)

def main():
    install_requirements()
    run_pymdp_pull()

if __name__ == "__main__":
    main()
