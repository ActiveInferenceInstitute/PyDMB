import subprocess
import importlib
import pkgutil
import logging
import os
import sys
import shutil
import inspect
import importlib.util

logging.basicConfig(level=logging.INFO)

def clone_and_list_pymdp_methods(repo_url='https://github.com/infer-actively/pymdp'):
    """
    Clone the pymdp repository and list all methods available in the specified submodules.

    Args:
    - repo_url (str): URL of the pymdp repository.

    Returns:
    - methods (list): A list of method names available in the specified pymdp submodules.
    """
    try:
        repo_name = repo_url.split('/')[-1]
        if os.path.exists(repo_name):
            shutil.rmtree(repo_name)
        
        # Clone the repository
        subprocess.run(['git', 'clone', repo_url], check=True)
        logging.info(f"Successfully cloned repository from {repo_url}")

        # Add the cloned repository to the system path
        pymdp_path = os.path.join(os.getcwd(), repo_name)
        if pymdp_path not in sys.path:
            sys.path.insert(0, pymdp_path)

        # List of submodules to inspect
        submodules = [
            'agent', 'algos', 'control', 'inference', 
            'learning', 'likelihoods', 'maths', 'task', 'utils'
        ]

        # List all methods in the specified pymdp submodules
        methods = []
        for submodule in submodules:
            try:
                module = importlib.import_module(f'pymdp.{submodule}')
                for attr in dir(module):
                    if callable(getattr(module, attr)):
                        methods.append(f"pymdp.{submodule}.{attr}")
            except ModuleNotFoundError as e:
                logging.warning(f"Module pymdp.{submodule} not found: {e}")

        logging.info(f"Methods available in pymdp package: {methods}")
        return methods

    except subprocess.CalledProcessError as e:
        logging.error(f"Error cloning repository: {e}")
    except Exception as e:
        logging.error(f"An error occurred: {e}")

def get_functions_from_file(file_path):
    spec = importlib.util.spec_from_file_location("module", file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    
    functions = inspect.getmembers(module, inspect.isfunction)
    return [f[0] for f in functions if not f[0].startswith('_')]

if __name__ == "__main__":
    methods = clone_and_list_pymdp_methods()
    if methods is None:
        logging.error("Failed to retrieve methods")
        sys.exit(1)

    # List functions in utils.py after cloning
    repo_path = os.path.join(os.getcwd(), 'pymdp')
    utils_path = os.path.join(repo_path, 'pymdp', 'utils.py')
    if os.path.exists(utils_path):
        functions = get_functions_from_file(utils_path)
        logging.info(f"Functions available in utils.py: {functions}")
    else:
        logging.warning(f"utils.py not found at {utils_path}")

    for method in methods:
        print(method)
