import subprocess
import importlib
import logging
import os
import sys
import shutil
import inspect
import importlib.util

logging.basicConfig(level=logging.INFO)

def clone_and_list_pymdp_methods(repo_url='https://github.com/infer-actively/pymdp'):
    """
    Clone the pymdp repository and list all methods available in the specified submodules,
    including their arguments and docstrings.

    Args:
    - repo_url (str): URL of the pymdp repository.

    Returns:
    - methods (list): A list of dictionaries containing method information.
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
                for attr_name in dir(module):
                    attr = getattr(module, attr_name)
                    if callable(attr) and not attr_name.startswith('_'):
                        try:
                            method_info = {
                                'name': f"pymdp.{submodule}.{attr_name}",
                                'args': str(inspect.signature(attr)),
                                'docstring': inspect.getdoc(attr)
                            }
                            methods.append(method_info)
                        except ValueError:
                            logging.warning(f"Skipping method without valid signature: pymdp.{submodule}.{attr_name}")
            except ModuleNotFoundError as e:
                logging.warning(f"Module pymdp.{submodule} not found: {e}")

        logging.info(f"Retrieved information for {len(methods)} methods from pymdp package")
        return methods

    except subprocess.CalledProcessError as e:
        logging.error(f"Error cloning repository: {e}")
    except Exception as e:
        logging.error(f"An error occurred: {e}")
    
    return None

def get_functions_from_file(file_path):
    spec = importlib.util.spec_from_file_location("module", file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    
    functions = inspect.getmembers(module, inspect.isfunction)
    return [f[0] for f in functions if not f[0].startswith('_')]

if __name__ == "__main__":
    # Delete the existing file if it exists
    if os.path.exists('PyMDP_methods.md'):
        os.remove('PyMDP_methods.md')

    methods = clone_and_list_pymdp_methods()
    if methods is None:
        logging.error("Failed to retrieve methods")
        sys.exit(1)

    # Write methods to PyMDP_methods.md
    with open('PyMDP_methods.md', 'w') as f:
        f.write("# PyMDP Methods\n\n")
        for method in methods:
            f.write(f"## {method['name']}\n\n")
            f.write(f"**Arguments:** {method['args']}\n\n")
            if method['docstring']:
                f.write(f"**Description:**\n{method['docstring']}\n\n")
            f.write("---\n\n")

    logging.info("Methods with details have been written to PyMDP_methods.md")
