import subprocess
import importlib
import logging
import os
import sys
import shutil
import inspect
import importlib.util
import argparse

# Set up logging to output to both file and console
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[
                        logging.FileHandler("download_repos.log"),
                        logging.StreamHandler()
                    ])

REPOS = {
    'knn_mi': ('https://github.com/LucienNi1995/Estimating-Mutual-Information-using-kNN.git', 'Estimating-Mutual-Information-using-kNN'),
    'pymdp': ('https://github.com/infer-actively/pymdp.git', 'pymdp')
}

def clone_and_list_methods(repo_url, repo_name):
    """
    Clone the repository and list all methods, classes, and functions available in the specified modules,
    including their arguments and docstrings.

    Args:
    - repo_url (str): URL of the repository.
    - repo_name (str): Name of the repository (folder name after cloning).

    Returns:
    - entities (list): A list of dictionaries containing entity information.
    """
    try:
        # Delete existing repo folder if it exists
        repo_path = os.path.join(os.getcwd(), repo_name)
        if os.path.exists(repo_path):
            shutil.rmtree(repo_path)
            logging.info(f"Deleted existing repository folder: {repo_name}")
        
        # Clone the repository
        logging.info(f"Cloning repository: {repo_url}")
        subprocess.run(['git', 'clone', repo_url], check=True, capture_output=True, text=True)
        logging.info(f"Successfully cloned repository from {repo_url}")

        # Add the cloned repository to the system path
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)

        # List all methods, classes, and functions in the repository
        entities = []
        
        # Process all Python files in the repository (including subdirectories)
        for root, dirs, files in os.walk(repo_path):
            for file in files:
                if file.endswith('.py'):
                    file_path = os.path.join(root, file)
                    entities.extend(process_python_file(file_path, repo_name))

        logging.info(f"Retrieved information for {len(entities)} entities from {repo_name}")
        return entities

    except subprocess.CalledProcessError as e:
        logging.error(f"Error cloning repository: {e.stderr}")
    except Exception as e:
        logging.error(f"An error occurred: {str(e)}")
    
    return None

def process_python_file(file_path, repo_name):
    """
    Process a single Python file and extract information about its functions and classes.

    Args:
    - file_path (str): Path to the Python file.
    - repo_name (str): Name of the repository.

    Returns:
    - list: A list of dictionaries containing entity information.
    """
    entities = []
    module_name = os.path.relpath(file_path, os.path.join(os.getcwd(), repo_name)).replace(os.path.sep, '.')[:-3]
    try:
        spec = importlib.util.spec_from_file_location(module_name, file_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        
        for attr_name in dir(module):
            attr = getattr(module, attr_name)
            if (inspect.isfunction(attr) or inspect.isclass(attr)) and not attr_name.startswith('_'):
                try:
                    entity_info = {
                        'name': f"{module_name}.{attr_name}",
                        'args': str(inspect.signature(attr)) if inspect.isfunction(attr) else '',
                        'docstring': inspect.getdoc(attr)
                    }
                    entities.append(entity_info)
                except ValueError:
                    logging.warning(f"Skipping entity without valid signature: {module_name}.{attr_name}")
    except Exception as e:
        logging.warning(f"Error processing file {file_path}: {e}")
    
    return entities

def main(args):
    for repo_key, (repo_url, repo_name) in REPOS.items():
        if not hasattr(args, f'no_{repo_key}') or not getattr(args, f'no_{repo_key}'):
            logging.info(f"Processing repository: {repo_key}")
            entities = clone_and_list_methods(repo_url, repo_name)
            if entities is None:
                logging.error(f"Failed to retrieve entities for {repo_key}")
                continue

            # Delete existing summary file if it exists
            summary_filename = f"Summary_Methods_{repo_key.upper()}.md"
            if os.path.exists(summary_filename):
                os.remove(summary_filename)
                logging.info(f"Deleted existing summary file: {summary_filename}")

            # Write entities to summary file
            with open(summary_filename, 'w') as summary_file:
                summary_file.write(f"# {repo_key.upper()} Methods\n\n")
                for entity in entities:
                    summary_file.write(f"## {entity['name']}\n\n")
                    if entity['args']:
                        summary_file.write(f"**Arguments:** {entity['args']}\n\n")
                    if entity['docstring']:
                        summary_file.write(f"**Description:**\n{entity['docstring']}\n\n")
                    summary_file.write("---\n\n")

            logging.info(f"Entities with details have been written to {summary_filename}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clone repositories and list their methods.")
    for repo_key in REPOS.keys():
        parser.add_argument(f'--no-{repo_key}', action='store_true', help=f"Do not clone and process {repo_key}")
    
    args = parser.parse_args()
    main(args)
