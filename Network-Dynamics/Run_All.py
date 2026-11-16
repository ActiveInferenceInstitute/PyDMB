import sys
from pathlib import Path
import logging
import argparse
import json
import os
import importlib.util

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))
from Methods.data_structures import StageResult
from Methods.execution import fresh_output_directory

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

def run_pipeline(script_paths, output_root=None):
    """Stop at the first failed/no-work producer; consume only this run's files."""
    report = {
        "status": "no_work", "stages": [], "not_run": [], "errors": [],
        "scientific_status": "unqualified", "output_dir": None,
    }
    paths = [Path(path) for path in script_paths]
    try:
        directory = fresh_output_directory(output_root, "pipeline")
        report["output_dir"] = str(directory)
        simulation_files = None
        for index, script_path in enumerate(paths):
            module_name = f"pydmb_{directory.name}_{index}".replace("-", "_")
            try:
                spec = importlib.util.spec_from_file_location(module_name, script_path)
                if spec is None or spec.loader is None:
                    raise ImportError(f"No import loader for {script_path}")
                module = importlib.util.module_from_spec(spec)
                sys.modules[module_name] = module
                spec.loader.exec_module(module)
                entry = getattr(module, "main", None)
                if not callable(entry):
                    raise TypeError(f"{script_path.name} has no callable main")
                kwargs = {"output_root": directory}
                if index:
                    kwargs["input_files"] = simulation_files
                result = entry(**kwargs)
                if not isinstance(result, StageResult):
                    raise TypeError(f"{script_path.name}: main must return StageResult, not {type(result).__name__}")
                if index == 0 and result:
                    simulation_files = [
                        Path(path) for path in result.artifacts
                        if Path(path).name.startswith("simulation_results_")
                        and Path(path).suffix == ".json"
                    ]
                    if not simulation_files:
                        result.errors.append("Simulation producer returned no current simulation artifacts")
            except Exception as exc:
                result = StageResult(script_path.name, errors=[f"{type(exc).__name__}: {exc}"])
            finally:
                sys.modules.pop(module_name, None)
            report["stages"].append(result.as_dict())
            report["status"] = result.status
            if not result:
                report["not_run"] = [
                    {"script": str(path), "blocked_by": script_path.name}
                    for path in paths[index + 1:]
                ]
                break
    except Exception as exc:
        report["status"] = "failed"
        report["errors"].append(f"{type(exc).__name__}: {exc}")
    if report["output_dir"] is not None:
        try:
            (Path(report["output_dir"]) / "pipeline.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
        except Exception as exc:
            report["status"] = "failed"
            report["errors"].append(f"Receipt publication failed: {type(exc).__name__}: {exc}")
    return report


def main(output_root=None):
    script_dir = Path(__file__).resolve().parent
    report = run_pipeline([script_dir / script for script in SCRIPTS], output_root)
    print(json.dumps(report, allow_nan=False))
    return {"succeeded": 0, "failed": 1, "no_work": 2}[report["status"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", default=os.environ.get("PYDMB_OUTPUT_ROOT"))
    sys.exit(main(parser.parse_args().output_root))
