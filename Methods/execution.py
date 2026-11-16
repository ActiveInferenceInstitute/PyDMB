"""Serial execution receipts and external output custody for the existing drivers."""
import argparse
import json
import logging
import os
from pathlib import Path
import tempfile
import threading

from .data_structures import StageResult


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def external_output_root(output_root=None):
    """Require an explicit destination outside this checkout, including symlinks."""
    selected = output_root if output_root is not None else os.environ.get("PYDMB_OUTPUT_ROOT")
    if selected is None or not str(selected).strip():
        raise ValueError("Supply output_root or PYDMB_OUTPUT_ROOT outside the repository")
    root = Path(selected).expanduser().resolve()
    if root == PROJECT_ROOT or PROJECT_ROOT in root.parents:
        raise ValueError("Outputs and logs must be outside the repository")
    return root


def fresh_output_directory(output_root, prefix):
    root = external_output_root(output_root)
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix + "-", dir=root))


def simulation_inputs(input_files=None):
    """Use explicit files or an explicitly selected input directory, never history."""
    if input_files is not None:
        files = [Path(path) for path in input_files]
    else:
        selected = os.environ.get("PYDMB_INPUT_DIR")
        if not selected:
            raise ValueError("Supply input_files or PYDMB_INPUT_DIR")
        directory = Path(selected).expanduser().resolve()
        if not directory.is_dir():
            raise ValueError(f"Input directory does not exist: {directory}")
        files = sorted(directory.glob("simulation_results_*.json"))
    resolved = [path.resolve() for path in files]
    if len(set(resolved)) != len(resolved):
        raise ValueError("Duplicate simulation input identities")
    return [(str(path), path) for path in resolved]


def completed_artifacts(directory):
    """Enumerate only a newly allocated item's outputs; admission is in run_stage."""
    return sorted(path for path in Path(directory).rglob("*") if path.is_file())


class _ItemErrors(logging.Handler):
    """Keep legacy helpers' logged errors from becoming a successful stage receipt."""
    def __init__(self):
        super().__init__(logging.ERROR)
        self.thread = threading.get_ident()
        self.errors = []

    def emit(self, record):
        if record.thread == self.thread:
            self.errors.append(f"{record.name}: {record.getMessage()}")


def run_stage(stage, inputs, operation, output_root=None, scientific_blockers=()):
    """Attempt every selected input, retaining failures and partial files separately.

    inputs is a callable returning (identity, value) pairs. operation(value,
    fresh_item_directory) must return explicit artifact paths, never None or a
    legacy exit code. A receipt succeeds only for nonempty, contained new files
    with no exception or logged ERROR. This does not qualify scientific values.
    """
    result = StageResult(stage, scientific_blockers=scientific_blockers)
    root_logger = logging.getLogger()
    file_handler = None
    try:
        directory = fresh_output_directory(output_root, stage)
        result.output_dir = str(directory)
        file_handler = logging.FileHandler(directory / "execution.log", encoding="utf-8")
        file_handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
        root_logger.addHandler(file_handler)
        selected = list(inputs())
        identities = [str(identity) for identity, _ in selected]
        if len(set(identities)) != len(identities):
            raise ValueError("Duplicate stage input identities")
        for index, (identity, value) in enumerate(selected):
            item = {"input": str(identity), "status": "failed", "artifacts": [], "errors": []}
            result.items.append(item)
            errors = _ItemErrors()
            root_logger.addHandler(errors)
            try:
                item_dir = directory / f"item-{index:06d}"
                item_dir.mkdir()
                artifacts = operation(value, item_dir)
                if artifacts is None or isinstance(artifacts, (bool, int, str, Path)):
                    raise TypeError("Operation must return explicit artifact paths")
                paths = [Path(path) for path in artifacts]
                if not paths:
                    raise ValueError("Operation produced no artifacts")
                for path in paths:
                    resolved = path.resolve(strict=True)
                    if path.is_symlink() or item_dir not in resolved.parents or not resolved.is_file():
                        raise ValueError(f"Artifact is not a contained new file: {path}")
                    if resolved.stat().st_size == 0:
                        raise ValueError(f"Empty artifact: {path}")
                if not errors.errors:
                    item["status"] = "succeeded"
                    item["artifacts"] = [str(path.resolve()) for path in paths]
            except Exception as exc:
                item["errors"].append(f"{type(exc).__name__}: {exc}")
            finally:
                root_logger.removeHandler(errors)
                item["errors"].extend(errors.errors)
                errors.close()
    except Exception as exc:
        result.errors.append(f"{type(exc).__name__}: {exc}")
    finally:
        if file_handler is not None:
            root_logger.removeHandler(file_handler)
            file_handler.close()
    if result.output_dir is not None:
        try:
            receipt = Path(result.output_dir) / "execution.json"
            receipt.write_text(json.dumps(result.as_dict(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
        except Exception as exc:
            result.errors.append(f"Receipt publication failed: {type(exc).__name__}: {exc}")
    return result


def stage_cli(main, argv=None):
    parser = argparse.ArgumentParser(description="Run one unqualified scientific stage with explicit output custody")
    parser.add_argument("--output-root", default=os.environ.get("PYDMB_OUTPUT_ROOT"))
    parser.add_argument("--input-dir", type=Path)
    args = parser.parse_args(argv)
    try:
        kwargs = {"output_root": args.output_root}
        if args.input_dir is not None:
            if not args.input_dir.is_dir():
                raise ValueError(f"Input directory does not exist: {args.input_dir}")
            kwargs["input_files"] = sorted(args.input_dir.glob("simulation_results_*.json"))
        result = main(**kwargs)
        if not isinstance(result, StageResult):
            raise TypeError("Stage main must return StageResult")
    except Exception as exc:
        result = StageResult(main.__module__, errors=[f"{type(exc).__name__}: {exc}"])
    print(json.dumps(result.as_dict(), allow_nan=False))
    return result.exit_code
