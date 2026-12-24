#!/usr/bin/env python3
"""Rerun stages 2-6 on the committed simulations and package one run per release.

Usage: python scripts/rerun_outputs.py WORK_DIR [run ...]

WORK_DIR must be outside the checkout. Each stage runs in a fresh process with a fixed
NumPy seed. For every run this writes:

  WORK_DIR/assets/<run>/...                                 files named as release assets
  Network-Dynamics/Outputs/corrected_outputs/<run>/release-manifest.tsv
  Network-Dynamics/Outputs/corrected_outputs/<run>/results.tar.xz   every JSON result

It publishes nothing. The historical `analysis_outputs/` manifests are not touched.
"""
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NETWORK = ROOT / "Network-Dynamics"
SIMULATIONS = NETWORK / "Outputs" / "simulation_outputs"
MANIFESTS = NETWORK / "Outputs" / "corrected_outputs"
SEED = 20261223
RUNS = ("p0.10_n10", "p0.10_n20", "p0.20_n10", "p0.20_n20")
STAGES = (
    "2_Network_Information_Analysis.py",
    "3_Markov_Blanket_Analysis.py",
    "4_Dysfunction_Analysis.py",
    "5_Selectability_Analysis.py",
    "6_Perturbation_Recovery.py",
)
SEEDED_STAGE = """
import importlib.util, sys
import numpy as np
np.random.seed(int(sys.argv[1]))
spec = importlib.util.spec_from_file_location("stage", sys.argv[2])
stage = importlib.util.module_from_spec(spec)
sys.modules["stage"] = stage
spec.loader.exec_module(stage)
sys.exit(stage.stage_cli(stage.main, sys.argv[3:]))
"""


def run_stage(run, script, work):
    """Run one stage; return its artifacts keyed by path inside the run."""
    inputs = work / "inputs" / run
    output = work / "stages" / run / script[0]
    done = subprocess.run(
        [sys.executable, "-B", "-c", SEEDED_STAGE, str(SEED), str(NETWORK / script),
         "--input-dir", str(inputs), "--output-root", str(output)],
        env={**os.environ, "MPLBACKEND": "Agg"}, capture_output=True, text=True)
    receipt = json.loads(done.stdout.strip().splitlines()[-1]) if done.stdout.strip() else {}
    if done.returncode or receipt.get("status") != "succeeded":
        raise RuntimeError(f"{run} {script}: {receipt or done.stderr[-2000:]}")
    # Item directories hold .../<run>/<path inside the run>; the input folder is not in them
    return {artifact.removeprefix(str(output)).split(f"/{run}/", 1)[1]: Path(artifact)
            for item in receipt["items"] for artifact in item["artifacts"]}


def package(run, artifacts, work):
    """Copy artifacts under their asset names; write the manifest and the JSON archive."""
    assets = work / "assets" / run
    assets.mkdir(parents=True)
    prefix = (MANIFESTS / run).relative_to(ROOT).as_posix()
    rows = ["asset\tbytes\tsha256\tpath"]
    for name, source in sorted(artifacts.items()):
        asset = name.replace("/", "__")
        shutil.copyfile(source, assets / asset)
        data = source.read_bytes()
        rows.append(f"{asset}\t{len(data)}\t{hashlib.sha256(data).hexdigest()}\t{prefix}/{name}")
    manifest = MANIFESTS / run / "release-manifest.tsv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")
    with tarfile.open(manifest.with_name("results.tar.xz"), "w:xz", format=tarfile.USTAR_FORMAT) as archive:
        for name, source in sorted(artifacts.items()):
            if name.endswith(".json"):  # fixed metadata keeps reruns identical
                data = source.read_bytes()
                entry = tarfile.TarInfo(f"{run}/{name}")
                entry.size = len(data)
                archive.addfile(entry, io.BytesIO(data))
    return len(rows) - 1


def main(arguments):
    if not arguments:
        sys.exit(__doc__)
    work = Path(arguments[0]).resolve()
    if work == ROOT or ROOT in work.parents:
        sys.exit("WORK_DIR must be outside the checkout")
    runs = arguments[1:] or RUNS
    work.mkdir(parents=True)
    for run in runs:
        (work / "inputs" / run).mkdir(parents=True)
        shutil.copy(SIMULATIONS / f"simulation_results_{run}.json", work / "inputs" / run)
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        jobs = {run: [pool.submit(run_stage, run, script, work) for script in STAGES] for run in runs}
        for run, stages in jobs.items():
            artifacts = {}
            for stage in stages:
                found = stage.result()
                if artifacts.keys() & found.keys():
                    raise RuntimeError(f"{run}: two stages wrote the same path")
                artifacts.update(found)
            print(f"{run}: {package(run, artifacts, work)} files", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
