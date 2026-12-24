"""The analysis outputs live in GitHub releases; their manifests must stay valid."""

import hashlib
import json
import re
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "Network-Dynamics" / "Outputs"
SETS = ("analysis_outputs", "corrected_outputs")  # historical, and the December 2026 rerun
RUNS = {"p0.10_n10", "p0.10_n20", "p0.20_n10", "p0.20_n20"}
HEADER = ["asset", "bytes", "sha256", "path"]


def _manifests():
    return sorted(path for name in SETS for path in (OUTPUTS / name).glob("*/release-manifest.tsv"))


def _rows(manifest):
    lines = manifest.read_text(encoding="utf-8").splitlines()
    assert lines[0].split("\t") == HEADER, manifest
    return [line.split("\t") for line in lines[1:]]


def test_every_run_directory_has_a_manifest():
    assert {path.parent.name for path in _manifests() if path.parent.parent.name == "analysis_outputs"} == RUNS
    assert {path.parent.name for path in _manifests() if path.parent.parent.name == "corrected_outputs"} in (set(), RUNS)


def test_manifest_rows_are_well_formed_and_stay_inside_their_run():
    for manifest in _manifests():
        run_dir = manifest.parent.relative_to(ROOT).as_posix()
        rows = _rows(manifest)
        assert 0 < len(rows) < 1000, manifest  # one GitHub release holds at most 1000 assets
        assets = [asset for asset, _bytes, _sha, _path in rows]
        assert len(set(assets)) == len(assets), manifest
        for asset, size, sha, path in rows:
            assert re.fullmatch(r"[A-Za-z0-9._-]+", asset), asset
            assert int(size) > 0, asset
            assert re.fullmatch(r"[0-9a-f]{64}", sha), asset
            assert path.startswith(run_dir + "/"), path
            assert asset == path[len(run_dir) + 1 :].replace("/", "__"), path


def test_release_hosted_files_are_untracked_and_present_copies_match():
    tracked = subprocess.run(
        ["git", "ls-files", *(f"Network-Dynamics/Outputs/{name}" for name in SETS)],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout.split()
    assert all(path.endswith(("/release-manifest.tsv", "/release-notes.md", "/results.tar.xz")) for path in tracked), tracked[:5]
    for manifest in _manifests():
        for _asset, size, sha, path in _rows(manifest):
            local = ROOT / path
            if local.exists():  # restored by scripts/fetch_release_assets.sh
                data = local.read_bytes()
                assert len(data) == int(size), path
                assert hashlib.sha256(data).hexdigest() == sha, path


def test_corrected_result_archives_match_their_manifests():
    for manifest in sorted((OUTPUTS / "corrected_outputs").glob("*/release-manifest.tsv")):
        run = manifest.parent.name
        prefix = manifest.parent.relative_to(ROOT).as_posix() + "/"
        listed = {path.removeprefix(prefix): sha for _asset, _size, sha, path in _rows(manifest) if path.endswith(".json")}
        with tarfile.open(manifest.with_name("results.tar.xz")) as archive:
            stored = {entry.name.removeprefix(f"{run}/"): archive.extractfile(entry).read() for entry in archive}
        assert {name: hashlib.sha256(data).hexdigest() for name, data in stored.items()} == listed
        for data in stored.values():
            json.loads(data)
