import json
from pathlib import Path

from PIL import Image
import pytest

from Methods.config import SimulationConfig
from Methods.utilities import generate_burn_in_report, validate_burn_in_data, visualize_burn_in_phases


def full_trace():
    return {
        "full_node_values": [[10.0], [20.0], [30.0], [40.0]],
        "node_values": [[30.0], [40.0]],
        "simulation_params": {"burn_in_steps": 2},
    }


def test_report_uses_full_trace_and_accounts_for_bad_files(tmp_path):
    inputs = tmp_path / "simulation_outputs"
    inputs.mkdir()
    (inputs / "simulation_results_good.json").write_text(json.dumps(full_trace()), encoding="utf-8")
    (inputs / "simulation_results_bad.json").write_text("{", encoding="utf-8")
    report = generate_burn_in_report(tmp_path, SimulationConfig(burn_in_steps=2, total_steps=4, analysis_steps=2))
    assert (report["status"], report["attempted"], report["succeeded"], report["failed"]) == ("failed", 2, 1, 1)
    stats = report["data_statistics"]["simulation_results_good.json"]
    assert stats["full_mean"] == 25.0
    assert stats["burned_mean"] == 35.0
    assert stats["burn_in_effect"] == 10.0
    rows = {row["file"]: row for row in report["validation_results"]}
    assert rows["simulation_results_good.json"]["valid"] is True
    assert rows["simulation_results_bad.json"]["valid"] is False
    assert "JSONDecodeError" in rows["simulation_results_bad.json"]["message"]
    with Image.open(report["visualizations"][0]) as image:
        assert image.format == "PNG"
        assert image.width > 0 and image.height > 0
    receipt = next(tmp_path.glob("burn-in-*/burn_in_report.json"))
    assert json.loads(receipt.read_text()) == report


def test_no_burn_in_files_is_no_work(tmp_path):
    report = generate_burn_in_report(tmp_path, SimulationConfig())
    assert (report["status"], report["attempted"], report["succeeded"], report["failed"]) == ("no_work", 0, 0, 0)
    assert report["visualizations"] == []


def test_missing_full_trace_and_mismatched_suffix_are_rejected():
    data = full_trace()
    data["burn_in_data"] = data.pop("full_node_values")
    valid, _ = validate_burn_in_data(data, 2, "legacy")
    assert valid is False
    data = full_trace()
    data["node_values"] = [[999.0], [40.0]]
    valid, message = validate_burn_in_data(data, 2, "mismatch")
    assert valid is False
    assert "suffix" in message


def test_zero_burn_in_renders_and_write_failure_propagates(tmp_path):
    data = {"full_node_values": [[1.0], [2.0]], "node_values": [[1.0], [2.0]],
            "simulation_params": {"burn_in_steps": 0}}
    destination = tmp_path / "zero.png"
    visualize_burn_in_phases(data, destination)
    with Image.open(destination) as image:
        assert image.format == "PNG"
    blocked = tmp_path / "blocked.png"
    blocked.mkdir()
    with pytest.raises(OSError):
        visualize_burn_in_phases(data, blocked)
    assert blocked.is_dir()
    assert Path(destination).is_file()
