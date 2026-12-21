import json
import logging
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from Methods.analysis_utils import aggregate_analysis_results
from Methods.config import AnalysisConfig
from Methods.data_loading import load_and_validate_data
from Methods.dysfunction_methods import plot_information_flow
from Methods.execution import external_output_root, run_stage
from Methods.validation import validate_analysis_pipeline, validate_output_structure


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DRIVERS = [
    "2_Network_Information_Analysis.py", "3_Markov_Blanket_Analysis.py",
    "4_Dysfunction_Analysis.py", "5_Selectability_Analysis.py", "6_Perturbation_Recovery.py",
]


def test_every_input_is_accounted_and_partial_failure_is_not_success(tmp_path):
    good = tmp_path / "good.json"
    bad = tmp_path / "bad.json"
    good.write_text('{"value": 7}', encoding="utf-8")
    bad.write_text('{"value":', encoding="utf-8")

    def normalize(source, directory):
        data = json.loads(source.read_text(encoding="utf-8"))
        output = directory / "normalized.json"
        output.write_text(json.dumps({"value": data["value"] * 2}), encoding="utf-8")
        return [output]

    result = run_stage("normalization", lambda: [(str(good), good), (str(bad), bad)], normalize, tmp_path / "runs")
    assert (result.status, result.attempted, result.succeeded, result.failed, result.exit_code) == ("failed", 2, 1, 1, 1)
    assert json.loads(Path(result.artifacts[0]).read_text()) == {"value": 14}
    assert result.items[1]["input"] == str(bad)
    assert "JSONDecodeError" in result.items[1]["errors"][0]
    assert json.loads((Path(result.output_dir) / "execution.json").read_text()) == result.as_dict()


def test_none_logged_error_and_stale_artifact_cannot_succeed(tmp_path):
    stale = tmp_path / "old.json"
    stale.write_text('{"old": true}', encoding="utf-8")

    def implicit_success(value, directory):
        (directory / "new.json").write_text("{}", encoding="utf-8")

    def swallowed_failure(value, directory):
        output = directory / "partial.json"
        output.write_text("{}", encoding="utf-8")
        logging.getLogger("pydmb.legacy").error("Required visualization failed")
        return [output]

    def stale_success(value, directory):
        return [stale]

    for operation in (implicit_success, swallowed_failure, stale_success):
        result = run_stage(operation.__name__, lambda: [("input", None)], operation, tmp_path / "runs")
        assert (result.status, result.attempted, result.failed, result.artifacts) == ("failed", 1, 1, [])
        assert result.items[0]["errors"]
    assert json.loads(stale.read_text()) == {"old": True}


def test_no_work_is_distinct_even_with_old_outputs(tmp_path):
    old = tmp_path / "simulation_results_old.json"
    old.write_text("{}", encoding="utf-8")
    result = run_stage("empty", lambda: [], lambda value, directory: [old], tmp_path)
    assert (result.status, result.attempted, result.succeeded, result.failed, result.exit_code) == ("no_work", 0, 0, 0, 2)
    assert result.artifacts == []
    assert old.read_text() == "{}"


def test_output_custody_rejects_checkout_and_symlink(tmp_path):
    with pytest.raises(ValueError, match="outside"):
        external_output_root(ROOT / "Network-Dynamics" / "Outputs")
    link = tmp_path / "checkout"
    link.symlink_to(ROOT, target_is_directory=True)
    with pytest.raises(ValueError, match="outside"):
        external_output_root(link / "Network-Dynamics" / "Outputs")


@pytest.mark.parametrize("driver_name", ANALYSIS_DRIVERS)
def test_analysis_stages_report_no_work_and_malformed_input(load_source, tmp_path, driver_name):
    driver = load_source("Network-Dynamics/" + driver_name)
    empty = driver.main(output_root=tmp_path / "runs", input_files=[])
    assert (empty.status, empty.attempted, empty.exit_code) == ("no_work", 0, 2)
    malformed = tmp_path / "simulation_results_p0.10_n2.json"
    malformed.write_text('{"node_values":', encoding="utf-8")
    result = driver.main(output_root=tmp_path / "runs", input_files=[malformed])
    assert (result.status, result.attempted, result.succeeded, result.failed) == ("failed", 1, 0, 1)
    assert result.items[0]["input"] == str(malformed.resolve())
    assert result.items[0]["errors"]


def test_simulation_stage_explicit_empty_selection(load_source, tmp_path):
    driver = load_source("Network-Dynamics/1_Network_Dynamics_Run.py")
    result = driver.main(output_root=tmp_path, parameter_sets=[])
    assert (result.status, result.attempted, result.exit_code) == ("no_work", 0, 2)


@pytest.mark.parametrize("body", [
    "def main(**kwargs):\n    return None\n",
    "def main(**kwargs):\n    return 0\n",
    "value = 3\n",
    "raise RuntimeError('import failure')\n",
])
def test_pipeline_stops_on_missing_or_implicit_stage_result(load_source, tmp_path, body):
    driver = load_source("Network-Dynamics/Run_All.py")
    broken = tmp_path / "broken.py"
    broken.write_text(body, encoding="utf-8")
    marker = tmp_path / "should-not-exist"
    later = tmp_path / "later.py"
    later.write_text(f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n", encoding="utf-8")
    report = driver.run_pipeline([broken, later], tmp_path / "runs")
    assert report["status"] == "failed"
    assert report["stages"][0]["errors"]
    assert report["not_run"] == [{"script": str(later), "blocked_by": "broken.py"}]
    assert not marker.exists()


def test_pipeline_consumes_only_current_producer_files(load_source, tmp_path):
    driver = load_source("Network-Dynamics/Run_All.py")
    producer = tmp_path / "producer.py"
    producer.write_text(
        "from Methods.execution import run_stage\n"
        "def main(output_root):\n"
        "    def produce(value, directory):\n"
        "        path = directory / 'simulation_results_current.json'\n"
        "        path.write_text('{\"generation\": 2}')\n"
        "        return [path]\n"
        "    return run_stage('producer', lambda: [('current', None)], produce, output_root)\n",
        encoding="utf-8",
    )
    consumer = tmp_path / "consumer.py"
    consumer.write_text(
        "import json\nfrom Methods.execution import run_stage, simulation_inputs\n"
        "def main(output_root, input_files):\n"
        "    def consume(source, directory):\n"
        "        data = json.loads(source.read_text())\n"
        "        output = directory / 'derived.json'\n"
        "        output.write_text(json.dumps({'generation': data['generation'] + 1}))\n"
        "        return [output]\n"
        "    return run_stage('consumer', lambda: simulation_inputs(input_files), consume, output_root)\n",
        encoding="utf-8",
    )
    old = tmp_path / "simulation_results_old.json"
    old.write_text('{"generation": -100}', encoding="utf-8")
    report = driver.run_pipeline([producer, consumer], tmp_path / "runs")
    assert report["status"] == "succeeded"
    consumed = report["stages"][1]["items"][0]
    assert json.loads(Path(consumed["artifacts"][0]).read_text()) == {"generation": 3}
    assert consumed["input"] in report["stages"][0]["items"][0]["artifacts"]
    assert old.read_text() == '{"generation": -100}'


def test_importing_all_drivers_has_no_output_or_log_side_effect(tmp_path):
    code = (
        "import importlib.util, pathlib, sys\n"
        f"root = pathlib.Path({str(ROOT)!r})\n"
        "sys.path.insert(0, str(root))\n"
        "for index, path in enumerate(sorted((root / 'Network-Dynamics').glob('*.py'))):\n"
        "    name = 'custody_import_' + str(index)\n"
        "    spec = importlib.util.spec_from_file_location(name, path)\n"
        "    module = importlib.util.module_from_spec(spec)\n"
        "    sys.modules[name] = module\n"
        "    spec.loader.exec_module(module)\n"
    )
    env = dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(tmp_path / "matplotlib"),
               PYTHONDONTWRITEBYTECODE="1", BURN_IN_STEPS="10", TOTAL_STEPS="200", ANALYSIS_STEPS="190")
    completed = subprocess.run([sys.executable, "-B", "-c", code], cwd=tmp_path, env=env,
                               capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stderr
    assert not (tmp_path / "network_dynamics.log").exists()
    assert not (tmp_path / "Outputs").exists()
    assert list(tmp_path.rglob("*.log")) == []


def test_validation_does_not_treat_empty_or_historical_outputs_as_execution(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    output = tmp_path / "outputs"
    output.mkdir()
    assert not validate_output_structure(output).valid
    assert not bool(validate_output_structure(output))
    report = validate_analysis_pipeline(inputs, output, AnalysisConfig())
    assert report["configuration"] is True
    assert report["input_data"] is False
    assert report["output_structure"] is False
    assert report["results_integrity"] is False
    legacy = output / "p0.10_n2" / "mutual_information"
    legacy.mkdir(parents=True)
    (legacy / "mi_scores.json").write_text('{"old": true}', encoding="utf-8")
    with pytest.raises(NotImplementedError, match="P6/PT60"):
        aggregate_analysis_results(output)


@pytest.mark.parametrize("matrix", [[0, 1], [[0, 1, 0], [1, 0, 1]], [[0, float("nan")], [1, 0]]])
def test_loader_rejects_malformed_real_files(tmp_path, matrix):
    path = tmp_path / "simulation_results_p0.10_n2.json"
    path.write_text(json.dumps({"node_values": [[1, 2], [3, 4]], "graph_matrix": matrix}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_and_validate_data(path)


def test_recovery_loader_rejects_mismatched_and_nested_invalid_data(load_source, tmp_path):
    driver = load_source("Network-Dynamics/6_Perturbation_Recovery.py")
    for data in ({"simulation_data": None}, {"node_values": [[1, 2]], "graph_matrix": [[0]]}):
        valid, message = driver.validate_simulation_data(data)
        assert valid is False
        assert message
        path = tmp_path / "simulation_results_p0.10_n2.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError):
            driver.load_network_data([path])


def test_topology_intervention_changes_the_counterfactual_recovery(load_source):
    driver = load_source('Network-Dynamics/6_Perturbation_Recovery.py')
    graph = np.eye(4)
    values = np.tile([0.1, 0.3, 0.6, 0.9], (25, 1))
    common = dict(p=0.5, n=4, target_nodes=[0, 1, 2, 3], type='topology', eta=0, sigma=0)
    no_change = driver.PerturbationConfig(**common, magnitude=0)
    fully_rewired = driver.PerturbationConfig(**common, magnitude=1)

    baseline_graph, baseline = driver.run_counterfactual_simulation(no_change, graph, values)
    new_graph, counterfactual = driver.run_counterfactual_simulation(fully_rewired, graph, values)

    np.testing.assert_array_equal(baseline_graph, graph)
    np.testing.assert_array_equal(baseline, values)
    np.testing.assert_array_equal(new_graph, np.ones((4, 4)))
    np.testing.assert_array_equal(counterfactual[0], values[0])
    np.testing.assert_allclose(counterfactual[1], 0.8 * values[0] + 0.2 * values[0].mean())
    recovery = driver.analyze_perturbation_recovery(values, counterfactual, new_graph, fully_rewired)
    assert recovery['free_energy']['difference'] > 0
    assert recovery['selectability']['theoretical_max'] == 4


def _assert_stage_png(tmp_path, filename, data, render):
    def plot(values, directory):
        render(values, directory)
        return [directory / filename]

    # The plotters log errors instead of raising. The stage checks both the log and the file.
    result = run_stage("plot", lambda: [("input", data)], plot, tmp_path)
    assert result.status == "succeeded", result.items
    with Image.open(result.artifacts[0]) as image:
        assert image.format == "PNG"
        image.verify()


def test_information_flow_png_preserves_integral(tmp_path, caplog):
    flows = {
        "flow_1": {"forward": 0.75, "backward": 0.75},
        "flow_2": {"forward": 0.25, "backward": 0.25},
    }
    data = {"blanket_metrics": {"flow_metrics": flows}}
    with caplog.at_level(logging.INFO, logger="Methods.dysfunction_methods"):
        _assert_stage_png(tmp_path, "information_flow.png", data,
                          lambda values, directory: plot_information_flow(values, directory, 0))
    # The existing curve goes from (0, 0.75) to (0.5, 1), giving area 0.4375.
    assert "Gini coefficient: 0.1250" in caplog.text


def test_comparative_recovery_png_with_multiple_groups(tmp_path, load_source):
    driver = load_source("Network-Dynamics/6_Perturbation_Recovery.py")
    first = {"recovery": {"index": 0.3}, "selectability": {"max_achieved": 0.65},
             "free_energy": {"difference": -0.2}}
    second = {"recovery": {"index": 0.8}, "selectability": {"max_achieved": 0.92},
              "free_energy": {"difference": 0.4}}
    data = {
        "type_comparison": {"topology": [first], "dynamics": [second]},
        "magnitude_comparison": {0.1: [first], 0.5: [second]},
        "parameter_sensitivity": {"T_1_beta_1_gamma_1": [first, second]},
    }
    _assert_stage_png(tmp_path, "comparative_analysis.png", data, driver.plot_comparative_analysis)
