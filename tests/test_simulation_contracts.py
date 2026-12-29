"""Small real-file tests of simulation metadata and perturbation isolation."""
import json

import numpy as np
import pytest

from Methods import extract_simulation_params
from Methods import data_loading


RECOVERY = "Network-Dynamics/6_Perturbation_Recovery.py"


def test_stage_one_payload_round_trips_even_after_renaming(load_source, tmp_path):
    producer = load_source("Network-Dynamics/1_Network_Dynamics_Run.py")
    path = tmp_path / "simulation_results_p0.20_n2.json"
    # The two-decimal filename loses precision. Metadata must win.
    producer._write_simulation_results(path, np.eye(2), np.ones((3, 2)), {"p": 0.201, "n": 2})
    assert extract_simulation_params is data_loading.extract_simulation_params
    params = extract_simulation_params(path)
    assert (params["p"], params["n"]) == (0.201, 2)
    assert params["burn_in"] is params["burn_in_steps"] is params["total_steps"] is None
    renamed = path.rename(tmp_path / "renamed.json")
    assert data_loading.extract_simulation_params(renamed) == params


def test_metadata_supports_optional_timing_legacy_fields_and_filename_fallback(tmp_path):
    path = tmp_path / "simulation_results_p0.25_n2.json"
    path.write_text(json.dumps({"params": {"burn_in_steps": 1, "total_steps": 5}}))
    params = extract_simulation_params(path)
    assert (params["p"], params["n"], params["burn_in"], params["total_steps"]) == (0.25, 2, 1, 5)
    path.write_text(json.dumps({
        "connectivity_fraction": 0.0, "node_count": 3,
        "simulation_params": {"burn_in_steps": 2, "total_steps": 7, "actual_steps": 5, "seed": 42},
    }))
    params = extract_simulation_params(path)
    assert (params["p"], params["n"], params["burn_in_steps"]) == (0.0, 3, 2)
    assert (params["total_steps"], params["analysis_steps"], params["seed"]) == (7, 5, 42)


@pytest.mark.parametrize("params", [
    {}, {"p": 0.2}, {"p": None, "n": 2}, {"p": 1.1, "n": 2}, {"p": "0.3", "n": 2},
    {"p": 0.2, "n": 0}, {"p": 0.2, "n": True}, {"p": 0.2, "n": 1.5}, None,
])
def test_missing_or_invalid_metadata_is_rejected_before_formatting(tmp_path, params):
    path = tmp_path / "renamed.json"
    path.write_text(json.dumps({"params": params}))
    with pytest.raises(ValueError, match="renamed.json"):
        extract_simulation_params(path)


@pytest.mark.parametrize("mode", ["topology", "dynamics", "combined"])
def test_only_dynamics_and_combined_add_gaussian_noise(load_source, mode):
    driver = load_source(RECOVERY)
    graph = np.eye(4)
    values = np.tile([0.1, 0.3, 0.6, 0.9], (8, 1))
    # Disable the separate final-state adaptive correction to isolate each arm.
    config = driver.PerturbationConfig(p=0.5, n=4, target_nodes=[0, 1], type=mode,
                                       magnitude=1.0, eta=0.0, sigma=0.0, seed=9)
    rng = np.random.default_rng(config.seed)
    new_graph, actual = driver.run_counterfactual_simulation(config, graph, values, rng=rng)

    reference = np.random.default_rng(config.seed)
    expected_graph = graph.copy()
    expected = values.copy()
    if mode != "dynamics":
        # Five eligible unordered edges touch 0 or 1. Each flips at unit magnitude.
        reference.random(5)
        expected_graph[:2, :] = expected_graph[:, :2] = 1
        expected = driver._replay_topology(graph, expected_graph, values)
    if mode != "topology":
        expected[:, 0] += reference.standard_normal(len(values))
        expected[:, 1] += reference.standard_normal(len(values))
    np.testing.assert_array_equal(new_graph, expected_graph)
    np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0)
    assert rng.random() == reference.random()


def test_comparisons_are_local_to_each_network(load_source, tmp_path, monkeypatch):
    driver = load_source(RECOVERY)
    # One real three-trial combination per network is enough to expose carry-over.
    for axis in ("PERTURBATION_TYPES", "PERTURBATION_MAGNITUDES", "TEMPERATURES", "BETAS", "GAMMAS"):
        monkeypatch.setattr(driver, axis, getattr(driver, axis)[:1])
    rng = np.random.default_rng(7)
    networks = {
        name: {"p": p, "n": 4, "graph_matrix": np.eye(4), "node_values": rng.random((25, 4))}
        for name, p in (("first", 0.1), ("second", 0.2))
    }
    driver.analyze_network_data(networks, tmp_path)
    for key, data in networks.items():
        root = tmp_path / key / "perturbation_analysis"
        directory = root / "comparative_analysis"
        summary = json.loads((directory / "comparative_results.json").read_text())
        assert (directory / "comparative_analysis.png").stat().st_size > 0
        averaged_path, = root.glob("type_*/results/averaged_recovery_analysis.json")
        averaged = json.loads(averaged_path.read_text())
        np.testing.assert_allclose(
            averaged["free_energy"]["original"], np.abs(np.diff(data["node_values"], axis=0)).sum(axis=1)
        )
        for category in ("type_comparison", "magnitude_comparison", "parameter_sensitivity"):
            assert list(summary[category].values()) == [[averaged]]
