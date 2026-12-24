"""Known-answer checks for the estimators and blanket partitions the pipeline uses."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from Methods.analysis import markov_blanket as analysis
from Methods.dysfunction_methods import (
    analyze_blanket_dysfunction,
    calculate_dysfunction_index,
    calculate_entropy,
    calculate_mutual_information,
)
from Methods.information_theory import blanket_estimators, estimators
from Methods.markov_blanket_methods import MarkovBlanket
from Methods.mi_methods import estimate_mutual_information, kraskov_mi
from Methods.selectability_methods import SelectabilityAnalyzer

ROOT = Path(__file__).resolve().parents[1]
TRANSFER_ENTROPY = {
    "ksg": estimators.calculate_transfer_entropy,
    "blanket": blanket_estimators.calculate_transfer_entropy,
    "analysis": analysis.calculate_transfer_entropy,
}


def _driver(name):
    spec = importlib.util.spec_from_file_location(name[:-3], ROOT / "Network-Dynamics" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _coupled(coupling, size=2000, seed=3, source_memory=0.0):
    """x drives y with a one-step lag; both have unit-variance innovations."""
    rng = np.random.default_rng(seed)
    x, y = rng.normal(size=(2, size))
    for t in range(1, size):
        x[t] += source_memory * x[t - 1]
        y[t] += 0.5 * y[t - 1] + coupling * x[t - 1]
    return x, y


def _path_network(size=400):
    """Simulated networks have self-connections. Here 0-1-2 is a path and 3-4 a pair."""
    A = np.eye(5)
    for i, j in ((0, 1), (1, 2), (3, 4)):
        A[i, j] = A[j, i] = 1
    values = np.random.default_rng(5).normal(size=(size, 5))
    return A, values


@pytest.mark.parametrize("rho", [0.0, 0.3, 0.6, 0.9])
def test_kraskov_matches_the_gaussian_closed_form_and_the_reference(rho):
    rng = np.random.default_rng(1)
    x = rng.normal(size=3000)
    y = rho * x + math.sqrt(1 - rho**2) * rng.normal(size=3000)
    value = estimators.kraskov_estimator(x, y)
    assert value == pytest.approx(-0.5 * math.log(1 - rho**2), abs=0.06)
    assert value == pytest.approx(estimate_mutual_information(x, y, method="ksg"), abs=1e-3)
    assert value == pytest.approx(estimators.kraskov_estimator(1000 * x + 5, y), abs=1e-9)
    assert kraskov_mi(x, y) == value


def test_kraskov_handles_multivariate_repeated_constant_and_short_input():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(1500, 2))
    y = x.sum(axis=1) / math.sqrt(2) + rng.normal(size=1500)
    assert estimators.kraskov_estimator(x, y) == pytest.approx(0.5 * math.log(2), abs=0.08)
    assert estimators.kraskov_estimator(np.ones(50), y[:50]) == pytest.approx(0.0, abs=1e-12)
    assert math.isfinite(estimators.kraskov_estimator(np.repeat([0.0, 1.0], 20), np.repeat([0.0, 1.0], 20)))
    assert estimators.kraskov_estimator(np.arange(3.0), np.arange(3.0)) == 0.0


@pytest.mark.parametrize("name", TRANSFER_ENTROPY)
@pytest.mark.parametrize("coupling", [0.0, 0.5, 1.0])
def test_transfer_entropy_matches_the_closed_form_in_both_directions(name, coupling):
    x, y = _coupled(coupling)
    estimate = TRANSFER_ENTROPY[name]
    assert estimate(x, y) == pytest.approx(0.5 * math.log(1 + coupling**2), abs=0.06)
    assert estimate(y, x) == pytest.approx(0.0, abs=0.04)


@pytest.mark.parametrize("name", TRANSFER_ENTROPY)
def test_transfer_entropy_ignores_information_already_in_the_targets_past(name):
    # y drives x, so x's past is informative about y's past, yet adds nothing about y's future.
    y, x = _coupled(1.0, source_memory=0.9)
    assert TRANSFER_ENTROPY[name](x, y) == pytest.approx(0.0, abs=0.05)
    assert TRANSFER_ENTROPY[name](y, x) > 0.3


def test_blanket_flow_applies_the_lag_once_and_uses_available_sets():
    x, y = _coupled(1.0)
    flow = blanket_estimators.calculate_blanket_flow(x, y[:, None], np.array([]))
    assert flow["node_to_internal"] == pytest.approx(0.5 * math.log(2), abs=0.06)
    assert flow["internal_to_node"] < 0.04
    assert flow["n_blanket_nodes"] == 1
    assert flow["node_to_external"] == flow["internal_to_external"] == 0.0


@pytest.mark.parametrize("rho", [0.0, 0.8])
def test_stage_two_intervals_match_the_real_sampling_spread(rho):
    driver = _driver("2_Network_Information_Analysis.py")
    rng = np.random.default_rng(9)
    np.random.seed(9)

    def pair():
        x, noise = rng.normal(size=(2, 200))
        return x, rho * x + math.sqrt(1 - rho**2) * noise

    analyses = [driver.analyze_estimator_performance(*pair(), n_subsamples=60) for _ in range(12)]
    repeats = [estimators.compare_estimators(*pair()) for _ in range(150)]
    for name in driver.ESTIMATORS:
        for analysis in analyses:
            stats, point = analysis["subsample_stats"][name], analysis["point_estimates"][name]
            assert 0 <= stats["ci_lower"] <= point <= stats["ci_upper"]
        if rho:  # near zero the estimates are cut off at zero, so compare spreads only here
            spread = np.mean([analysis["subsample_stats"][name]["std"] for analysis in analyses])
            assert spread == pytest.approx(np.std([r[name] for r in repeats]), rel=0.4)


def test_stage_three_compares_the_node_with_its_blanket():
    driver = _driver("3_Markov_Blanket_Analysis.py")
    A, values = _path_network()
    partition = MarkovBlanket(A).get_blanket(1)
    assert partition["blanket"] == {0, 2}
    result = driver.analyze_blanket_information(values, partition, 1)
    node, blanket, external = values[:, 1], values[:, [0, 2]].mean(axis=1), values[:, [3, 4]].mean(axis=1)
    mi = blanket_estimators.calculate_mutual_information
    assert result["mutual_information"] == {
        "node_internal": mi(node, blanket),
        "node_external": mi(node, external),
        "internal_external": mi(blanket, external),
    }
    assert result["mutual_information"]["node_internal"] < 0.5 < mi(node, node)
    assert max(result["transfer_entropy"].values()) < 0.05
    assert result["information_flow"]["n_blanket_nodes"] == 2


def test_stage_four_blanket_excludes_the_node_and_isolated_nodes_stay_finite():
    driver = _driver("4_Dysfunction_Analysis.py")
    A, values = _path_network()
    A = np.pad(A, (0, 1))
    A[5, 5] = 1
    values = np.column_stack([values, np.random.default_rng(6).normal(size=len(values))])
    blankets = driver.create_blanket_structure(A)
    assert blankets["1"] == {"internal": [0, 2], "external": [3, 4, 5]}
    assert blankets["5"] == {"internal": [], "external": [0, 1, 2, 3, 4]}
    connected = analyze_blanket_dysfunction(values, blankets["1"], 1)
    assert set(connected["blanket_metrics"]["flow_metrics"]) == {"flow_0", "flow_2"}
    assert abs(connected["patterns"]["correlation"]) < 0.3
    json.dumps(analyze_blanket_dysfunction(values, blankets["5"], 5), allow_nan=False)


def test_stage_four_information_and_entropy_share_one_unit():
    # A series shares all of its entropy with itself, so the ratio must be one.
    values = np.random.default_rng(8).random(500)
    assert calculate_mutual_information(values, values) == pytest.approx(calculate_entropy(values))
    partition = {"internal": [], "external": [1]}
    assert calculate_dysfunction_index(np.column_stack([values, values]), partition, 0) == pytest.approx(1.0)


def test_stage_five_uses_the_blanket_and_measures_leakage_outside_it():
    A, values = _path_network()
    values[:, 0] = values[:, 1]  # node 1 depends only on its blanket
    partition = MarkovBlanket(A).get_blanket(1)
    analyzer = SelectabilityAnalyzer()
    leaking = values.copy()
    leaking[:, 3] = leaking[:, 4] = values[:, 1]  # and here on every external node
    shielded = analyzer.calculate_dysfunction_index(values, 1, partition)
    assert shielded < 0.5 < analyzer.calculate_dysfunction_index(leaking, 1, partition)
    result = analyzer.analyze_blanket_selectability(values, A, 1, partition)
    assert result["theoretical_max"] == pytest.approx(analyzer.beta * (2 / 5) ** analyzer.gamma)


def test_stage_five_completes_for_a_network_with_an_isolated_node(tmp_path):
    driver = _driver("5_Selectability_Analysis.py")
    A = np.eye(3)
    A[0, 1] = A[1, 0] = 1
    values = np.random.default_rng(7).random((60, 3))
    source = tmp_path / "simulation_results_p0.10_n3.json"
    source.write_text(json.dumps({"graph_matrix": A.tolist(), "node_values": values.tolist(),
                                  "params": {"p": 0.1, "n": 3}}))
    result = driver.main(output_root=tmp_path / "out", input_files=[source])
    assert result.status == "succeeded", result.items


def test_stage_five_modularity_is_repeatable():
    import networkx as nx
    from Methods.selectability_methods import calculate_modularity

    data = json.loads((ROOT / "Network-Dynamics/Outputs/simulation_outputs/simulation_results_p0.20_n20.json").read_text())
    graph = nx.from_numpy_array(np.array(data["graph_matrix"]))
    assert len({calculate_modularity(graph) for _ in range(20)}) == 1
