"""The blanket and mutual-information functions repaired for issue #21."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from Methods import mi_methods, perturbation_methods, selectability_methods
from Methods import analyze_perturbation_effects
from Methods.markov_blanket_methods import (
    MarkovBlanket,
    analyze_blanket_dynamics,
    analyze_blanket_information,
    analyze_blanket_structure,
    analyze_markov_blanket,
)
from Methods.mi_methods import estimate_mutual_information

ROOT = Path(__file__).resolve().parents[1]


def _issue_input():
    rng = np.random.default_rng(0)
    A = np.triu((rng.random((6, 6)) < 0.5).astype(float), 1)
    return A + A.T, rng.random((60, 6))


def _gaussian_pair(rho, size, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=size)
    return x, rho * x + math.sqrt(1 - rho**2) * rng.normal(size=size)


def test_issue_reproduction_returns_a_result_for_every_node():
    A, X = _issue_input()
    blankets, structure, dynamics, information = analyze_markov_blanket(A, X)
    expected = {str(node) for node in range(6)}
    assert set(blankets) == set(range(6))
    assert set(structure) == set(dynamics) == set(information) == expected
    for node, partition in blankets.items():
        members = {str(int(member)) for member in partition["blanket"]}
        result = information[str(node)]
        assert set(result["member_mi"]) == members
        assert structure[str(node)]["size"] == len(members)
        assert 0 <= structure[str(node)]["density"] <= 1
        assert len(result["temporal_mi"]) == (3 if members else 0)
        assert result == analyze_blanket_information(X, node, partition)
    # The issue's series are independent noise, so every estimate should be near zero.
    assert 0 < max(result["max_mi"] for result in information.values()) < 0.1
    json.dumps([structure, dynamics, information], allow_nan=False)


def test_blanket_information_finds_the_dependent_member():
    x, y = _gaussian_pair(0.9, 1000)
    noise = np.random.default_rng(9).normal(size=1000)
    result = analyze_blanket_information(np.column_stack([noise, x, y]), 1, {0, 1, 2})
    expected = -0.5 * math.log(1 - 0.9**2)
    assert set(result["member_mi"]) == {"0", "2"}
    assert result["member_mi"]["2"] == pytest.approx(expected, abs=0.1)
    assert result["member_mi"]["0"] < 0.08
    assert result["max_mi"] == result["member_mi"]["2"]
    assert result["mean_mi"] == pytest.approx(np.mean(list(result["member_mi"].values())))


def test_structure_and_dynamics_match_hand_calculation():
    # Path 0-1-2 with self-connections: node 1 has blanket {0, 2}, which share no edge.
    A = np.eye(3) + np.diag([1, 1], 1) + np.diag([1, 1], -1)
    partition = {1: MarkovBlanket(A).get_blanket(1)}
    assert analyze_blanket_structure(partition, A) == {
        "1": {"size": 2.0, "density": 0.0, "clustering": 0.0, "efficiency": 0.0}
    }
    values = np.array([[0.0, 1.0, 2.0], [1.0, 3.0, 5.0], [4.0, 9.0, 8.0]])
    result = analyze_blanket_dynamics(values, partition)["1"]
    assert result["variance"] == pytest.approx(np.var([1.0, 3.0, 6.0]))
    assert result["stability"] == pytest.approx(1 - np.std([2.0, 3.0]))
    assert analyze_blanket_dynamics(values, {1: [0, 2]})["1"] == result


def test_isolated_node_has_an_empty_blanket_with_zero_metrics():
    _, _, dynamics, information = analyze_markov_blanket(np.zeros((2, 2)), np.random.default_rng(0).random((30, 2)))
    assert information["0"] == {"mean_mi": 0.0, "max_mi": 0.0, "member_mi": {}, "temporal_mi": []}
    assert set(dynamics["0"].values()) == {0.0}


@pytest.mark.parametrize(
    "call",
    [
        lambda: analyze_blanket_information(np.zeros(5), 0, {1}),
        lambda: analyze_blanket_information(np.zeros((30, 2)), 0, {5}),
        lambda: analyze_blanket_information(np.zeros((10, 2)), 0, {1}),
        lambda: analyze_markov_blanket(np.zeros((3, 3)), np.zeros((30, 2))),
    ],
)
def test_invalid_blanket_input_is_refused(call):
    with pytest.raises(ValueError):
        call()


@pytest.mark.parametrize("rho", [0.0, 0.3, 0.6, 0.9])
@pytest.mark.parametrize("method", ["ksg", "gaussian"])
def test_continuous_estimates_match_the_gaussian_closed_form(rho, method):
    x, y = _gaussian_pair(rho, 3000)
    expected = -0.5 * math.log(1 - rho**2)
    assert estimate_mutual_information(x, y, method=method) == pytest.approx(expected, abs=0.06)
    assert estimate_mutual_information(x, y) == estimate_mutual_information(x, y, method="ksg")


def test_discrete_estimate_matches_hand_calculation():
    x, y = np.array([0, 1, 1]), np.array([0, 1, 0])
    expected = (math.log(1 / 3 / (1 / 3 * 2 / 3)) + math.log(1 / 3 / (2 / 3 * 1 / 3)) + math.log(1 / 3 / (4 / 9))) / 3
    assert estimate_mutual_information(x, y) == pytest.approx(expected)
    assert estimate_mutual_information(x, x) == pytest.approx(math.log(3) - 2 / 3 * math.log(2))


@pytest.mark.parametrize(
    "x, y, method",
    [
        ([1.0, 2.0], [1.0, 2.0, 3.0], "auto"),
        ([1.0], [1.0], "auto"),
        ([1.0, np.nan, 2.0], [1.0, 2.0, 3.0], "gaussian"),
        ([0.0, 1.0, 2.0], [0.0, 1.0, 2.0], "ksg"),
        ([0, 1, 1], [0, 1, 0], "unknown"),
    ],
)
def test_invalid_estimator_input_is_refused(x, y, method):
    with pytest.raises(ValueError):
        estimate_mutual_information(np.array(x), np.array(y), method=method)


def test_only_the_working_perturbation_analysis_remains():
    assert not hasattr(mi_methods, "analyze_perturbation_effects")
    assert analyze_perturbation_effects is perturbation_methods.analyze_perturbation_effects


def test_network_metric_failure_reaches_its_documented_fallback():
    result = selectability_methods.calculate_network_metrics(None)
    assert result["n_components"] == 1


def test_driver_node_analysis_writes_its_plots(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "markov_driver", ROOT / "Network-Dynamics" / "3_Markov_Blanket_Analysis.py"
    )
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    A, X = _issue_input()
    markov = MarkovBlanket(A)
    partition = markov.get_blanket(0)
    result = driver.analyze_node_blanket(0, X, markov, tmp_path, partition)
    assert result["structure"]["size"] == len(partition["blanket"]) > 1
    assert result["dynamics"]["network_structure"]["density"] == pytest.approx(result["structure"]["density"])
    assert (tmp_path / "node_0" / "blanket_summary_0.png").stat().st_size > 0
    assert list((tmp_path / "node_0" / "information").glob("*.png"))
