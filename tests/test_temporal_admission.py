import numpy as np
import pytest

from Methods.analysis.core import analyze_dynamics
from Methods.analysis.markov_blanket import (
    analyze_temporal_evolution, calculate_synchronization, calculate_temporal_metrics,
)
from Methods.network_methods import calculate_synchronization as network_synchronization


def observations(count):
    time = np.arange(count, dtype=float)
    return np.column_stack((time, 2 * time + 1, time ** 2))


@pytest.mark.parametrize("count", [0, 1, 9, 10, 19])
def test_short_automatic_windows_reject_instead_of_zero_stride(count):
    with pytest.raises(ValueError, match="window"):
        analyze_temporal_evolution(observations(count), 0, [1, 2])


@pytest.mark.parametrize("window", [-1, 0, 1, 2.5, True, 21])
def test_invalid_or_oversized_explicit_windows_reject(window):
    with pytest.raises(ValueError):
        calculate_temporal_metrics(observations(20), 0, [1, 2], window_size=window)


def test_exact_window_is_observed_and_multivariate_correlation_has_correct_axes():
    metrics = calculate_temporal_metrics(observations(20), 0, [1], window_size=20)
    assert len(metrics) == 1
    assert metrics[0]["time"] == 0
    assert metrics[0]["synchronization"] == pytest.approx(1.0)
    node = np.arange(4.0)
    blanket = np.column_stack((2 * node, 4 * node))
    assert calculate_synchronization(node, blanket) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="zero-variance"):
        calculate_synchronization(node, np.ones((4, 2)))


def test_singleton_and_constant_blankets_are_unavailable_not_perfect():
    singleton = analyze_temporal_evolution(observations(20), 0, [1])
    assert singleton["temporal_metrics"]
    assert all(item["synchronization"] is None for item in singleton["temporal_metrics"])
    assert all(item["synchronization_status"] == "unavailable" for item in singleton["temporal_metrics"])
    assert singleton["temporal_metrics"][-1]["time"] == 20
    constant = observations(20)
    constant[:, 2] = 5
    result = analyze_temporal_evolution(constant, 0, [1, 2])
    assert all(item["synchronization"] is None for item in result["temporal_metrics"])


@pytest.mark.parametrize("members", [[], [1, 1], [3], {"blanket": [1]}])
def test_invalid_blanket_membership_is_not_silently_empty(members):
    with pytest.raises(ValueError):
        analyze_temporal_evolution(observations(20), 0, members)


def test_instantaneous_correlation_is_not_invented_for_multivariate_states():
    result = analyze_dynamics(np.array([[1.0, 2.0], [3.0, 4.0], [2.0, 5.0]]))
    assert result["temporal"]["0"]["mean_state"] == 1.5
    assert result["node_dynamics"]["0"]["mean_state"] == 2.0
    assert all(row["synchronization"] is None for row in result["temporal"].values())
    with pytest.raises(ValueError):
        analyze_dynamics(np.empty((0, 2)))


@pytest.mark.parametrize("values", [np.empty((0, 2)), np.ones((7, 2)), np.ones((20, 1)), np.ones((20, 2))])
def test_network_synchronization_rejects_short_or_undefined_correlations(values):
    with pytest.raises(ValueError):
        network_synchronization(values)
