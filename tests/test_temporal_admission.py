import numpy as np
from PIL import Image
import pytest

from Methods.analysis.core import analyze_dynamics
from Methods.analysis.markov_blanket import (
    analyze_temporal_evolution, calculate_synchronization, calculate_temporal_metrics,
)
from Methods.network_methods import calculate_synchronization as network_synchronization
from Methods.mi_methods import calculate_mi_timeseries, generate_faceted_mi_timeseries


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


def test_mi_timeseries_includes_the_first_and_last_complete_windows():
    samples = np.arange(21.0)
    values = np.column_stack((samples, samples))
    exact = calculate_mi_timeseries(values[:20], window_size=20)['gaussian'][:, 0]
    assert np.count_nonzero(exact) == 1
    assert exact[-1] > 0

    values[-1, 1] = -20
    longer = calculate_mi_timeseries(values, window_size=20)['gaussian'][:, 0]
    np.testing.assert_array_equal(longer[:-1], exact)
    assert 0 < longer[-1] < longer[-2]


def test_faceted_mi_outputs_render_from_real_node_states(tmp_path):
    values = np.column_stack(([0.1, 0.2, 0.3], [0.3, 0.2, 0.1]))
    generate_faceted_mi_timeseries({0.5: {2: {'node_values': values, 'graph_matrix': np.ones((2, 2))}}}, tmp_path)

    assert {path.name for path in (tmp_path / 'p0.50_n2').iterdir()} == {
        'mi_timeseries.png', 'mi_heatmap.png', 'dyad_traces.png', 'static_network.png', 'network_evolution.gif',
    }
    for path in tmp_path.rglob('*.png'):
        with Image.open(path) as image:
            image.verify()
    assert (tmp_path / 'faceted_mi_timeseries.png').is_file()
    with Image.open(tmp_path / 'p0.50_n2' / 'network_evolution.gif') as image:
        assert image.n_frames == len(values)
