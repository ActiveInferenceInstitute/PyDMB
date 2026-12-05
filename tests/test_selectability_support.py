"""Support contract for local selectability stability, correlation and diffusion."""
import logging
import math
import statistics
import warnings

import numpy as np
import pytest

from Methods.selectability_methods import SelectabilityAnalyzer


FOUR_VALUES = [0.1, 0.3, 0.6, 0.9]
FIVE_VALUES = [0.1, 0.3, 0.6, 0.9, 1.0]
LONG_VALUES = [0.5 + 0.4 * math.sin(0.7 * t) + 0.05 * t for t in range(30)]
PARAMETERS = dict(beta=2.0, gamma=0.5, temperature=0.7, learning_rate=0.3, noise_scale=0.4)
COMPLEXITY = 0.3


def derivatives_without_warnings(values):
    """Run the producer and fail on any NumPy runtime warning it emits."""
    values = np.asarray(values, dtype=float)
    delta_f = np.abs(np.diff(values)) + 0.05
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = SelectabilityAnalyzer(**PARAMETERS).calculate_selectability_derivatives(
            delta_f, COMPLEXITY, values)
    assert [str(warning.message) for warning in caught if issubclass(warning.category, RuntimeWarning)] == []
    return result, delta_f.tolist()


def reference(values, delta_f):
    """Independent standard-library evaluation of the documented formulas."""
    n_steps = len(values) - 1
    beta, gamma = PARAMETERS["beta"], PARAMETERS["gamma"]
    temperature, sigma = PARAMETERS["temperature"], PARAMETERS["noise_scale"]
    changes = [abs(values[i + 1] - values[i]) for i in range(n_steps)]
    variability = statistics.pstdev(changes) + 1e-10
    raw_weights = [math.exp(-change / variability) for change in changes]
    weights = [weight / math.fsum(raw_weights) for weight in raw_weights]
    weighted = [-(beta / temperature) * math.exp(-delta_f[i] / temperature) * COMPLEXITY ** gamma * weights[i]
                for i in range(n_steps)]
    window = min(20, n_steps // 4)
    stability = []
    for i in range(n_steps):
        local = values[max(0, i - window):min(n_steps, i + window)]
        stability.append(1.0 / (statistics.pstdev(local) + 1e-10) if local else math.nan)
    noise = [sigma * math.exp(-value) for value in stability]
    defined = not any(math.isnan(value) for value in stability)
    return {
        "weighted": weighted,
        "window": window,
        "stability": stability,
        "noise": noise,
        "diffusion": math.fsum(value * value for value in noise) / n_steps / 2 if defined else math.nan,
        "temporal": statistics.correlation(stability[:-1], stability[1:]) if defined else math.nan,
    }


@pytest.mark.parametrize("values, window, min_observations, defined", [
    pytest.param(FOUR_VALUES, 0, 0, False, id="four-value-reproducer"),
    pytest.param(FIVE_VALUES, 1, 1, True, id="five-value-window-boundary"),
    pytest.param(LONG_VALUES, 7, 7, True, id="longer-varying-trajectory"),
])
def test_local_stability_support_and_values(values, window, min_observations, defined):
    result, delta_f = derivatives_without_warnings(values)
    expected = reference(values, delta_f)

    assert result["support"] == {
        "trajectory_values": len(values),
        "window_size": window,
        "min_window_observations": min_observations,
        "stability_defined": defined,
        "temporal_correlation_defined": defined,
        "diffusion_defined": defined,
    }
    assert expected["window"] == window

    weighted = result["components"]["free_energy"]["weighted"]
    assert np.all(np.isfinite(weighted))
    np.testing.assert_allclose(weighted, expected["weighted"], rtol=1e-12)
    np.testing.assert_allclose(result["temporal_evolution"]["derivatives"], weighted, rtol=0)

    stability = result["components"]["stability"]
    exploration = result["components"]["exploration"]
    np.testing.assert_allclose(stability["values"], expected["stability"], rtol=1e-12)
    np.testing.assert_allclose(exploration["noise_scale"], expected["noise"], rtol=1e-12)
    for value in (stability["mean"], stability["temporal"], exploration["mean"],
                  exploration["diffusion"], result["statistics"]["diffusion_coefficient"]):
        assert math.isfinite(value) is defined
    if defined:
        assert stability["mean"] == pytest.approx(statistics.fmean(expected["stability"]), rel=1e-12)
        assert stability["temporal"] == pytest.approx(expected["temporal"], rel=1e-9)
        assert exploration["diffusion"] == pytest.approx(expected["diffusion"], rel=1e-12)
        assert result["statistics"]["diffusion_coefficient"] == exploration["diffusion"]
    else:
        assert all(math.isnan(value) for value in stability["values"] + exploration["noise_scale"])


def test_one_value_window_at_the_boundary_keeps_the_regularized_bound():
    result, _ = derivatives_without_warnings(FIVE_VALUES)
    stability = result["components"]["stability"]["values"]
    # The first window holds one observation: population SD 0, stability 1 / 1e-10.
    assert stability[0] == 1.0 / 1e-10
    assert stability[1] == pytest.approx(1.0 / (0.1 + 1e-10), rel=1e-12)
    assert stability[3] == pytest.approx(1.0 / (0.15 + 1e-10), rel=1e-12)


def test_constant_trajectory_has_undefined_lag_correlation_only():
    result, _ = derivatives_without_warnings([0.25] * 12)
    stability = result["components"]["stability"]
    assert stability["values"] == [1.0 / 1e-10] * 11
    assert math.isnan(stability["temporal"])
    assert result["support"]["stability_defined"] is True
    assert result["support"]["temporal_correlation_defined"] is False
    assert result["support"]["diffusion_defined"] is True
    assert result["components"]["exploration"]["diffusion"] == 0.0


@pytest.mark.parametrize("values", [[], [0.5]], ids=["empty", "one-value"])
def test_fewer_than_two_values_are_refused(values, caplog):
    with caplog.at_level(logging.ERROR, logger="Methods.selectability_methods"):
        result, _ = derivatives_without_warnings(values)
    assert result == {}
    assert "at least two trajectory values" in caplog.text


def test_four_node_topology_recovery_emits_no_empty_window_warnings(load_source):
    driver = load_source("Network-Dynamics/6_Perturbation_Recovery.py")
    graph = np.eye(4)
    values = np.tile(FOUR_VALUES, (25, 1))
    config = driver.PerturbationConfig(p=0.5, n=4, target_nodes=[0, 1, 2, 3], type="topology",
                                       eta=0, sigma=0, magnitude=1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        new_graph, counterfactual = driver.run_counterfactual_simulation(config, graph, values)
        recovery = driver.analyze_perturbation_recovery(values, counterfactual, new_graph, config)
    assert [str(warning.message) for warning in caught if issubclass(warning.category, RuntimeWarning)] == []
    assert recovery["selectability"]["theoretical_max"] == 4
