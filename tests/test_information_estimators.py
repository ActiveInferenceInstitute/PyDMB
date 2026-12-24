"""Invariants for the mutual-information estimators.

These pin the properties a mutual-information estimate must have regardless of
the data: symmetry in its arguments, invariance to sample order, a known value
for identical discrete series, and the closed-form Gaussian reference. They do
not certify the estimators as statistically calibrated.
"""

import math

import numpy as np
import pytest

from Methods.information_theory import estimators
from Methods.information_theory import time_series


def _correlated(seed, size=2000, slope=0.8):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=size)
    y = slope * x + math.sqrt(1.0 - slope**2) * rng.normal(size=size)
    return rng, x, y


def test_kraskov_is_symmetric_and_invariant_to_sample_order():
    rng, x, y = _correlated(1)
    direct = estimators.kraskov_estimator(x, y)
    assert direct > 0.05
    assert estimators.kraskov_estimator(y, x) == pytest.approx(direct, abs=1e-12)
    order = rng.permutation(x.size)
    assert estimators.kraskov_estimator(x[order], y[order]) == pytest.approx(direct, abs=1e-12)


def test_kraskov_reports_no_dependence_for_independent_or_constant_series():
    rng = np.random.default_rng(2)
    x = rng.normal(size=2000)
    assert estimators.kraskov_estimator(x, rng.normal(size=2000)) < 0.02
    assert estimators.kraskov_estimator(np.ones(2000), rng.normal(size=2000)) == pytest.approx(
        0.0, abs=1e-12
    )


def test_binned_estimator_recovers_entropy_for_an_identical_series():
    rng = np.random.default_rng(3)
    uniform = rng.uniform(size=20000)
    assert estimators.binned_estimator(uniform, uniform, n_bins=20) == pytest.approx(
        math.log(20), abs=0.02
    )
    independent = rng.uniform(size=20000)
    assert estimators.binned_estimator(uniform, independent, n_bins=20) < 0.05
    assert estimators.binned_estimator(uniform, independent, n_bins=20) == pytest.approx(
        estimators.binned_estimator(independent, uniform, n_bins=20), abs=1e-12
    )


def test_gaussian_estimator_matches_the_closed_form_for_sample_correlation():
    _, x, y = _correlated(4, size=5000, slope=0.6)
    rho = float(np.corrcoef(x, y)[0, 1])
    assert estimators.gaussian_estimator(x, y) == pytest.approx(
        -0.5 * math.log(1.0 - rho**2), rel=1e-9
    )


def test_gaussian_estimator_diverges_for_deterministic_linear_dependence():
    x = np.linspace(-1.0, 1.0, 101)
    with np.errstate(divide="ignore"):
        value = estimators.gaussian_estimator(x, 3.0 * x + 2.0)
    assert math.isinf(value) and value > 0


def test_preprocess_data_drops_nonfinite_samples_as_pairs():
    # The NaN in x and the Inf in y are at different indices; dropping either
    # series independently would silently pair the remaining values wrongly.
    x, y = estimators.preprocess_data([0.0, np.nan, 2.0, 3.0], [1.0, 2.0, np.inf, 4.0])
    np.testing.assert_allclose(x, [0.0, 1.0])
    np.testing.assert_allclose(y, [0.0, 1.0])


def test_preprocess_data_maps_constant_series_to_finite_values_and_refuses_short_input():
    x, y = estimators.preprocess_data([5.0, 5.0, 5.0], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(x, 0.0)
    assert np.isfinite(y).all()
    short_x, short_y = estimators.preprocess_data([1.0, np.nan], [1.0, 2.0])
    assert short_x.size == short_y.size == 0


def test_mi_timeseries_emits_one_finite_value_per_complete_window():
    rng = np.random.default_rng(5)
    data = np.column_stack([rng.normal(size=60), rng.normal(size=60)])
    for method in ("kraskov", "gaussian"):
        values = time_series.calculate_mi_timeseries(data, method=method, window_size=20)
        assert values.shape == (41,)
        assert np.isfinite(values).all()
        assert (values >= 0).all()


def test_compare_estimators_summarizes_the_reported_estimates():
    _, x, y = _correlated(6, size=3000, slope=0.7)
    result = estimators.compare_estimators(x, y)
    estimates = [result[name] for name in ("kraskov", "gaussian", "binned")]
    assert all(value >= 0.0 for value in estimates)
    assert result["mean"] == pytest.approx(float(np.mean(estimates)))
    assert result["std"] == pytest.approx(float(np.std(estimates)))
    assert result["cv"] == pytest.approx(result["std"] / (result["mean"] + 1e-10))
