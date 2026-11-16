import numpy as np
import pytest

from Methods import math_methods as math


def test_matrix_functions_use_matrix_not_elementwise_operations():
    nilpotent = np.array([[0.0, 1.0], [0.0, 0.0]])
    identity = np.eye(2)
    np.testing.assert_allclose(math.calculate_matrix_exponential(nilpotent), identity + nilpotent, atol=1e-12)
    np.testing.assert_allclose(math.calculate_matrix_logarithm(identity + nilpotent), nilpotent, atol=1e-12)
    np.testing.assert_allclose(math.calculate_matrix_sine(nilpotent), nilpotent, atol=1e-12)
    np.testing.assert_allclose(math.calculate_matrix_cosine(nilpotent), identity, atol=1e-12)
    np.testing.assert_allclose(math.calculate_matrix_tangent(nilpotent), nilpotent, atol=1e-12)


@pytest.mark.parametrize("operation", [
    math.calculate_matrix_exponential, math.calculate_matrix_logarithm,
    math.calculate_matrix_sine, math.calculate_matrix_cosine, math.calculate_matrix_tangent,
])
def test_nonsquare_matrix_rejected(operation):
    with pytest.raises(ValueError):
        operation(np.ones((2, 3)))


def test_singular_matrix_exponential_is_still_defined():
    np.testing.assert_allclose(math.calculate_matrix_exponential(np.zeros((2, 2))), np.eye(2), atol=1e-12)


@pytest.mark.parametrize("name", [
    "kl_entropy", "three_kl_mutual_information", "ksg1_mutual_information",
    "ksg2_mutual_information", "biksg_mutual_information", "gknn_mutual_information",
    "gknnnew_mutual_information", "discrete_continuous_mutual_information",
    "ross_discrete_continuous_mutual_information", "dc_gknn_entropy", "dc_mi_gknn",
    "dc_mi_gknn2", "kldirect", "kldirect2", "multi_kl_new",
    "gao_mixed_mutual_information", "discrete_continuous_mi_estimate",
    "adaptive_mutual_information", "gknnimproved_mutual_information",
])
def test_advertised_unqualified_estimators_fail_explicitly(name):
    with pytest.raises(NotImplementedError, match="P1"):
        math.AlgorithmFactory.get_algorithm(name)


def test_unknown_factory_name_does_not_evaluate_undefined_symbols():
    with pytest.raises(ValueError, match="not recognized"):
        math.AlgorithmFactory.get_algorithm("not-an-estimator")


def test_information_wrappers_do_not_return_nan_zero_or_guess_an_estimator():
    values = np.arange(8.0)
    calls = [
        (math.calculate_mi, (values, values)),
        (math.compute_entropy, (values,)),
        (math.apply_all_MI_measures, (None,)),
        (math.calculate_mi_matrix, (None,)),
        (math.node_pair_mi, (None, 0, 1)),
        (math.calculate_mutual_information, (values, values)),
    ]
    for operation, args in calls:
        with pytest.raises(NotImplementedError, match="P1"):
            operation(*args)
