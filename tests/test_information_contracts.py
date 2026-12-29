"""Known answers for paired information estimates and their graph consumers."""
from itertools import combinations
import json
import math

import networkx as nx
import numpy as np
import pytest

from Methods import mi_methods as mi
from Methods.information_theory.blanket_estimators import calculate_conditional_entropy, calculate_entropy
from Methods.markov_blanket_methods import MarkovBlanket


def test_values_summary_uses_each_pair_once_and_accepts_an_estimator():
    x = np.array([0, 0, 1, 1])
    y = np.array([0, 1, 0, 1])
    values = np.column_stack((x, y, x))
    result = mi.apply_all_MI_measures_from_values(values)
    expected = math.log(2) * np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]])
    np.testing.assert_allclose(result["mi_matrix"], expected, atol=1e-14)
    assert result["average_mi"] == pytest.approx(math.log(2) / 3)
    assert result["min_mi"] == pytest.approx(math.log(2))
    assert result["max_mi"] == pytest.approx(math.log(2))
    in_bits = mi.apply_all_MI_measures_from_values(values, mi.mutual_information_histogram)
    assert in_bits["max_mi"] == pytest.approx(1.0)
    zeros = mi.apply_all_MI_measures_from_values(np.zeros((4, 2)))
    assert zeros["min_mi"] == zeros["max_mi"] == zeros["average_mi"] == 0.0


def test_graph_uses_complete_series_in_node_iteration_order():
    graph = nx.Graph()
    # Preserve four samples per histogram bin without tied neighbour radii.
    x = np.arange(40, dtype=float) + np.arange(40, dtype=float) ** 2 / 10000
    graph.add_node("last", value=x)
    graph.add_node("first", value=np.ones_like(x))
    graph.add_node("middle", value=x.copy())
    matrices = mi.calculate_mi_matrix(graph)
    summary = mi.apply_all_MI_measures(graph)
    assert matrices["histogram"][0, 2] == pytest.approx(math.log2(10))
    for name, matrix in matrices.items():
        assert matrix[0, 2] > 0
        np.testing.assert_array_equal(matrix, matrix.T)
        np.testing.assert_allclose(matrix[1], 0, atol=1e-12)
        assert summary[f"{name}_mi"] == pytest.approx(matrix[0, 2] / 3)


@pytest.mark.parametrize("value", [None, 1, [0, 1, 2], [0] * 5, [1, 2, 3, np.nan]])
def test_graph_refuses_unusable_or_unpaired_observations(value):
    graph = nx.Graph()
    graph.add_node(0, value=np.arange(4))
    graph.add_node(1, value=value)
    with pytest.raises(ValueError):
        mi.apply_all_MI_measures(graph)


def test_entropy_uses_the_joint_distribution_in_bits():
    x = np.array([0, 0, 1, 1])
    y = np.array([0, 1, 0, 1])
    assert calculate_entropy(x, bins=2) == pytest.approx(1.0)
    assert calculate_conditional_entropy(x, 100 + x, bins=2) == pytest.approx(0.0)
    assert calculate_conditional_entropy(x, y, bins=2) == pytest.approx(1.0)
    # At Y=0, X is fixed. At Y=1, X is a fair bit.
    assert calculate_conditional_entropy([0, 0, 0, 1], x, bins=2) == pytest.approx(0.5)
    assert calculate_conditional_entropy(x, np.ones(4)) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        calculate_entropy(np.column_stack((x, y)))
    with pytest.raises(ValueError):
        calculate_conditional_entropy(x, y[:-1])
    with pytest.raises(ValueError):
        calculate_conditional_entropy(x, [0, 1, 0, np.inf])


@pytest.mark.parametrize("force_valid", [True, False])
def test_xor_has_one_bit_given_parity_and_zero_given_the_first_bit(force_valid):
    x = np.array([0, 0, 1, 1])
    y = np.array([0, 1, 0, 1])
    parity = x ^ y
    cmi = mi.calculate_conditional_mutual_information
    assert cmi(x, y, parity, force_valid) == pytest.approx(math.log(2))
    assert cmi(x, y, np.column_stack((parity, x)), force_valid) == pytest.approx(0.0)
    assert cmi(x, x, x, force_valid) == pytest.approx(0.0)
    assert cmi(x, y, np.zeros(4), force_valid) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        cmi(x, y, parity[:-1], force_valid)
    with pytest.raises(ValueError):
        cmi(x, y, [0, 1, 0, np.nan], force_valid)


def test_cmi_preserves_integer_labels_with_float_conditioning_columns():
    x = np.array([2**54, 2**54, 2**54 + 1, 2**54 + 1], dtype=np.int64)
    assert mi.calculate_conditional_mutual_information(x, x, np.zeros(4)) == pytest.approx(math.log(2))


@pytest.mark.parametrize(
    ("x", "y", "message"),
    [
        ([0, 0, 1, 1], [0, 1, 0, 1], "Tied kth neighbor"),
        ([0, 0, 1, 1], [0, 0, 1, 1], "Zero neighbor"),
        (2**54 + np.array([0, 0, 1, 1]), [0., 0., 1., 1.], "Zero neighbor"),
        (1000 + np.array([0., 0.5, 1., 2.]), [0., 0.5, 1., 2.], "Tied kth neighbor"),
    ],
)
def test_graph_mi_refuses_ambiguous_continuous_estimates(x, y, message):
    graph = nx.Graph()
    graph.add_node(0, value=x)
    graph.add_node(1, value=y)
    for estimator in (mi.calculate_mi_matrix, mi.apply_all_MI_measures):
        with pytest.raises(ValueError, match=message):
            estimator(graph)


def test_graph_mi_is_zero_for_a_constant_node_with_ties():
    graph = nx.Graph()
    graph.add_node(0, value=[0, 0, 0, 1])
    graph.add_node(1, value=[1, 1, 1, 1])
    for matrix in mi.calculate_mi_matrix(graph).values():
        np.testing.assert_allclose(matrix, 0, atol=1e-12)


@pytest.mark.parametrize("method", ["ksg", "auto"])
def test_continuous_cmi_rejects_zero_distance_below_the_kth_neighbor(method):
    values = np.array([0, 0, 0, 0.5])
    with pytest.raises(ValueError, match="Zero neighbor distance"):
        mi.calculate_conditional_mutual_information(values, values, values, method=method, k=3)


@pytest.mark.parametrize("method", ["ksg", "auto"])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_continuous_cmi_rejects_positive_kth_distance_ties(method, k):
    values = np.array([0.0, 0.5, 1.0, 2.0])
    with pytest.raises(ValueError, match="Tied kth neighbor"):
        mi.calculate_conditional_mutual_information(values, values, values, method=method, k=k)


def test_equal_width_integer_bins_preserve_translated_midpoints():
    values = np.array([0, 3, 4, 8], dtype=np.int64)
    for offset in (0, 2**54, -(2**54)):
        x = values + offset
        assert calculate_entropy(x, bins=2) == pytest.approx(1.0)
        assert calculate_conditional_entropy(x, np.ones(4), bins=2) == pytest.approx(1.0)


@pytest.mark.parametrize("method", ["auto", "ksg"])
def test_translations_preserve_strict_marginal_counts_and_ties(method):
    z = np.array([0., 0.5, 1.5, 3.5])
    x = z + 7
    cmi = mi.calculate_conditional_mutual_information
    assert cmi(x, x, z, method=method, force_valid=False) == pytest.approx(0)
    tied = 1000 + np.array([0., 0.5, 1., 2.])
    with pytest.raises(ValueError, match="Tied kth neighbor"):
        cmi(tied, tied, tied, method=method)


@pytest.mark.parametrize("method", ["auto", "ksg"])
def test_reflected_cluster_keeps_strict_counts_and_rejects_ties(method):
    # The small gaps at the upper end lose precision on standardization.
    z = np.array([0., 120., 122., 126., 127.]) / 128
    x = 1 - z
    cmi = mi.calculate_conditional_mutual_information
    assert cmi(x, x, z, method=method, force_valid=False) == pytest.approx(0)
    tied = np.array([0., 100., 101., 102., 103., 104.]) / 128
    with pytest.raises(ValueError, match="Tied kth neighbor"):
        cmi(tied, tied, tied, method=method)


def test_graph_mi_preserves_distances_after_reflection():
    z = np.array([0., 120., 122., 126., 127.]) / 128
    graph = nx.Graph()
    graph.add_node(0, value=1 - z)
    graph.add_node(1, value=z)
    # Both marginal counts are three, giving psi(5) - psi(3).
    assert mi.calculate_mi_matrix(graph)["kraskov"][0, 1] == pytest.approx(7 / 12)


def test_graph_mi_preserves_translated_and_mixed_dtype_coordinates():
    z = np.array([0., 0.5, 1.5, 3.5])
    for x in (z, z + 7, 2**54 + np.array([0, 1, 3, 7])):
        graph = nx.Graph()
        graph.add_node(0, value=x)
        graph.add_node(1, value=z)
        assert mi.calculate_mi_matrix(graph)["kraskov"][0, 1] == pytest.approx(1 / 3)


def test_float_bin_edges_preserve_offsets_and_samples_straddling_a_midpoint():
    limit = np.finfo(float).max
    for x in (
        2**53 + np.array([0., 4., 6., 10.]),
        np.array([-limit, -1e307, 1e307, limit]),
        np.array([-1., -(2.0**-55), 2.0**-55, 1.]),
    ):
        assert calculate_entropy(x, bins=2) == pytest.approx(1)
        assert calculate_conditional_entropy(x, np.ones(4), bins=2) == pytest.approx(1)


def test_continuous_cmi_matches_strict_neighbor_counts():
    # Counts (Z, XZ, YZ) at the second neighbor radius, including the sample:
    # (3,2,3), (5,3,2), (4,3,3), (4,3,3), (5,3,2), (5,3,3), (3,3,2).
    # Substituting psi(m) = H_(m-1) - Euler's constant gives 11/84 nats.
    x = [0.0, 0.1, 0.4, 1.5, 2.8, 2.9, 3.1]
    y = [1.1, -0.1, 0.8, 1.6, 3.7, 1.9, 2.6]
    z = [1.4, 1.0, -1.1, 1.1, -0.2, 0.3, 0.1]
    cmi = mi.calculate_conditional_mutual_information
    assert cmi(x, y, z, k=2) == pytest.approx(11 / 84)
    with pytest.raises(ValueError):
        cmi(x, y, z, k=len(x))


def test_continuous_cmi_matches_conditional_gaussian_reference():
    # Given Z, X has unit innovation variance and Y = X + unit noise.
    z, innovation, noise = np.random.default_rng(42).normal(size=(3, 2000))
    x = z + innovation
    y = x + noise
    cmi = mi.calculate_conditional_mutual_information
    assert cmi(x, y, z) == pytest.approx(0.5 * math.log(2), abs=0.06)
    assert cmi(x, z + noise, z) == pytest.approx(0, abs=0.05)
    assert cmi(x, y, z) == pytest.approx(cmi(y, x, z), abs=1e-12)


def test_blanket_overlap_and_reachable_distances_survive_disconnection():
    # Path 0-1-2 and isolated nodes 3 and 4. Blankets 0 and 2 share only 1.
    graph = nx.Graph()
    graph.add_nodes_from(range(5))
    graph.add_edges_from([(0, 1), (1, 2)])
    results = MarkovBlanket(nx.to_numpy_array(graph)).get_blanket_relationships()
    assert sum(map(len, results.values())) == 20
    assert results[0][2] == {"overlap": 1.0, "overlap_ratio": 1 / 3, "distance": 2.0}
    assert results[2][0] == results[0][2]
    assert results[0][3] == {"overlap": 0.0, "overlap_ratio": 0.0, "distance": None}
    assert results[3][4] == results[0][3]
    json.dumps(results, allow_nan=False)


@pytest.mark.parametrize("n_nodes", range(3, 7))
def test_pair_indices_and_node_statistics_follow_upper_triangle_order(n_nodes):
    pairs = list(combinations(range(n_nodes), 2))
    for index, (i, j) in enumerate(pairs):
        assert mi.get_pair_index(i, j, n_nodes) == mi.get_pair_index(j, i, n_nodes) == index
    scores = np.arange(1, len(pairs) + 1)[None, :]
    stats = mi.calculate_node_mi_stats(scores, np.ones((n_nodes, n_nodes)))
    for node in range(n_nodes):
        expected = [index + 1 for index, pair in enumerate(pairs) if node in pair]
        assert stats[str(node)]["mean_mi"] == pytest.approx(np.mean(expected))
        assert stats[str(node)]["max_mi"] == max(expected)
    with pytest.raises(ValueError):
        mi.get_pair_index(1, 1, n_nodes)


def test_pair_index_uses_wide_arithmetic_for_numpy_indices():
    assert mi.get_pair_index(np.int8(18), np.int8(19), np.int8(20)) == 189
