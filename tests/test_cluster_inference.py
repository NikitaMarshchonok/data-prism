import unittest

import numpy as np
from scipy import stats
from scipy.linalg import sqrtm

from src.cluster_inference import (
    ClusterRobustOLS,
    cell_means_design,
    difference_contrast,
    equal_means_contrast,
)


def _dense_reference(y, X, clusters, L):
    """CR2 and its degrees of freedom computed with full n x n matrices."""
    n = len(y)
    bread = np.linalg.inv(X.T @ X)
    hat = X @ bread @ X.T
    maker = np.eye(n) - hat
    residuals = maker @ y
    labels = np.unique(clusters)
    adjustment = np.zeros((n, n))
    meat = np.zeros((X.shape[1], X.shape[1]))
    for label in labels:
        index = np.flatnonzero(clusters == label)
        block = np.real(np.linalg.inv(sqrtm(np.eye(len(index)) - hat[np.ix_(index, index)])))
        adjustment[np.ix_(index, index)] = block
        score = X[index].T @ block @ residuals[index]
        meat += np.outer(score, score)
    covariance = bread @ meat @ bread
    columns = []
    for row in L:
        weights = adjustment @ X @ bread @ row
        matrix = np.zeros((n, len(labels)))
        for position, label in enumerate(labels):
            mask = clusters == label
            vector = np.zeros(n)
            vector[mask] = weights[mask]
            matrix[:, position] = maker @ vector
        columns.append(matrix)
    q = len(L)
    expected = np.array([[np.trace(columns[s].T @ columns[t]) for t in range(q)] for s in range(q)])

    def block(s, t):
        return columns[s].T @ columns[t]

    variances = np.array([
        [np.trace(block(t, s) @ block(t, s)) + np.trace(block(s, s) @ block(t, t)) for t in range(q)]
        for s in range(q)
    ])
    eta = np.sum(expected ** 2 + np.outer(np.diag(expected), np.diag(expected))) / variances.sum()
    return covariance, eta


class ClusterRobustOLSTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        sizes = rng.integers(1, 7, 12)
        clusters = np.repeat(np.arange(12), sizes)
        n = len(clusters)
        X = np.column_stack([np.ones(n), rng.normal(size=n), rng.integers(0, 2, n)])
        y = X @ [1.0, 0.5, 0.0] + rng.normal(size=n) + rng.normal(size=12)[clusters]
        order = rng.permutation(n)
        self.y, self.X, self.clusters = y[order], X[order], clusters[order]

    def test_matches_a_dense_computation_of_cr2_and_its_degrees_of_freedom(self):
        model = ClusterRobustOLS(self.y, self.X, self.clusters)
        for L in ([[0, 1, 0]], [[0, 0, 1]], [[0, 1, 0], [0, 0, 1]]):
            L = np.array(L, dtype=float)
            covariance, eta = _dense_reference(self.y, self.X, self.clusters, L)
            np.testing.assert_allclose(model.covariance, covariance, atol=1e-12)
            result = model.test(L)
            self.assertAlmostEqual(result.df_denominator + len(L) - 1, eta, places=9)

    def test_single_row_entities_reduce_to_hc2(self):
        rng = np.random.default_rng(1)
        n = 40
        X = np.column_stack([np.ones(n), rng.normal(size=n)])
        y = X @ [1.0, 2.0] + rng.normal(size=n) * (1 + np.abs(X[:, 1]))
        model = ClusterRobustOLS(y, X, np.arange(n))
        bread = np.linalg.inv(X.T @ X)
        leverage = np.einsum("ij,jk,ik->i", X, bread, X)
        residuals = y - X @ (bread @ X.T @ y)
        hc2 = bread @ (X.T * (residuals ** 2 / (1 - leverage))) @ X @ bread
        np.testing.assert_allclose(model.covariance, hc2, atol=1e-12)

    def test_balanced_entities_reproduce_the_t_test_on_entity_means(self):
        rng = np.random.default_rng(2)
        entities, rows = 12, 5
        clusters = np.repeat(np.arange(entities), rows)
        y = rng.normal(size=entities * rows) + rng.normal(size=entities)[clusters]
        means = y.reshape(entities, rows).mean(axis=1)
        overall = ClusterRobustOLS(y, np.ones((len(y), 1)), clusters).test(np.array([[1.0]]))
        self.assertAlmostEqual(overall.df_denominator, entities - 1, places=9)
        self.assertAlmostEqual(overall.standard_error, means.std(ddof=1) / np.sqrt(entities), places=12)
        groups = (np.arange(entities) < 5).astype(int)[clusters]
        model = ClusterRobustOLS(y, cell_means_design(groups, 2), clusters)
        difference = model.test(difference_contrast(2, 1, 0))
        welch = np.sqrt(means[:5].var(ddof=1) / 5 + means[5:].var(ddof=1) / 7)
        self.assertAlmostEqual(difference.standard_error, welch, places=12)
        self.assertAlmostEqual(difference.estimate[0], means[:5].mean() - means[5:].mean(), places=12)

    def test_unbalanced_designs_get_fewer_degrees_of_freedom_than_entities(self):
        rng = np.random.default_rng(3)
        clusters = np.repeat(np.arange(30), 10)
        groups = (np.arange(30) < 3).astype(int)[clusters]
        y = rng.normal(size=300) + rng.normal(size=30)[clusters]
        result = ClusterRobustOLS(y, cell_means_design(groups, 2), clusters).test(difference_contrast(2, 1, 0))
        self.assertLess(result.df_denominator, 5)

    def test_several_contrasts_use_an_f_test(self):
        rng = np.random.default_rng(4)
        clusters = np.repeat(np.arange(24), 6)
        groups = np.tile([0, 1, 2], 48)
        y = rng.normal(size=len(clusters)) + rng.normal(size=24)[clusters] + 0.8 * (groups == 2)
        model = ClusterRobustOLS(y, cell_means_design(groups, 3), clusters)
        result = model.test(equal_means_contrast(3))
        self.assertEqual(result.df_numerator, 2)
        self.assertGreater(result.df_denominator, 1)
        self.assertAlmostEqual(result.p_value, float(stats.f.sf(result.statistic, 2, result.df_denominator)))
        self.assertLess(result.p_value, 0.01)

    def test_interval_covers_the_estimate_with_t_quantiles(self):
        model = ClusterRobustOLS(self.y, self.X, self.clusters)
        result = model.test(np.array([[0.0, 1.0, 0.0]]))
        lower, upper = result.interval(0.9)
        half = stats.t.ppf(0.95, result.df_denominator) * result.standard_error
        self.assertAlmostEqual(upper - lower, 2 * half)
        with self.assertRaises(ValueError):
            model.test(np.eye(3)[1:]).interval()

    def test_rows_without_an_entity_stand_alone(self):
        clusters = np.array(["a", "a", None, None, "b", "b", "c", "c"], dtype=object)
        model = ClusterRobustOLS(np.arange(8.0), np.ones((8, 1)), clusters)
        self.assertEqual(model.cluster_count, 5)

    def test_rank_deficient_designs_are_refused(self):
        X = np.column_stack([np.ones(10), np.ones(10)])
        with self.assertRaises(np.linalg.LinAlgError):
            ClusterRobustOLS(np.arange(10.0), X, np.repeat(np.arange(5), 2))


if __name__ == "__main__":
    unittest.main()
