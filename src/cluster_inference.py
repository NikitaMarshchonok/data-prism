"""Cluster-robust linear inference for rows that repeat the same entity.

When a table holds several rows per player, patient or store, the rows are
not independent: an ordinary t-test counts twenty rows of one player as
twenty independent players and reports far too many discoveries.  This
module fits ordinary least squares and estimates its uncertainty from the
variation between entities instead of between rows.

* The variance estimator is CR2 (Bell and McCaffrey, 2002): each entity's
  residuals are rescaled by ``(I - H_gg)^(-1/2)``, which removes the
  downward bias of the plain cluster sandwich when there are few entities.
* A single contrast is a t-test whose degrees of freedom come from the
  Bell-McCaffrey Satterthwaite approximation.  Unlike the rule of thumb
  ``G - 1`` this adapts to unbalanced designs, for example when only three
  of thirty players play in one position (Imbens and Kolesar, 2016).
* Several contrasts at once use a Hotelling-type F test whose degrees of
  freedom are found by matching the moments of the CR2 variance matrix to a
  Wishart distribution (in the spirit of Pustejovsky and Tipton, 2018).

Every quantity is computed per entity with at most ``k x k`` matrices, so
the cost grows linearly with rows and entities.
"""

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats


_LEVERAGE_TOLERANCE = 1e-10
_SINGULAR_TOLERANCE = 1e-10


@dataclass(frozen=True)
class ContrastTest:
    """A cluster-robust test of ``L beta = 0``."""

    estimate: tuple[float, ...]
    statistic: float
    df_numerator: int
    df_denominator: float
    p_value: float
    standard_error: Optional[float] = None

    def interval(self, confidence_level: float = 0.95) -> tuple[float, float]:
        """Confidence interval of a single contrast."""
        if self.standard_error is None:
            raise ValueError("intervals are defined for single contrasts only")
        quantile = float(stats.t.ppf(0.5 + confidence_level / 2.0, self.df_denominator))
        centre = self.estimate[0]
        return centre - quantile * self.standard_error, centre + quantile * self.standard_error


class ClusterRobustOLS:
    """Least squares with CR2 standard errors clustered by entity.

    ``clusters`` labels each row's entity; rows with the same label are
    allowed to be correlated in any way, rows of different entities are
    assumed independent.  The design must have full column rank.
    """

    def __init__(self, y: Sequence[float], X: np.ndarray, clusters: Sequence[object]):
        y = np.asarray(y, dtype=float)
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or len(y) != len(X):
            raise ValueError("y and X must have matching rows")
        codes = _cluster_codes(clusters)
        if len(codes) != len(y):
            raise ValueError("clusters must label every row")
        order = np.argsort(codes, kind="stable")
        self.y, self.X, codes = y[order], X[order], codes[order]
        boundaries = np.r_[True, codes[1:] != codes[:-1]]
        self._starts = np.flatnonzero(boundaries)
        self._cluster = np.cumsum(boundaries) - 1
        self.cluster_count = int(len(self._starts))
        self.rows, self.parameters = self.X.shape

        gram = self.X.T @ self.X
        eigenvalues = np.linalg.eigvalsh(gram)
        if eigenvalues[0] <= _SINGULAR_TOLERANCE * max(eigenvalues[-1], 1.0):
            raise np.linalg.LinAlgError("design matrix is rank deficient")
        self.bread = np.linalg.inv(gram)
        self.bread = (self.bread + self.bread.T) / 2.0
        self.beta = self.bread @ (self.X.T @ self.y)
        self.residuals = self.y - self.X @ self.beta
        self._adjustment = self._cr2_adjustment()
        scores = self._per_cluster(self.X * self._adjust(self.residuals)[:, None])
        meat = scores.T @ scores
        self.covariance = self.bread @ meat @ self.bread

    def test(self, L: np.ndarray) -> Optional[ContrastTest]:
        """Test ``L beta = 0``; ``None`` when the entities carry too little information."""
        L = np.atleast_2d(np.asarray(L, dtype=float))
        if L.shape[1] != self.parameters:
            raise ValueError("contrast has the wrong number of columns")
        q = L.shape[0]
        estimate = L @ self.beta
        variance = L @ self.covariance @ L.T
        variance = (variance + variance.T) / 2.0
        moments = self._wishart_moments(L)
        if moments is None:
            return None
        expected, variances = moments
        denominator = float(np.sum(variances))
        if denominator <= 0:
            return None
        eta = float(np.sum(expected ** 2 + np.outer(np.diag(expected), np.diag(expected))) / denominator)
        if q == 1:
            standard_error = float(np.sqrt(max(variance[0, 0], 0.0)))
            if standard_error <= 0 or not np.isfinite(eta) or eta <= 0:
                return None
            statistic = float(estimate[0] / standard_error)
            p_value = float(2.0 * stats.t.sf(abs(statistic), eta))
            return ContrastTest((float(estimate[0]),), statistic, 1, eta, p_value, standard_error)
        eigenvalues = np.linalg.eigvalsh(variance)
        if eigenvalues[0] <= _SINGULAR_TOLERANCE * max(eigenvalues[-1], 1e-300):
            return None
        df_denominator = eta - q + 1.0
        if not np.isfinite(eta) or df_denominator < 1.0:
            return None
        wald = float(estimate @ np.linalg.solve(variance, estimate))
        statistic = wald * df_denominator / (eta * q)
        p_value = float(stats.f.sf(statistic, q, df_denominator))
        return ContrastTest(tuple(float(value) for value in estimate), float(statistic), q, df_denominator, p_value)

    def _per_cluster(self, values: np.ndarray) -> np.ndarray:
        return np.add.reduceat(values, self._starts, axis=0)

    def _cr2_adjustment(self) -> np.ndarray:
        """Per-entity ``T_g`` with ``(I - H_gg)^(-1/2) = I + X_g T_g X_g'``."""
        eigenvalues, eigenvectors = np.linalg.eigh(self.bread)
        root = (eigenvectors * np.sqrt(np.clip(eigenvalues, 0.0, None))) @ eigenvectors.T
        k = self.parameters
        outer = np.empty((self.cluster_count, k, k))
        for row in range(k):
            outer[:, row, :] = self._per_cluster(self.X * self.X[:, [row]])
        leverage = root @ outer @ root
        values, vectors = np.linalg.eigh((leverage + np.swapaxes(leverage, 1, 2)) / 2.0)
        values = np.clip(values, 0.0, None)
        remaining = 1.0 - values
        inverse_root = np.where(remaining > _LEVERAGE_TOLERANCE, 1.0 / np.sqrt(np.clip(remaining, _LEVERAGE_TOLERANCE, None)), 0.0)
        scale = np.where(values > _LEVERAGE_TOLERANCE, (inverse_root - 1.0) / np.where(values > 0, values, 1.0), 0.0)
        rotated = root @ vectors
        return (rotated * scale[:, None, :]) @ np.swapaxes(rotated, 1, 2)

    def _adjust(self, vector: np.ndarray) -> np.ndarray:
        """Apply the block-diagonal CR2 matrix ``A`` to an n-vector."""
        totals = self._per_cluster(self.X * vector[:, None])
        shifted = np.einsum("gij,gj->gi", self._adjustment, totals)
        return vector + np.einsum("ij,ij->i", self.X, shifted[self._cluster])

    def _wishart_moments(self, L: np.ndarray) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """Mean and variance of each element of ``L V L'`` under a working i.i.d. model.

        With ``a_s = A X B l_s`` split by entity and ``M`` the residual maker,
        the estimate is ``e' G_s G_t' e`` with ``G_s = M [a_s1 ... a_sG]``.  Its
        mean is ``tr(B_st)`` and its variance ``tr(B_ts B_ts) + tr(B_ss B_tt)``
        where ``B_st = G_s' G_t = D_st - C_s W C_t'`` needs only k x k algebra.
        """
        q = L.shape[0]
        adjusted = [self._adjust(self.X @ (self.bread @ row)) for row in L]
        C = [self._per_cluster(self.X * vector[:, None]) for vector in adjusted]
        D = {}
        CW = [matrix @ self.bread for matrix in C]
        for s in range(q):
            for t in range(s, q):
                D[s, t] = D[t, s] = self._per_cluster(adjusted[s] * adjusted[t])
        products = {}
        for s in range(q):
            for t in range(q):
                products[s, t] = C[s].T @ C[t]
        cross = {}
        for s in range(q):
            for t in range(q):
                cross[s, t] = np.einsum("gi,gi->g", CW[s], C[t])

        def trace(s: int, t: int) -> float:
            return float(D[s, t].sum() - np.trace(self.bread @ products[t, s]))

        def trace_product(a: int, b: int, c: int, d: int) -> float:
            return float(
                np.dot(D[a, b], D[c, d])
                - np.dot(D[a, b], cross[c, d])
                - np.dot(D[c, d], cross[a, b])
                + np.trace(self.bread @ products[b, c] @ self.bread @ products[d, a])
            )

        expected = np.array([[trace(s, t) for t in range(q)] for s in range(q)])
        variances = np.array([
            [trace_product(t, s, t, s) + trace_product(s, s, t, t) for t in range(q)]
            for s in range(q)
        ])
        if not np.all(np.isfinite(expected)) or not np.all(np.isfinite(variances)):
            return None
        return expected, variances


def _cluster_codes(clusters: Sequence[object]) -> np.ndarray:
    codes, _ = pd.factorize(pd.Series(clusters).to_numpy(dtype=object), sort=False)
    codes = np.asarray(codes, dtype=np.int64)
    missing = codes < 0
    if missing.any():
        # A row without an entity label is its own entity.
        codes[missing] = codes.max(initial=-1) + 1 + np.arange(int(missing.sum()))
    return codes


def cell_means_design(levels: np.ndarray, level_count: int) -> np.ndarray:
    """One column per level, so each coefficient is that level's mean."""
    design = np.zeros((len(levels), level_count))
    design[np.arange(len(levels)), levels] = 1.0
    return design


def difference_contrast(level_count: int, left: int, right: int) -> np.ndarray:
    contrast = np.zeros((1, level_count))
    contrast[0, left], contrast[0, right] = 1.0, -1.0
    return contrast


def equal_means_contrast(level_count: int) -> np.ndarray:
    """Rows ``beta_j - beta_0`` for every level after the first."""
    contrast = np.zeros((level_count - 1, level_count))
    contrast[:, 0] = -1.0
    contrast[np.arange(level_count - 1), np.arange(1, level_count)] = 1.0
    return contrast
