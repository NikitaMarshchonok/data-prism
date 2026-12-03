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

    ``absorb`` optionally labels each row's period.  One fixed effect per
    period is then removed by demeaning within periods (Frisch-Waugh-Lovell),
    so a shock shared by every entity in a period, such as a holiday or a
    match day, cannot masquerade as a relationship.  ``X`` must then not
    contain an intercept.  The period effects are not entity-specific, so
    their leverage enters each entity block as ``I - H_D,gg`` (constant
    blocks ``J / n_t`` for the rows an entity has in period ``t``).  The CR2
    adjustment becomes ``A_g = M_g^(-1/2) L_g^(-1/2)`` with
    ``L_g = I - H_D,gg`` and ``M_g = L_g^(-1/2) (I - H_gg) L_g^(-1/2)``, which
    satisfies ``A_g (I - H_gg) A_g' = I`` and therefore keeps CR2 unbiased
    under the working model while every step stays a k x k computation.
    """

    def __init__(
        self,
        y: Sequence[float],
        X: np.ndarray,
        clusters: Sequence[object],
        absorb: Optional[Sequence[object]] = None,
    ):
        y = np.asarray(y, dtype=float)
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or len(y) != len(X):
            raise ValueError("y and X must have matching rows")
        codes = _cluster_codes(clusters)
        if len(codes) != len(y):
            raise ValueError("clusters must label every row")
        order = np.argsort(codes, kind="stable")
        y, X, codes = y[order], X[order], codes[order]
        boundaries = np.r_[True, codes[1:] != codes[:-1]]
        self._starts = np.flatnonzero(boundaries)
        self._cluster = np.cumsum(boundaries) - 1
        self.cluster_count = int(len(self._starts))
        self.rows, self.parameters = X.shape

        self._periods = None
        if absorb is not None:
            periods = _cluster_codes(absorb)
            if len(periods) != len(order):
                raise ValueError("absorb must label every row")
            periods = periods[order]
            period_size = np.bincount(periods).astype(float)
            y = y - (np.bincount(periods, weights=y) / period_size)[periods]
            X = X - np.column_stack([
                (np.bincount(periods, weights=X[:, column]) / period_size)[periods]
                for column in range(X.shape[1])
            ]) if X.shape[1] else X
            cell, cell_index = np.unique(self._cluster * (int(periods.max()) + 1) + periods, return_inverse=True)
            cell_size = np.bincount(cell_index).astype(float)
            cell_period = periods[np.unique(cell_index, return_index=True)[1]]
            cell_cluster = self._cluster[np.unique(cell_index, return_index=True)[1]]
            share = cell_size / period_size[cell_period]
            self._periods = periods
            self._period_size = period_size
            self._cell_index = cell_index
            self._cell_size = cell_size
            self._cell_period = cell_period
            self._cell_cluster = cell_cluster
            self._cell_scale = np.where(
                share < 1.0 - _LEVERAGE_TOLERANCE,
                1.0 / np.sqrt(np.clip(1.0 - share, _LEVERAGE_TOLERANCE, None)) - 1.0,
                -1.0,
            )
        self.y, self.X = y, X
        self.absorbed_periods = int(len(self._period_size)) if self._periods is not None else 0

        gram = self.X.T @ self.X
        eigenvalues = np.linalg.eigvalsh(gram)
        if eigenvalues[0] <= _SINGULAR_TOLERANCE * max(eigenvalues[-1], 1.0):
            raise np.linalg.LinAlgError("design matrix is rank deficient")
        self.bread = np.linalg.inv(gram)
        self.bread = (self.bread + self.bread.T) / 2.0
        self.beta = self.bread @ (self.X.T @ self.y)
        self.residuals = self.y - self.X @ self.beta
        self._Y = np.column_stack([self._period_root(self.X[:, column]) for column in range(self.parameters)])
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

    def _period_root(self, vector: np.ndarray) -> np.ndarray:
        """``L^(-1/2) v``: rescale each entity-period cell's mean component."""
        if self._periods is None:
            return vector
        means = np.bincount(self._cell_index, weights=vector, minlength=len(self._cell_size)) / self._cell_size
        return vector + (self._cell_scale * means)[self._cell_index]

    def _cr2_adjustment(self) -> np.ndarray:
        """Per-entity ``T_g`` with ``M_g^(-1/2) = I + Y_g T_g Y_g'`` and ``Y = L^(-1/2) X``."""
        eigenvalues, eigenvectors = np.linalg.eigh(self.bread)
        root = (eigenvectors * np.sqrt(np.clip(eigenvalues, 0.0, None))) @ eigenvectors.T
        k = self.parameters
        outer = np.empty((self.cluster_count, k, k))
        for row in range(k):
            outer[:, row, :] = self._per_cluster(self._Y * self._Y[:, [row]])
        leverage = root @ outer @ root
        values, vectors = np.linalg.eigh((leverage + np.swapaxes(leverage, 1, 2)) / 2.0)
        values = np.clip(values, 0.0, None)
        remaining = 1.0 - values
        inverse_root = np.where(remaining > _LEVERAGE_TOLERANCE, 1.0 / np.sqrt(np.clip(remaining, _LEVERAGE_TOLERANCE, None)), 0.0)
        scale = np.where(values > _LEVERAGE_TOLERANCE, (inverse_root - 1.0) / np.where(values > 0, values, 1.0), 0.0)
        rotated = root @ vectors
        return (rotated * scale[:, None, :]) @ np.swapaxes(rotated, 1, 2)

    def _model_root(self, vector: np.ndarray) -> np.ndarray:
        totals = self._per_cluster(self._Y * vector[:, None])
        shifted = np.einsum("gij,gj->gi", self._adjustment, totals)
        return vector + np.einsum("ij,ij->i", self._Y, shifted[self._cluster])

    def _adjust(self, vector: np.ndarray) -> np.ndarray:
        """Apply the block-diagonal CR2 matrix ``A = M^(-1/2) L^(-1/2)``."""
        return self._model_root(self._period_root(vector))

    def _adjust_transpose(self, vector: np.ndarray) -> np.ndarray:
        """Apply ``A' = L^(-1/2) M^(-1/2)``."""
        return self._period_root(self._model_root(vector))

    def _period_totals(self, vector: np.ndarray):
        """Sparse entity x period matrix of ``sum(v) / sqrt(n_t)`` per cell."""
        from scipy import sparse

        sums = np.bincount(self._cell_index, weights=vector, minlength=len(self._cell_size))
        values = sums / np.sqrt(self._period_size[self._cell_period])
        return sparse.csr_matrix(
            (values, (self._cell_cluster, self._cell_period)),
            shape=(self.cluster_count, len(self._period_size)),
        )

    def _wishart_moments(self, L: np.ndarray) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """Mean and variance of each element of ``L V L'`` under a working i.i.d. model.

        With ``a_s = A' X B l_s`` split by entity and ``M`` the residual maker,
        the estimate is ``e' G_s G_t' e`` with ``G_s = M [a_s1 ... a_sG]``.  Its
        mean is ``tr(B_st)`` and its variance ``tr(B_ts B_ts) + tr(B_ss B_tt)``
        where ``B_st = G_s' G_t = D_st - C_s W C_t' - F_s F_t'``.  ``D`` is
        diagonal, ``C`` is G x k and ``F`` (absorbed periods only) is a sparse
        G x periods matrix, so no G x G matrix is ever formed.
        """
        q = L.shape[0]
        adjusted = [self._adjust_transpose(self.X @ (self.bread @ row)) for row in L]
        C = [self._per_cluster(self.X * vector[:, None]) for vector in adjusted]
        F = [self._period_totals(vector) for vector in adjusted] if self._periods is not None else None
        W = self.bread
        D, CC, cross, FF, FC, fcross = {}, {}, {}, {}, {}, {}
        CW = [matrix @ W for matrix in C]
        for s in range(q):
            for t in range(q):
                D[s, t] = self._per_cluster(adjusted[s] * adjusted[t])
                CC[s, t] = C[s].T @ C[t]
                cross[s, t] = np.einsum("gi,gi->g", CW[s], C[t])
                if F is not None:
                    FF[s, t] = (F[s].T @ F[t]).toarray()
                    FC[s, t] = np.asarray(F[s].T @ C[t])
                    fcross[s, t] = np.asarray(F[s].multiply(F[t]).sum(axis=1)).ravel()

        def trace(s: int, t: int) -> float:
            value = D[s, t].sum() - np.trace(W @ CC[t, s])
            if F is not None:
                value -= fcross[s, t].sum()
            return float(value)

        def trace_product(a: int, b: int, c: int, d: int) -> float:
            value = (
                np.dot(D[a, b], D[c, d])
                - np.dot(D[a, b], cross[c, d])
                - np.dot(D[c, d], cross[a, b])
                + np.trace(W @ CC[b, c] @ W @ CC[d, a])
            )
            if F is not None:
                value += (
                    - np.dot(D[a, b], fcross[c, d])
                    - np.dot(D[c, d], fcross[a, b])
                    + np.trace(W @ FC[c, b].T @ FC[d, a])
                    + np.trace(FC[b, c] @ W @ FC[a, d].T)
                    + np.trace(FF[b, c] @ FF[d, a])
                )
            return float(value)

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


def group_design(levels: np.ndarray, level_count: int, absorbed: bool = False) -> np.ndarray:
    """Cell means, or (with absorbed period effects) differences from the first level."""
    design = cell_means_design(levels, level_count)
    return design[:, 1:] if absorbed else design


def group_difference(level_count: int, left: int, right: int, absorbed: bool = False) -> np.ndarray:
    """Contrast for ``level left - level right`` in either coding."""
    contrast = difference_contrast(level_count, left, right)
    return contrast[:, 1:] if absorbed else contrast


def group_equality(level_count: int, absorbed: bool = False) -> np.ndarray:
    """Every level equal to every other, in either coding."""
    return np.eye(level_count - 1) if absorbed else equal_means_contrast(level_count)


def adjusted_level_means(
    model: "ClusterRobustOLS",
    levels: np.ndarray,
    level_count: int,
    overall_mean: float,
    absorbed: bool = False,
) -> np.ndarray:
    """Level means whose differences are the model's (period-adjusted) differences."""
    # Columns after the group coding are nuisance terms and are not level effects.
    if not absorbed:
        return np.asarray(model.beta[:level_count], dtype=float)
    effects = np.r_[0.0, model.beta[: level_count - 1]]
    shares = np.bincount(levels, minlength=level_count) / len(levels)
    return overall_mean + effects - float(shares @ effects)

