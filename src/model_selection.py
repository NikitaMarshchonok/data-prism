"""Prediction per row, chosen like a careful data scientist would choose it.

``src.ml_predictor`` compares two model families on a random split.  This
module is its second version, built around four decisions that matter more
than the choice of algorithm:

1. **How to validate** (``choose_scheme``).  The split must copy how the model
   will be used.  Rows of the same customer, patient or store are not
   independent: a random split lets the model recognise them and reports
   accuracy it will not have on new ones, so they are kept together
   (``group``).  With a time column the model will predict later rows from
   earlier ones, so it is trained on the past and tested on the latest rows
   (``time``).  Only otherwise are rows split at random (``random``).
2. **How complex a model** (the ladder).  A constant baseline, a linear model
   and gradient-boosted trees are scored on the same folds.  The next rung is
   taken only if it beats the current one by more than one standard error of
   their paired fold differences (the one-standard-error rule, Hastie,
   Tibshirani & Friedman 2009, 7.10): complexity has to earn its place.
3. **Can the probabilities be trusted** (binary targets).  Out-of-fold
   probabilities of the training rows show whether "70%" means 70%.  A
   calibration map (Platt or isotonic) is learned from them and kept only if
   it improves the Brier score on a split of those rows.
4. **Where to act** (binary targets).  With the cost of a false alarm and of a
   miss, the decision threshold minimises the expected cost on the
   out-of-fold probabilities; with calibrated probabilities theory puts it at
   ``cost_fp / (cost_fp + cost_fn)``.  Without costs the threshold stays at
   0.5 and the report asks for them.

Everything is decided on the training rows.  A final holdout (the latest
rows, unseen groups, or random rows, by the scheme) is touched once, for the
reported scores, a permutation test against the baseline, the calibration
and the cost at the chosen threshold.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.ml_predictor import MAX_CATEGORICAL_LEVELS, _infer_task_type, _prepare_features

REPORT_CONTRACT = "prediction-v2"
SCHEMES = ("random", "group", "time")
FOLDS = 5
HOLDOUT_SHARE = 0.2
PERMUTATIONS = 499
BOOTSTRAPS = 1000
INTERVAL_LEVEL = 0.95
# Repeated holdouts: on small tables one holdout is a small sample, and which rows land in it moves the
# score by ten points or more; on large tables one holdout is already precise and each repeat costs a fit.
REPEATS = ((5_000, 10), (50_000, 5))
ALPHA = 0.05
MIN_ROWS = 60
MAX_ROWS = 200_000
ISOTONIC_MIN_ROWS = 1000
SEED = 0


# ------------------------------------------------------------------ the split

def choose_scheme(frame: pd.DataFrame, *, time_column: Optional[str] = None,
                  group_column: Optional[str] = None) -> Tuple[str, str]:
    """(scheme, reason): time beats groups, groups beat random rows."""
    if time_column is not None:
        return "time", (f"rows have dates in '{time_column}': the model is trained on earlier rows and tested on "
                        "the latest ones, as it will be used")
    if group_column is not None:
        repeats = frame[group_column].value_counts()
        if int(repeats.max()) > 1 and len(repeats) >= FOLDS:
            return "group", (f"'{group_column}' repeats ({len(repeats)} units, up to {int(repeats.max())} rows each): "
                             "all rows of a unit stay on one side of every split, so the score is for new units")
        if int(repeats.max()) > 1:
            return "random", (f"'{group_column}' has only {len(repeats)} units, too few to hold whole units out; "
                              "rows are treated as independent records")
    return "random", "rows are treated as independent records"


def _ordered_cut(times: pd.Series, share: float) -> np.ndarray:
    """Boolean mask of the latest rows, about ``share`` of them, never splitting rows with the same time."""
    order = np.sort(times.to_numpy())
    cut = order[min(len(order) - 1, int(math.floor(len(order) * (1 - share))))]
    return (times >= cut).to_numpy()


def _holdout(y: pd.Series, scheme: str, times: Optional[pd.Series], groups: Optional[pd.Series],
             classification: bool, seed: int) -> np.ndarray:
    """Boolean mask of holdout rows."""
    if scheme == "time":
        return _ordered_cut(times, HOLDOUT_SHARE)
    if scheme == "group":
        splitter = (StratifiedGroupKFold if classification else GroupKFold)(n_splits=5, shuffle=True, random_state=seed)
        _, test = next(splitter.split(np.zeros(len(y)), y, groups))
    else:
        splitter = (StratifiedKFold if classification else KFold)(n_splits=5, shuffle=True, random_state=seed)
        _, test = next(splitter.split(np.zeros(len(y)), y))
    mask = np.zeros(len(y), dtype=bool)
    mask[test] = True
    return mask


def _folds(y: pd.Series, scheme: str, times: Optional[pd.Series], groups: Optional[pd.Series],
           classification: bool, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Cross-validation folds on the training rows, by the same scheme as the holdout."""
    if scheme == "time":
        # Expanding window: each fold trains on everything before a time cut and tests on the next block.
        unique = np.sort(times.unique())
        edges = np.linspace(0, len(unique), FOLDS + 2).astype(int)[1:]
        folds = []
        for start, stop in zip(edges[:-1], edges[1:]):
            if stop <= start:
                continue
            test = times.isin(unique[start:stop]).to_numpy()
            train = (times < unique[start]).to_numpy()
            if train.sum() and test.sum():
                folds.append((np.flatnonzero(train), np.flatnonzero(test)))
        return folds
    if scheme == "group":
        splits = (StratifiedGroupKFold if classification else GroupKFold)(n_splits=FOLDS, shuffle=True, random_state=seed)
        return list(splits.split(np.zeros(len(y)), y, groups))
    splits = (StratifiedKFold if classification else KFold)(n_splits=FOLDS, shuffle=True, random_state=seed)
    return list(splits.split(np.zeros(len(y)), y))


# ------------------------------------------------------------------ the ladder

def _preprocessor(numeric: List[Any], categorical: List[Any]) -> ColumnTransformer:
    """Fitted inside every fold: medians, scales and categories come from training rows only."""
    parts = []
    if numeric:
        parts.append(("numeric", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                                           ("scale", StandardScaler())]), numeric))
    if categorical:
        parts.append(("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="(missing)")),
            ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=MAX_CATEGORICAL_LEVELS,
                                     sparse_output=False)),
        ]), categorical))
    return ColumnTransformer(parts, remainder="drop")


@dataclass(frozen=True)
class Rung:
    name: str
    title: str
    model: Any


class RecentMean(RegressorMixin, BaseEstimator):
    """The mean of the latest ``share`` of the training rows (rows arrive in time order)."""

    def __init__(self, share: float = 0.1):
        self.share = share

    def fit(self, X, y):
        values = np.asarray(y, dtype=float)
        self.value_ = float(values[-max(1, int(round(values.size * self.share))):].mean())
        return self

    def predict(self, X):
        return np.full(len(X), self.value_)


class RecentShares(ClassifierMixin, BaseEstimator):
    """Class shares of the latest ``share`` of the training rows (rows arrive in time order)."""

    def __init__(self, share: float = 0.1):
        self.share = share

    def fit(self, X, y):
        values = np.asarray(y)
        self.classes_ = np.unique(values)
        recent = values[-max(1, int(round(values.size * self.share))):]
        counts = np.array([np.sum(recent == label) for label in self.classes_], dtype=float) + 0.5
        self.shares_ = counts / counts.sum()
        return self

    def predict_proba(self, X):
        return np.tile(self.shares_, (len(X), 1))

    def predict(self, X):
        return np.full(len(X), self.classes_[int(np.argmax(self.shares_))])


def ladder(task_type: str, seed: int = SEED, *, recent: bool = False) -> Tuple[Rung, ...]:
    """Baseline, linear, boosting.  Over time the baseline is the recent level, not the mean of all history."""
    if task_type == "regression":
        baseline = (Rung("baseline", "mean of the latest 10% of training rows", RecentMean()) if recent else
                    Rung("baseline", "mean of the training rows", DummyRegressor(strategy="mean")))
        return (baseline,
                Rung("linear", "ridge regression", Ridge(alpha=1.0)),
                Rung("boosting", "gradient-boosted trees",
                     HistGradientBoostingRegressor(max_iter=500, learning_rate=0.08, early_stopping=True,
                                                   n_iter_no_change=20, random_state=seed)))
    # No class weights: they distort probabilities; costs act at the threshold instead.
    baseline = (Rung("baseline", "class shares of the latest 10% of training rows", RecentShares()) if recent else
                Rung("baseline", "class shares of the training rows", DummyClassifier(strategy="prior")))
    return (baseline,
            Rung("linear", "logistic regression", LogisticRegression(max_iter=2000, C=1.0)),
            Rung("boosting", "gradient-boosted trees",
                 HistGradientBoostingClassifier(max_iter=500, learning_rate=0.08, early_stopping=True,
                                                    n_iter_no_change=20, random_state=seed)))


def _score(task_type: str, y_true, prediction, classes=None) -> float:
    """Higher is better: minus log loss for classes, minus MAE for numbers."""
    if task_type == "regression":
        return -float(mean_absolute_error(y_true, prediction))
    return -float(log_loss(y_true, np.clip(prediction, 1e-6, 1 - 1e-6) if prediction.ndim == 1 else prediction,
                           labels=classes))


def _row_losses(task_type: str, y_true, prediction, classes=None) -> np.ndarray:
    """The loss of every row (its mean is minus ``_score``): absolute error, or log loss."""
    truth = np.asarray(y_true)
    if task_type == "regression":
        return np.abs(truth.astype(float) - np.asarray(prediction, dtype=float))
    if prediction.ndim == 1:
        p = np.clip(prediction, 1e-6, 1 - 1e-6)
        return -(truth * np.log(p) + (1 - truth) * np.log(1 - p))
    probabilities = prediction / prediction.sum(axis=1, keepdims=True)
    index = np.searchsorted(np.asarray(classes, dtype=object), truth) if classes is not None else truth
    chosen = probabilities[np.arange(len(truth)), np.asarray(index, dtype=int)]
    return -np.log(np.clip(chosen, np.finfo(float).eps, 1.0))


def _resample_units(scheme: str, size: int, groups: Optional[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """Row indices of one bootstrap sample of the holdout, drawn the way its rows depend on each other."""
    if scheme == "group" and groups is not None:
        # Whole units (customers, patients): rows of one unit are not independent.
        labels, inverse = np.unique(groups, return_inverse=True)
        members = [np.flatnonzero(inverse == label) for label in range(len(labels))]
        picked = rng.integers(0, len(labels), len(labels))
        return np.concatenate([members[index] for index in picked])
    if scheme == "time":
        # Moving blocks of neighbouring rows: errors on nearby days are alike.
        block = max(1, int(round(size ** 0.5)))
        starts = rng.integers(0, max(1, size - block + 1), int(math.ceil(size / block)))
        return np.concatenate([np.arange(start, min(start + block, size)) for start in starts])[:size]
    return rng.integers(0, size, size)


def error_reduction_interval(model_losses: np.ndarray, baseline_losses: np.ndarray, *, scheme: str = "random",
                             groups: Optional[np.ndarray] = None, seed: int = SEED,
                             bootstraps: int = BOOTSTRAPS, level: float = INTERVAL_LEVEL) -> Dict[str, Any]:
    """How much smaller the model's errors are than the baseline's on the holdout, with a bootstrap range.

    One holdout is one sample of rows: on a few hundred rows the share moves by ten points or more
    when other rows land in it.  The range resamples the holdout's rows (whole units for a group
    split, blocks of neighbouring rows for a time split) and keeps the middle ``level`` of the shares."""
    model_losses, baseline_losses = np.asarray(model_losses, float), np.asarray(baseline_losses, float)
    total = float(baseline_losses.sum())
    estimate = 1 - float(model_losses.sum()) / total if total > 0 else None
    result: Dict[str, Any] = {"estimate": estimate, "low": None, "high": None, "level": level,
                              "method": f"bootstrap of holdout {'units' if scheme == 'group' else 'blocks' if scheme == 'time' else 'rows'}",
                              "bootstraps": bootstraps}
    if estimate is None or len(model_losses) < 10:
        return result
    rng = np.random.default_rng(seed)
    shares = []
    for _ in range(bootstraps):
        rows = _resample_units(scheme, len(model_losses), groups, rng)
        base = float(baseline_losses[rows].sum())
        if base > 0:
            shares.append(1 - float(model_losses[rows].sum()) / base)
    if len(shares) >= bootstraps // 2:
        tail = (1 - level) / 2
        result["low"], result["high"] = (float(value) for value in np.quantile(shares, [tail, 1 - tail]))
    return result


def repeat_count(rows: int, scheme: str) -> int:
    """How many holdout splits to score: one for a time split (the holdout must be the latest rows)."""
    if scheme == "time":
        return 1
    return next((count for limit, count in REPEATS if rows <= limit), 1)


def repeated_holdout_interval(estimates: Sequence[float], test_rows: int, train_rows: int, *,
                              level: float = INTERVAL_LEVEL) -> Dict[str, Any]:
    """Mean of the error reductions of several holdout splits, with the Nadeau-Bengio corrected t interval.

    The splits share rows, so their scores are not independent and the plain standard error is too small;
    Nadeau and Bengio (2003) inflate the variance by test/train: var * (1/k + test/train)."""
    values = np.asarray([value for value in estimates if value is not None and np.isfinite(value)], float)
    result: Dict[str, Any] = {"count": int(values.size), "estimates": [float(value) for value in values],
                              "estimate": float(values.mean()) if values.size else None, "low": None, "high": None,
                              "level": level, "method": "repeated holdout, Nadeau-Bengio corrected t interval"}
    if values.size < 3:
        return result
    from scipy import stats

    spread = float(values.std(ddof=1)) * math.sqrt(1 / values.size + test_rows / max(train_rows, 1))
    half = float(stats.t.ppf(0.5 + level / 2, values.size - 1)) * spread
    result["low"], result["high"] = result["estimate"] - half, result["estimate"] + half
    return result


def _predict(pipeline: Pipeline, X: pd.DataFrame, task_type: str, binary: bool) -> np.ndarray:
    if task_type == "regression":
        return pipeline.predict(X)
    probabilities = pipeline.predict_proba(X)
    return probabilities[:, 1] if binary else probabilities


def _climb(scores: Dict[str, np.ndarray], names: Sequence[str]) -> Tuple[str, List[Dict[str, Any]]]:
    """One-standard-error rule up the ladder on paired fold scores."""
    current = names[0]
    steps = []
    for name in names[1:]:
        difference = scores[name] - scores[current]
        mean = float(difference.mean())
        error = float(difference.std(ddof=1) / math.sqrt(difference.size)) if difference.size > 1 else float("inf")
        taken = mean > error
        steps.append({"from": current, "to": name, "gain": mean, "standard_error": error, "taken": bool(taken)})
        if taken:
            current = name
    return current, steps


# ------------------------------------------------------------- probabilities

def expected_calibration_error(probability: np.ndarray, outcome: np.ndarray, bins: int = 10) -> float:
    """Mean gap between predicted and observed rates over equal-width probability bins, weighted by rows."""
    edges = np.linspace(0, 1, bins + 1)
    index = np.clip(np.digitize(probability, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        mask = index == b
        if mask.any():
            total += mask.mean() * abs(float(outcome[mask].mean()) - float(probability[mask].mean()))
    return float(total)


def _calibrator(probability: np.ndarray, outcome: np.ndarray) -> Tuple[str, Callable[[np.ndarray], np.ndarray]]:
    if probability.size >= ISOTONIC_MIN_ROWS:
        model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(probability, outcome)
        return "isotonic", lambda values: model.predict(values)
    logit = np.log(np.clip(probability, 1e-6, 1 - 1e-6) / (1 - np.clip(probability, 1e-6, 1 - 1e-6)))
    model = LogisticRegression(C=1e6, max_iter=1000).fit(logit[:, None], outcome)

    def apply(values: np.ndarray) -> np.ndarray:
        clipped = np.clip(values, 1e-6, 1 - 1e-6)
        return model.predict_proba(np.log(clipped / (1 - clipped))[:, None])[:, 1]

    return "platt", apply


def _decide_calibration(probability: np.ndarray, outcome: np.ndarray, seed: int) -> Dict[str, Any]:
    """Learn a calibration map on half of the out-of-fold rows, keep it only if the other half's Brier improves."""
    rng = np.random.default_rng(seed)
    half = rng.permutation(probability.size) < probability.size // 2
    if outcome[half].min() == outcome[half].max() or outcome[~half].min() == outcome[~half].max():
        return {"used": False, "reason": "too few rows of one class to learn a calibration map"}
    _, trial = _calibrator(probability[half], outcome[half])
    before = brier_score_loss(outcome[~half], probability[~half])
    after = brier_score_loss(outcome[~half], trial(probability[~half]))
    method, apply = _calibrator(probability, outcome)
    used = after < before
    return {"used": bool(used), "method": method, "apply": apply if used else None,
            "check_brier_before": float(before), "check_brier_after": float(after),
            "reason": (f"{method} calibration lowered the Brier score on held-out training rows "
                       f"({before:.4f} to {after:.4f})" if used else
                       f"calibration did not lower the Brier score on held-out training rows ({before:.4f} to {after:.4f})")}


def _cost(outcome: np.ndarray, act: np.ndarray, costs: Mapping[str, float]) -> float:
    """Average cost per row of acting where ``act`` is true."""
    false_positive = np.sum(act & (outcome == 0)) * costs["false_positive"]
    false_negative = np.sum(~act & (outcome == 1)) * costs["false_negative"]
    return float((false_positive + false_negative) / max(outcome.size, 1))


def choose_threshold(probability: np.ndarray, outcome: np.ndarray, costs: Mapping[str, float]) -> float:
    """The threshold with the lowest average cost on these rows; ties go to the one nearest the theory."""
    theory = costs["false_positive"] / (costs["false_positive"] + costs["false_negative"])
    candidates = np.unique(np.r_[0.0, 1.0, theory, np.quantile(probability, np.linspace(0, 1, 201))])
    totals = np.array([_cost(outcome, probability >= value, costs) for value in candidates])
    best = np.flatnonzero(totals <= totals.min() + 1e-12)
    return float(candidates[best[np.argmin(np.abs(candidates[best] - theory))]])


def _validate_costs(costs: Optional[Mapping[str, float]]) -> Optional[Dict[str, float]]:
    if costs is None:
        return None
    try:
        clean = {"false_positive": float(costs["false_positive"]), "false_negative": float(costs["false_negative"])}
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("costs need numeric 'false_positive' and 'false_negative'") from error
    if not all(np.isfinite(value) and value >= 0 for value in clean.values()) or sum(clean.values()) <= 0:
        raise ValueError("costs must be non-negative and not both zero")
    return clean


# ------------------------------------------------------------------- the run

def _error(message: str, target: Optional[str] = None) -> Dict[str, Any]:
    return {"contract": REPORT_CONTRACT, "status": "error", "target": target, "summary": message}


def _permutation_p(task_type: str, y_true, prediction, classes, observed: float, seed: int, *,
                   ordered: bool = False) -> float:
    """How often outcomes shuffled against the fixed predictions score as well as the real ones.

    Rows in time order are autocorrelated: a free shuffle would break that and
    make two unrelated trends look related (spurious regression).  They are
    shifted in a circle instead, which keeps the autocorrelation.
    """
    values = np.asarray(y_true)
    if ordered:
        shifts = range(1, values.size)
        extreme = sum(_score(task_type, np.roll(values, shift), prediction, classes) >= observed for shift in shifts)
        return (extreme + 1) / values.size
    rng = np.random.default_rng(seed + 1000)
    extreme = sum(_score(task_type, rng.permutation(values), prediction, classes) >= observed for _ in range(PERMUTATIONS))
    return (extreme + 1) / (PERMUTATIONS + 1)


def select_model(frame: pd.DataFrame, target: str, *, time_column: Optional[str] = None,
                 group_column: Optional[str] = None, scheme: Optional[str] = None,
                 costs: Optional[Mapping[str, float]] = None, seed: int = SEED) -> Dict[str, Any]:
    """Validate by the data's structure, climb the model ladder, calibrate, set a cost threshold, test once."""
    if not isinstance(frame, pd.DataFrame) or target not in frame.columns:
        return _error("The target column is missing.", target)
    try:
        costs = _validate_costs(costs)
    except ValueError as error:
        return _error(str(error), target)
    data = frame.dropna(subset=[target])
    notes: List[str] = []
    if len(data) > MAX_ROWS:
        data = data.sample(MAX_ROWS, random_state=seed)
        notes.append(f"A random sample of {MAX_ROWS} rows was used.")
    if len(data) < MIN_ROWS:
        return _error(f"Prediction needs at least {MIN_ROWS} rows with a known {target}.", target)
    times = groups = None
    if time_column is not None:
        times = pd.to_datetime(data[time_column], errors="coerce")
        data, times = data.loc[times.notna()], times.loc[times.notna()]
        order = np.argsort(times.to_numpy(), kind="stable")
        data, times = data.iloc[order], times.iloc[order]  # time order: baselines and shifts rely on it
    if group_column is not None:
        groups = data[group_column].astype(str)
    chosen_scheme, scheme_reason = choose_scheme(data, time_column=time_column, group_column=group_column)
    if scheme is not None:
        if scheme not in SCHEMES or (scheme == "time" and times is None) or (scheme == "group" and groups is None):
            return _error(f"The '{scheme}' validation needs its column.", target)
        chosen_scheme, scheme_reason = scheme, "chosen by the user"
    y = data[target]
    task_type = _infer_task_type(y)
    if task_type == "regression":
        y = pd.to_numeric(y, errors="coerce")
    classes = sorted(y.dropna().unique().tolist()) if task_type == "classification" else None
    if task_type == "classification" and (len(classes) < 2 or int(y.value_counts().min()) < 10):
        return _error("Every class needs at least 10 rows.", target)
    binary = task_type == "classification" and len(classes) == 2
    if binary:
        positive = classes[1]
        y = (y == positive).astype(int)
        classes = [0, 1]
    elif task_type == "classification":
        y = y.astype(str)
        classes = sorted(y.unique().tolist())
    if costs is not None and not binary:
        notes.append("Costs apply to yes/no targets only; they were ignored.")
        costs = None

    drop = [column for column in (time_column, group_column) if column is not None]
    X, dropped = _prepare_features(data.drop(columns=[target] + drop), y)
    dropped = drop + dropped
    if X.empty or not len(X.columns):
        return _error("No usable feature columns remain after removing identifiers and copies of the target.", target)
    numeric = list(X.select_dtypes(include=[np.number]).columns)
    categorical = [column for column in X.columns if column not in numeric]

    def pipeline(model) -> Pipeline:
        return Pipeline([("prepare", _preprocessor(numeric, categorical)), ("model", clone(model))])

    rungs = ladder(task_type, seed, recent=chosen_scheme == "time")

    def run_split(split_seed: int) -> Tuple[Optional[str], Dict[str, Any]]:
        """One holdout split: the ladder climbed by cross-validation on its training rows, scored on its holdout."""
        is_holdout = _holdout(y, chosen_scheme, times, groups, task_type == "classification", split_seed)
        train, test = ~is_holdout, is_holdout
        X_train, y_train, X_test, y_test = X.loc[train], y.loc[train], X.loc[test], y.loc[test]
        if task_type == "classification" and (y_train.nunique() < len(classes) or y_test.nunique() < 2):
            return "The split left a class missing from training or the holdout; more rows are needed.", {}
        folds = _folds(y_train, chosen_scheme, None if times is None else times.loc[train],
                       None if groups is None else groups.loc[train], task_type == "classification", split_seed)
        if len(folds) < 2:
            return "Too few rows or periods for cross-validation.", {}
        fold_scores: Dict[str, List[float]] = {rung.name: [] for rung in rungs}
        out_of_fold: Dict[str, np.ndarray] = {}
        covered = np.zeros(len(y_train), dtype=bool)
        for rung in rungs:
            oof = np.full(len(y_train), np.nan) if (binary or task_type == "regression") else np.full((len(y_train), len(classes)), np.nan)
            for fit_rows, score_rows in folds:
                fitted = pipeline(rung.model).fit(X_train.iloc[fit_rows], y_train.iloc[fit_rows])
                prediction = _predict(fitted, X_train.iloc[score_rows], task_type, binary)
                if task_type == "classification" and not binary:
                    full = np.zeros((len(score_rows), len(classes)))
                    for column, label in enumerate(fitted.classes_):
                        full[:, classes.index(label)] = prediction[:, column]
                    prediction = full
                fold_scores[rung.name].append(_score(task_type, y_train.iloc[score_rows], prediction, classes))
                oof[score_rows] = prediction
                covered[score_rows] = True
            out_of_fold[rung.name] = oof
        scores = {name: np.asarray(values) for name, values in fold_scores.items()}
        winner, steps = _climb(scores, [rung.name for rung in rungs])
        final = pipeline(next(rung.model for rung in rungs if rung.name == winner)).fit(X_train, y_train)
        baseline = pipeline(rungs[0].model).fit(X_train, y_train)
        prediction = _predict(final, X_test, task_type, binary)
        reference = _predict(baseline, X_test, task_type, binary)
        if task_type == "classification" and not binary:
            prediction = final.predict_proba(X_test)
            reference = baseline.predict_proba(X_test)
        return None, {"train": train, "test": test, "y_train": y_train, "y_test": y_test, "folds": folds,
                      "scores": scores, "out_of_fold": out_of_fold, "covered": covered, "winner": winner,
                      "steps": steps, "prediction": prediction, "reference": reference}

    failure, primary = run_split(seed)
    if failure:
        return _error(failure, target)
    train, test, y_train, y_test = primary["train"], primary["test"], primary["y_train"], primary["y_test"]
    folds, scores, out_of_fold, covered = primary["folds"], primary["scores"], primary["out_of_fold"], primary["covered"]
    winner, steps, prediction, reference = primary["winner"], primary["steps"], primary["prediction"], primary["reference"]
    titles = {rung.name: rung.title for rung in rungs}

    metric = {"regression": "mean absolute error", "classification": "log loss"}[task_type]
    holdout = {
        "rows": int(test.sum()), "train_rows": int(train.sum()), "metric": metric,
        "model": -_score(task_type, y_test, prediction, classes),
        "baseline": -_score(task_type, y_test, reference, classes),
    }
    holdout["p_value"] = (_permutation_p(task_type, y_test, prediction, classes, -holdout["model"], seed,
                                         ordered=chosen_scheme == "time")
                          if winner != "baseline" else None)
    supported = winner != "baseline" and holdout["model"] < holdout["baseline"] and holdout["p_value"] <= ALPHA
    if binary:
        holdout["auc"] = float(roc_auc_score(y_test, prediction))
    holdout["reduction"] = error_reduction_interval(
        _row_losses(task_type, y_test, prediction, classes), _row_losses(task_type, y_test, reference, classes),
        scheme=chosen_scheme, groups=None if groups is None else groups.loc[test].to_numpy(), seed=seed)
    count = repeat_count(len(y), chosen_scheme)
    if count > 1:
        estimates = [holdout["reduction"]["estimate"]]
        for extra in range(1, count):
            failure, other = run_split(seed + extra)
            if failure:
                continue
            model_losses = _row_losses(task_type, other["y_test"], other["prediction"], classes)
            baseline_losses = _row_losses(task_type, other["y_test"], other["reference"], classes)
            if baseline_losses.sum() > 0:
                estimates.append(1 - float(model_losses.sum()) / float(baseline_losses.sum()))
        holdout["repeats"] = repeated_holdout_interval(estimates, int(test.sum()), int(train.sum()))
        if holdout["repeats"]["low"] is not None and holdout["repeats"]["low"] <= 0:
            # Better on this holdout, but not on holdouts of other rows: not reliable.
            supported = False

    report: Dict[str, Any] = {
        "contract": REPORT_CONTRACT, "status": "ok", "target": str(target), "task_type": task_type,
        "positive_class": str(positive) if binary else None, "rows": int(len(y)),
        "scheme": chosen_scheme, "scheme_reason": scheme_reason, "folds": len(folds),
        "ladder": [{"name": rung.name, "title": rung.title,
                    "cv_score": float(-scores[rung.name].mean()), "cv_spread": float(scores[rung.name].std()),
                    "chosen": rung.name == winner} for rung in rungs],
        "climb": steps, "model": winner, "model_title": titles[winner],
        "selection_metric": metric, "holdout": holdout,
        "supported": bool(supported),
        "features": [str(column) for column in X.columns], "dropped_features": [str(column) for column in dropped],
        "notes": notes,
    }

    if binary:
        oof = out_of_fold[winner][covered]
        outcome = y_train.to_numpy()[covered]
        calibration = _decide_calibration(oof, outcome, seed) if winner != "baseline" else {
            "used": False, "reason": "the baseline predicts the class share; there is nothing to calibrate"}
        apply = calibration.pop("apply", None)
        calibrated_oof = apply(oof) if apply else oof
        calibrated_test = apply(prediction) if apply else prediction
        report["calibration"] = {
            **calibration,
            "holdout_ece_before": expected_calibration_error(prediction, y_test.to_numpy()),
            "holdout_ece_after": expected_calibration_error(calibrated_test, y_test.to_numpy()),
            "holdout_brier_before": float(brier_score_loss(y_test, prediction)),
            "holdout_brier_after": float(brier_score_loss(y_test, calibrated_test)),
        }
        outcome_test = y_test.to_numpy()
        if costs is None:
            report["threshold"] = {"value": 0.5, "source": "default",
                                   "reason": "no costs were given; 0.5 treats a miss and a false alarm as equally bad"}
        else:
            value = choose_threshold(calibrated_oof, outcome, costs)
            theory = costs["false_positive"] / (costs["false_positive"] + costs["false_negative"])
            per_row = {
                "chosen": _cost(outcome_test, calibrated_test >= value, costs),
                "at_0.5": _cost(outcome_test, calibrated_test >= 0.5, costs),
                "act_on_none": _cost(outcome_test, np.zeros(outcome_test.size, dtype=bool), costs),
                "act_on_all": _cost(outcome_test, np.ones(outcome_test.size, dtype=bool), costs),
            }
            report["threshold"] = {"value": value, "source": "costs", "theory": theory, "costs": costs,
                                   "holdout_cost_per_row": per_row,
                                   "reason": (f"lowest average cost on out-of-fold training rows; with calibrated "
                                              f"probabilities theory gives {theory:.2f}")}
        act = calibrated_test >= report["threshold"]["value"]
        report["threshold"]["holdout"] = {
            "flagged_share": float(act.mean()),
            "precision": float(outcome_test[act].mean()) if act.any() else None,
            "recall": float(act[outcome_test == 1].mean()) if (outcome_test == 1).any() else None,
        }

    report["summary"] = _summary(report)
    return report


def _summary(report: Mapping[str, Any]) -> str:
    holdout = report["holdout"]
    validation = f"{report['scheme']} validation: {report['scheme_reason']}"
    if report["model"] == "baseline":
        text = (f"No model predicts {report['target']} better than the simple baseline ({report['model_title']}) "
                f"by more than noise ({validation}), so none is used.")
    else:
        text = f"{report['model_title'].capitalize()} chosen for {report['target']} ({validation}). "
        text += (f"On the holdout ({holdout['rows']} rows) its {holdout['metric']} is {holdout['model']:.4g} against "
                 f"{holdout['baseline']:.4g} for the baseline (permutation p = {holdout['p_value']:.3f})"
                 + (f", AUC {holdout['auc']:.2f}" if "auc" in holdout else "") + ".")
        repeats = holdout.get("repeats") or {}
        if repeats.get("low") is not None:
            text += (f" Repeated on {repeats['count']} holdouts of other rows, its errors are "
                     f"{repeats['estimate']:.0%} smaller than the baseline's on average "
                     f"(95% interval {repeats['low']:.0%} to {repeats['high']:.0%}).")
        elif (holdout.get("reduction") or {}).get("low") is not None:
            single = holdout["reduction"]
            text += (f" Its errors are {single['estimate']:.0%} smaller than the baseline's "
                     f"(95% bootstrap interval {single['low']:.0%} to {single['high']:.0%}).")
        if not report["supported"]:
            text += " That is not reliable evidence that it predicts better than the baseline."
    threshold = report.get("threshold")
    if threshold and threshold["source"] == "costs":
        cost = threshold["holdout_cost_per_row"]
        text += (f" Acting above {threshold['value']:.2f} costs {cost['chosen']:.3g} per row on the holdout, "
                 f"against {cost['at_0.5']:.3g} at 0.5 and {min(cost['act_on_none'], cost['act_on_all']):.3g} "
                 "for the better of acting on nobody or everybody.")
    return text
