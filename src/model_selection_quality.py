"""Synthetic ground truth for prediction v2 (``src.model_selection``).

Each scenario builds tables whose truth is known and scores what the
selection claims against what is true on new data:

* ``repeated_customers``: eight rows per customer, an outcome set by the
  customer, not by the features.  A random split lets a model recognise
  customers and report skill it will not have on new customers.
* ``drifting_time``: the outcome follows time, and a slowly drifting feature
  follows time too.  A random split interpolates between neighbours in time;
  the future is not predicted.
* ``linear_truth``, ``nonlinear_truth``, ``pure_noise``: which rung of the
  ladder is chosen, and how often noise is called a model.
* ``costly_misses``: a miss costs ten false alarms; the cost-based threshold
  should cost less than 0.5 on new rows.
* ``misspecified_probabilities``: the risk rises with the cube of a feature,
  so a logistic model's probabilities are off; calibration should fix them.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .model_selection import select_model


def _customers(rng: np.random.Generator, customers: int = 150, rows: int = 8, start: int = 0) -> pd.DataFrame:
    age = rng.integers(18, 80, customers)
    income = np.round(rng.lognormal(10.5, 0.5, customers), -2)
    region = rng.choice(["north", "south", "east", "west"], customers)
    effect = rng.normal(0.0, 2.0, customers)  # unrelated to age, income and region
    index = np.repeat(np.arange(customers), rows)
    outcome = (rng.random(index.size) < 1 / (1 + np.exp(-effect[index]))).astype(int)
    return pd.DataFrame({"customer": index + start, "age": age[index], "income": income[index],
                         "region": region[index], "visits": rng.poisson(3, index.size), "churned": outcome})


def _drifting(rng: np.random.Generator, days: int = 400) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=days, freq="D")
    walk = np.cumsum(rng.normal(0, 1, days))
    level = np.cumsum(rng.normal(0, 1, days))
    return pd.DataFrame({"date": dates, "index_value": walk + rng.normal(0, 0.3, days),
                         "weekday": dates.day_of_week, "sales": 100 + 5 * level + rng.normal(0, 2, days)})


def _rows(rng: np.random.Generator, kind: str, rows: int = 600) -> pd.DataFrame:
    x = rng.normal(0, 1, (rows, 4))
    if kind == "linear":
        y = 2 * x[:, 0] - x[:, 1] + rng.normal(0, 1, rows)
    elif kind == "nonlinear":
        y = 3 * np.sign(x[:, 0]) * (x[:, 1] > 0) + np.abs(x[:, 2]) * 2 + rng.normal(0, 0.7, rows)
    else:
        y = rng.normal(0, 1, rows)
    return pd.DataFrame({"a": x[:, 0], "b": x[:, 1], "c": x[:, 2], "d": x[:, 3], "y": y})


def _risky(rng: np.random.Generator, rows: int = 2000) -> pd.DataFrame:
    x = rng.normal(0, 1, (rows, 3))
    logit = -2.5 + 1.2 * x[:, 0] - 0.8 * x[:, 1]
    return pd.DataFrame({"a": x[:, 0], "b": x[:, 1], "c": x[:, 2],
                         "bad": (rng.random(rows) < 1 / (1 + np.exp(-logit))).astype(int)})


def _cubic(rng: np.random.Generator, rows: int = 3000) -> pd.DataFrame:
    x = rng.normal(0, 1, (rows, 4))
    risk = 1 / (1 + np.exp(-3 * x[:, 0] ** 3))
    return pd.DataFrame({"a": x[:, 0], "b": x[:, 1], "c": x[:, 2], "d": x[:, 3],
                         "event": (rng.random(rows) < risk).astype(int)})


def evaluate_model_selection(seeds: int = 20, *, base_seed: int = 20261206) -> Dict[str, object]:
    report: Dict[str, object] = {"seeds": seeds}
    rng = np.random.default_rng(base_seed)

    # Repeated customers: claimed skill (holdout AUC, support) under each split.  The features carry no
    # information about the outcome, so the true AUC on new customers is 0.5 by construction.
    leak: Dict[str, List[Tuple[float, bool]]] = {"random": [], "group": []}
    for seed in range(seeds):
        frame = _customers(rng)
        for scheme in leak:
            result = select_model(frame, "churned", group_column="customer", scheme=scheme, seed=seed)
            leak[scheme].append((result["holdout"].get("auc", 0.5), result["supported"]))
    report["repeated_customers"] = {
        scheme: {"claimed_auc": float(np.mean([item[0] for item in values])),
                 "called_predictive": float(np.mean([item[1] for item in values]))}
        for scheme, values in leak.items()}
    report["repeated_customers"]["true_auc_on_new_customers"] = 0.5

    # Drifting time: claimed MAE improvement vs improvement on the following 100 days.
    drift: Dict[str, List[Tuple[float, bool]]] = {"random": [], "time": []}
    for seed in range(seeds):
        frame = _drifting(rng)
        for scheme in drift:
            result = select_model(frame, "sales", time_column="date", scheme=scheme, seed=seed)
            holdout = result["holdout"]
            drift[scheme].append((1 - holdout["model"] / holdout["baseline"], result["supported"]))
    report["drifting_time"] = {
        scheme: {"claimed_error_reduction": float(np.mean([item[0] for item in values])),
                 "called_predictive": float(np.mean([item[1] for item in values]))}
        for scheme, values in drift.items()}

    # The ladder.
    for kind in ("linear", "nonlinear", "noise"):
        chosen = []
        supported = []
        for seed in range(seeds):
            result = select_model(_rows(rng, kind), "y", seed=seed)
            chosen.append(result["model"])
            supported.append(result["supported"])
        report[f"{kind}_truth"] = {"chosen": {name: chosen.count(name) / seeds for name in ("baseline", "linear", "boosting")},
                                   "called_predictive": float(np.mean(supported))}

    # Costs and calibration on new rows.
    costs = {"false_positive": 1.0, "false_negative": 10.0}
    saved, ece = [], []
    for seed in range(seeds):
        result = select_model(_risky(rng), "bad", costs=costs, seed=seed)
        cost = result["threshold"]["holdout_cost_per_row"]
        saved.append(1 - cost["chosen"] / cost["at_0.5"])
        calibration = result["calibration"]
        ece.append((calibration["holdout_ece_before"], calibration["holdout_ece_after"], calibration["used"]))
    report["costly_misses"] = {"cost_saved_vs_0_5": float(np.mean(saved)),
                               "holdout_ece_before": float(np.mean([item[0] for item in ece])),
                               "holdout_ece_after": float(np.mean([item[1] for item in ece])),
                               "calibration_used": float(np.mean([item[2] for item in ece]))}

    ece = []
    for seed in range(seeds):
        calibration = select_model(_cubic(rng), "event", seed=seed)["calibration"]
        ece.append((calibration["holdout_ece_before"], calibration["holdout_ece_after"], calibration["used"],
                    calibration["holdout_brier_before"], calibration["holdout_brier_after"]))
    report["misspecified_probabilities"] = {
        "holdout_ece_before": float(np.mean([item[0] for item in ece])),
        "holdout_ece_after": float(np.mean([item[1] for item in ece])),
        "calibration_used": float(np.mean([item[2] for item in ece])),
        "holdout_brier_before": float(np.mean([item[3] for item in ece])),
        "holdout_brier_after": float(np.mean([item[4] for item in ece]))}
    return report


if __name__ == "__main__":  # pragma: no cover - manual reporting helper
    import json

    print(json.dumps(evaluate_model_selection(), indent=2))
