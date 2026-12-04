"""Benchmark forecasts of many series against strong simple methods.

Long table (one row per series and time step)::

    python evaluate_panel_forecast.py --csv sales.csv --series store --time week \
        --target sales --horizon 13 --period 52 --origins 3

M4 competition files (wide rows, train and test separately)::

    python evaluate_panel_forecast.py --m4-train Weekly-train.csv --m4-test Weekly-test.csv \
        --horizon 13 --period 1 --model-period 52

The output is JSON: accuracy of every method (MASE, sMAPE, OWA) and whether
the global model is reliably better than the best simple method.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List

import numpy as np
import pandas as pd

from src.panel_forecast import BASELINES, backtest_panel, evaluate_panel


def _long_panel(path: str, series: str, time: str, target: str, dayfirst: bool = False) -> List[np.ndarray]:
    frame = pd.read_csv(path)
    missing = [name for name in (series, time, target) if name not in frame.columns]
    if missing:
        raise SystemExit(f"columns not found: {', '.join(missing)}")
    frame[time] = pd.to_datetime(frame[time], errors="coerce", dayfirst=dayfirst)
    frame[target] = pd.to_numeric(frame[target], errors="coerce")
    frame = frame.dropna(subset=[time, target])
    if frame.duplicated([series, time]).any():
        raise SystemExit("more than one row per series and time step; aggregate first")
    panel = []
    for _, group in frame.sort_values([series, time]).groupby(series, sort=True):
        steps = group[time].diff().dropna()
        if steps.nunique() > 1:
            raise SystemExit(f"series {group[series].iloc[0]!r} has gaps or uneven steps; fill them first")
        panel.append(group[target].to_numpy(float))
    return panel


def _m4_panel(path: str) -> List[np.ndarray]:
    frame = pd.read_csv(path, index_col=0)
    return [row.dropna().to_numpy(float) for _, row in frame.iterrows()]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv")
    parser.add_argument("--series")
    parser.add_argument("--time")
    parser.add_argument("--target")
    parser.add_argument("--dayfirst", action="store_true", help="dates are written day first (31-12-2010)")
    parser.add_argument("--m4-train")
    parser.add_argument("--m4-test")
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--period", type=int, required=True, help="season for MASE, naive2 and theta (1 = none)")
    parser.add_argument("--model-period", type=int, help="season offered to the global model (default: --period)")
    parser.add_argument("--origins", type=int, default=3, help="evaluation windows for --csv")
    parser.add_argument("--reference", default="naive2", choices=BASELINES)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.m4_train and args.m4_test:
        report = evaluate_panel(_m4_panel(args.m4_train), _m4_panel(args.m4_test), horizon=args.horizon, period=args.period,
                                model_period=args.model_period, reference=args.reference, seed=args.seed)
    elif args.csv and args.series and args.time and args.target:
        panel = _long_panel(args.csv, args.series, args.time, args.target, args.dayfirst)
        report = backtest_panel(panel, horizon=args.horizon, period=args.period, origins=args.origins,
                                model_period=args.model_period, reference=args.reference, seed=args.seed)
    else:
        parser.error("give --csv with --series, --time and --target, or --m4-train with --m4-test")
    report.pop("per_series_mase", None)
    json.dump(report, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
