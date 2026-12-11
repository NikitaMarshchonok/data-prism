"""Where do people stop, and did the last product change help?  Read the product analytics.

From the server's state directory (on the server, or a copy of it):

    python product_report.py --state-dir /var/lib/data-prism

From a running server, with the monitoring key (the same one /metrics uses):

    DATA_PRISM_API_KEY=... python product_report.py --url https://data-prism.onrender.com

``--json`` prints the full report instead of the summary.  Exit code 0 always: this is a report,
not a check.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from src.product_analytics import ProductAnalytics, funnel_report
from src.product_experiments import EXPERIMENTS, analyze


def _percent(rate: Optional[Mapping[str, Any]]) -> str:
    if not rate or rate.get("rate") is None:
        return "n/a"
    low, high = rate["interval"]
    text = f"{rate['rate']:.0%} ({rate['reached']} of {rate['of']}; 95% {low:.0%}-{high:.0%})"
    return text + (" small sample" if rate.get("small") else "")


def render(report: Mapping[str, Any]) -> str:
    funnel = report["funnel"]
    window = funnel["window"]
    lines = [f"Funnel of visitors who arrived {window['from'][:10]} .. {window['to'][:10]} "
             f"({funnel['visitors']} visitors, each followed for {window['within_days']} days)", ""]
    for step in funnel["steps"]:
        previous = step["from_previous"]
        hours = step["median_hours_from_previous"]
        lines.append(f"  {step['step']:<17} {_percent(step['from_start']):<42}"
                     + (f" from previous step {_percent(previous)}" if previous else "")
                     + (f", median {hours:g} h" if hours is not None else ""))
    if funnel["biggest_drop"]:
        lines += ["", f"Biggest drop: before {funnel['biggest_drop']}."]
    if funnel["by_first_analysis_source"]:
        lines += ["", "First analysis on demo or own data:"]
        for source, item in funnel["by_first_analysis_source"].items():
            lines.append(f"  {source:<8} started {item['started']}, result {_percent(item['result_ready'])}, "
                         f"used {_percent(item['result_used'])}")
    lines += ["", "Weekly cohorts (activation = a result within 7 days; return = another analysis within 14 days):"]
    for cohort in funnel["cohorts"]:
        lines.append(f"  week of {cohort['week']}: {cohort['visitors']} visitors, activation "
                     f"{_percent(cohort['activation'])}, return {_percent(cohort['return_after_first_result'])}")
    paid = funnel["paid"]
    lines += ["", f"Paid: pricing viewed {paid['pricing_viewed']}, checkout {_percent(paid['checkout_started'])}, "
                  f"plan {_percent(paid['plan_started'])}"]
    for name, experiment in (report.get("experiments") or {}).items():
        finding = experiment["finding"]
        lines += ["", f"Experiment {name} ({'running' if experiment.get('active') else 'stopped'}): "
                      f"{finding['verdict']} - {finding['headline']}"]
        if finding.get("action"):
            lines.append(f"  Next: {finding['action']}")
    lines += [""] + [f"Note: {note}" for note in funnel["notes"]]
    return "\n".join(lines)


def from_state(state_dir: str, days: int) -> Dict[str, Any]:
    store = ProductAnalytics(Path(state_dir) / "analytics" / "product.sqlite3")
    rows = store.events()
    experiments = {}
    for name, experiment in EXPERIMENTS.items():
        exposures = store.exposures(name)
        if exposures:
            experiments[name] = analyze(experiment, exposures, rows)
    return {"funnel": funnel_report(rows, window_days=days), "experiments": experiments}


def from_url(url: str, key: str, days: int) -> Dict[str, Any]:
    import requests

    response = requests.get(url.rstrip("/") + "/vibedash/product-report", params={"days": days},
                            headers={"Authorization": f"Bearer {key}"}, timeout=30)
    response.raise_for_status()
    return response.json()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--state-dir", help="the server's DATA_PRISM_STATE_DIR (or a copy)")
    source.add_argument("--url", help="a running server; the key is read from DATA_PRISM_API_KEY")
    parser.add_argument("--days", type=int, default=28, help="arrivals in the last N days (7-90)")
    parser.add_argument("--json", action="store_true", help="print the full report as JSON")
    args = parser.parse_args(argv)
    days = min(max(args.days, 7), 90)
    if args.url:
        key = os.getenv("DATA_PRISM_API_KEY", "")
        if len(key) < 32:
            print("Set DATA_PRISM_API_KEY to the server's monitoring key.", file=sys.stderr)
            return 2
        report = from_url(args.url, key, days)
    else:
        report = from_state(args.state_dir, days)
    print(json.dumps(report, indent=2, default=str) if args.json else render(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
