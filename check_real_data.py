"""Run real tables through the same path as an upload and print what the engine understood.

Simulations only contain the problems their author imagined. Running real
files (public samples or a customer's export) shows how columns were read,
which time axis and entity were chosen, which tests ran, and anything that
crashed. Nothing is stored; the summary goes to standard output as JSON.

    python check_real_data.py data/*.csv --output reports/real_data_check.json
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
import warnings
from pathlib import Path
from typing import Any, Dict, Sequence

from src.row_selection import select_rows
from src.semantic_contract import (
    infer_semantic_contract,
    profiles_from_semantic_contract,
    validate_semantic_contract,
)
from src.table_reader import describe_read, read_table
from vibedash.generator_bridge import generate_dashboard_data
from vibedash.plain_language import explain_statistics
from vibedash.readiness_engine import DatasetReadinessEngine
from vibedash.spec import parse_prompt_to_viz_spec


MAX_ROWS = 100_000


def check_file(path: Path, prompt: str = "Analyze the data") -> Dict[str, Any]:
    """Summarise one table; an exception is reported, not raised."""
    summary: Dict[str, Any] = {"file": path.name}
    started = time.perf_counter()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            table = read_table(path.read_bytes())
            summary["read"] = describe_read(table.report)
            frame, _ = select_rows(table.frame, MAX_ROWS)
            readiness = DatasetReadinessEngine(frame).assess()
            summary["readiness"] = readiness.get("status")
            if not readiness["analysis_allowed"]:
                return summary
            contract = validate_semantic_contract(table.frame, infer_semantic_contract(table.frame, confirmed=True))
            profiles = profiles_from_semantic_contract(frame, contract, prevalidated=True)
            summary["roles"] = {
                str(column): profile.get("role") + (" (time axis)" if profile.get("is_time") else "")
                for column, profile in profiles.items()
            }
            spec = parse_prompt_to_viz_spec(prompt, list(frame.columns), dataframe=frame, column_profiles=profiles)
            dashboard = generate_dashboard_data(
                frame, spec, prompt=prompt, semantic_contract=contract, semantic_contract_prevalidated=True
            )
        statistics = dashboard.get("statistical_validation") or {}
        design = statistics.get("design") or {}
        plain = explain_statistics(statistics)
        summary["statistics"] = {
            "status": statistics.get("status"),
            "unit": design.get("unit"),
            "entity": design.get("entity_column"),
            "window": design.get("window_grain"),
            "tests": statistics.get("candidate_test_count"),
            "significant": statistics.get("significant_test_count"),
            "headline": plain["headline"] if plain else None,
            "top": [
                {
                    "columns": test["columns"],
                    "method": test["method"],
                    "adjusted_p": test["adjusted_p_value"],
                    "effect": f"{test['effect_size']['name']}={test['effect_size']['value']:.3f}",
                    "structural": bool(test.get("structural_dependency")),
                }
                for test in (statistics.get("tests") or [])[:5]
            ],
        }
        temporal = dashboard.get("temporal_analysis") or {}
        summary["trends"] = {"status": temporal.get("status"), "time_column": temporal.get("time_column")}
        experiment = dashboard.get("ab_test") or {}
        if experiment.get("status") != "not_requested":
            summary["ab_test"] = {
                "status": experiment.get("status"),
                "design": experiment.get("design"),
                "decision": (experiment.get("recommendation") or {}).get("decision"),
                "summary": experiment.get("summary"),
                "monitoring": (experiment.get("monitoring") or {}).get("mode"),
                "segments": [
                    {"column": item.get("column"), "differs": item.get("differs"), "adjusted_p_value": item.get("adjusted_p_value")}
                    for item in (experiment.get("segments") or {}).get("tested") or []
                ],
            }
        change = dashboard.get("change_effect") or {}
        if change.get("status") != "not_requested":
            summary["change_effect"] = {
                "status": change.get("status"),
                "design": change.get("design"),
                "summary": change.get("summary"),
                "verdicts": [item.get("verdict") for item in change.get("results") or []],
            }
        summary["priorities"] = [item["title"] for item in (dashboard.get("decision_brief") or {}).get("priorities", [])]
    except Exception as error:  # the point of the check is to surface every failure
        summary["error"] = f"{type(error).__name__}: {error}"
        summary["trace"] = traceback.format_exc(limit=8)
    summary["seconds"] = round(time.perf_counter() - started, 2)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check how the engine reads and analyses real tables.")
    parser.add_argument("files", nargs="+", type=Path, help="CSV, TSV, Excel or Parquet files.")
    parser.add_argument("--prompt", default="Analyze the data", help="Question asked of every file.")
    parser.add_argument("--output", type=Path, help="Optional path for the JSON report.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results = [check_file(path.expanduser(), args.prompt) for path in args.files]
    rendered = json.dumps(results, indent=2, ensure_ascii=False, default=str) + "\n"
    print(rendered, end="")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    return 1 if any("error" in item for item in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
