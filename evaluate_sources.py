"""Same table, same question, same answer: from a file and from PostgreSQL.

    DATA_PRISM_TEST_POSTGRES_URL=postgresql://user:password@localhost:5432/db python evaluate_sources.py
    python evaluate_sources.py --database postgresql://... --only titanic

Every real-data question (``vibedash.real_data_cases`` and the blind exam's
``vibedash.holdout_cases``, plain files only: the messy exports test file reading) runs twice:
once on the downloaded file, once on the same table loaded into PostgreSQL with typed columns
(whole numbers as ``bigint``, numbers as ``double precision``, dates as ``timestamp``, the rest as
``text``) and read back through ``src.data_sources``.  A source is right when the answer does not
depend on where the table came from: the score (correct / honest miss / wrong) and the headline
are compared.  The tables are created in a fresh schema and dropped at the end.

The exit code is 1 when any score differs, so the command can gate a release.
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from evaluate_real_data import DEFAULT_CACHE, ask, fetch
from src.data_sources import fetch_postgres, postgres_settings
from src.table_reader import read_table
from vibedash import holdout_cases
from vibedash.real_data_cases import CASES, score


def _pg_type(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_integer_dtype(series):
        return "bigint"
    if pd.api.types.is_float_dtype(series):
        non_missing = series.dropna()
        whole = len(non_missing) and (non_missing == non_missing.round()).all() and non_missing.abs().max() < 2 ** 62
        return "bigint" if whole else "double precision"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "timestamp"
    return "text"


def load_table(connection, schema: str, name: str, frame: pd.DataFrame) -> None:
    """``frame`` as a typed table, the way an analyst would load a CSV into the database."""
    from psycopg import sql

    types = {str(column): _pg_type(frame[column]) for column in frame.columns}
    columns = sql.SQL(", ").join(sql.SQL("{} {}").format(sql.Identifier(column), sql.SQL(kind))
                                 for column, kind in types.items())
    connection.execute(sql.SQL("CREATE TABLE {} ({})").format(sql.Identifier(schema, name), columns))
    copy = sql.SQL("COPY {} FROM STDIN WITH (FORMAT csv, HEADER true)").format(sql.Identifier(schema, name))
    ready = frame.copy()
    for column, kind in types.items():
        if kind == "bigint":
            ready[column] = pd.array(pd.to_numeric(ready[column]).round(), dtype="Int64")
    with connection.cursor().copy(copy) as writer:
        writer.write(ready.to_csv(index=False).encode("utf-8"))


def run(database: str, cache: Path, only: List[str]) -> Dict[str, Any]:
    import psycopg

    cases = [case for case in list(CASES) + list(holdout_cases.CASES)
             if not case.variant and (not only or case.dataset in only)]
    settings = postgres_settings({"url": database})
    schema = f"dp_sources_{uuid.uuid4().hex[:8]}"
    admin = psycopg.connect(database, autocommit=True)
    admin.execute(f"CREATE SCHEMA {schema}")
    results, loaded = [], {}
    try:
        for case in cases:
            if case.dataset not in loaded:
                raw = fetch(case.dataset, cache)["raw"]
                table = read_table(io.BytesIO(raw)).frame
                load_table(admin, schema, case.dataset, table)
                from_db = fetch_postgres(settings, tables=[{"schema": schema, "name": case.dataset}],
                                         allow_private=True)[0]
                loaded[case.dataset] = (raw, from_db.data)
            raw, db_raw = loaded[case.dataset]
            answers = {}
            for origin, data in (("file", raw), ("database", db_raw)):
                summary = ask(data, f"{case.dataset}.csv", case.question)
                answers[origin] = {"outcome": "wrong" if summary.get("error") else score(case, summary),
                                   "headline": summary.get("headline") or summary.get("error")}
            same_score = answers["file"]["outcome"] == answers["database"]["outcome"]
            same_text = answers["file"]["headline"] == answers["database"]["headline"]
            results.append({"dataset": case.dataset, "question": case.question, **{
                f"{origin}_{key}": value for origin, item in answers.items() for key, value in item.items()},
                "same_score": same_score, "same_headline": same_text})
            mark = "same" if same_text else ("same score" if same_score else "DIFFERENT")
            print(f"{mark:11s} {case.dataset:22s} {case.question[:55]:55s} file={answers['file']['outcome']:11s} "
                  f"db={answers['database']['outcome']}", flush=True)
            if not same_text:
                print(f"            file: {str(answers['file']['headline'])[:110]}\n"
                      f"            db:   {str(answers['database']['headline'])[:110]}", flush=True)
    finally:
        admin.execute(f"DROP SCHEMA {schema} CASCADE")
        admin.close()
    return {"questions": len(results), "datasets": len(loaded),
            "same_score": sum(item["same_score"] for item in results),
            "same_headline": sum(item["same_headline"] for item in results), "results": results}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database", default=os.environ.get("DATA_PRISM_TEST_POSTGRES_URL", ""),
                        help="PostgreSQL URL (default: DATA_PRISM_TEST_POSTGRES_URL)")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="folder for downloaded files")
    parser.add_argument("--only", action="append", default=[], help="dataset name; repeat for several")
    args = parser.parse_args(argv)
    if not args.database:
        parser.error("give --database or set DATA_PRISM_TEST_POSTGRES_URL")
    result = run(args.database, args.cache, args.only)
    print(f"\n{result['questions']} questions on {result['datasets']} tables: same score {result['same_score']}, "
          f"same headline {result['same_headline']}.")
    return 0 if result["same_score"] == result["questions"] else 1


if __name__ == "__main__":
    sys.exit(main())
