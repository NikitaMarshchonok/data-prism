"""Several uploaded files -> one analysis table (see ``src.table_relations``).

The combined table is written as one CSV and read back through the normal
reader, so the preflight, the queued job and the worker see exactly the same
table, and every later step (readiness, column review, engines, report) works
unchanged.  Each file is read, and its personal data replaced, before joining:
the keyed codes are the same in every file, so masked e-mails still join.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from src.table_relations import MAX_TABLES, TableRelationError, assemble, table_names

from .i18n import gettext as _
from .i18n import plural

MAX_FILES = MAX_TABLES


def snapshot_review(data: bytes, report: Mapping[str, Any]) -> str:
    """Bind the date, chosen base, history coverage and the exact combined CSV to one review."""
    context = json.dumps([report["base"], report["snapshot"]], sort_keys=True).encode()
    digest = hashlib.sha256(context)
    digest.update(data)
    return digest.hexdigest()


def combine_uploads(
    uploads: Sequence[Tuple[str, Any]],
    *,
    read: Callable[[Any], Any],
    question: str = "",
    grain: Optional[str] = None,
    cutoff: Optional[str] = None,
) -> Tuple[bytes, Dict[str, Any]]:
    """``uploads`` = (file name, readable stream); returns the combined CSV and the assembly report."""
    if len(uploads) > MAX_FILES:
        raise TableRelationError("too_many", f"Upload at most {MAX_FILES} related files at once.", limit=MAX_FILES)
    names = table_names(name for name, _stream in uploads)
    tables, reads = {}, []
    for name, (filename, stream) in zip(names, uploads):
        result = read(stream)
        if cutoff:
            # The reader represents a period by its start for charts. That date
            # cannot tell us when the full period's figures became available.
            derived = result.report.get("derived_date") or {}
            periods = result.report.get("quarter_dates") or result.report.get("decimal_dates")
            if periods or len(derived.get("from", [])) == 2:
                raise TableRelationError("invalid_history_date", "A period needs an availability date.",
                                         table=name, column=periods[0] if periods else derived["column"])
        tables[name] = result.frame
        reads.append({"table": name, "file": filename, "summary": result.report.get("summary")})
    assembly = assemble(tables, grain=grain or None, question=question, cutoff=cutoff)
    report = dict(assembly.report, files=reads)
    report["summary"] = describe_assembly(report)
    data = assembly.frame.to_csv(index=False).encode("utf-8")
    if cutoff:
        report["review"] = snapshot_review(data, report)
    return data, report


def relation_error_message(error: TableRelationError) -> str:
    if error.code == "cutoff_required":
        return _("For a prediction from several files, choose a decision date and confirm what was known then.")
    if error.code == "invalid_cutoff":
        return _("Enter a valid decision date in YYYY-MM-DD format.")
    if error.code == "cutoff_base":
        return _("Choose the table that contains the outcome before setting a decision date.")
    if error.code == "invalid_history_date":
        return _("“{table}” has missing or invalid dates in “{column}”. Use complete ISO dates or timestamps.",
                 **error.values)
    if error.code == "late_base":
        return _("“{table}” has dates on or after the decision date. Supply one earlier snapshot with the outcome column.",
                 **error.values)
    if error.code == "stale_review":
        return _("The date, table or data changed. Review the filtered rows and confirm again.")
    if error.code == "no_history":
        return _("No linked history could be established before that date. Check the date and the linking columns.")
    if error.code == "too_many":
        return _("Upload at most {limit} related files at once.", limit=error.values.get("limit", MAX_FILES))
    if error.code == "unknown_table":
        return _("There is no file named “{table}” among the uploaded files.", table=error.values.get("table", ""))
    if error.code == "no_key":
        return _("The files share no key column. Give the linking column the same name in both files "
                 "(for example “customer_id”), or upload one file.")
    return _("Upload two or more related files, or one file.")


def _warning_text(warning: Mapping[str, Any]) -> str:
    code = warning.get("code")
    if code == "low_match":
        return _("Only {share} of the rows found a match in “{table}”; the rest have empty values for its columns.",
                 share=f"{warning['share']:.0%}", table=warning["table"])
    if code == "leak":
        return _("The summaries of “{table}” use all its rows up to {date}. If the outcome you predict happened "
                 "earlier, rows after it leak the answer: keep only rows before the decision date.",
                 table=warning["table"], date=warning["date"])
    if code == "orphans":
        return plural(warning["count"], "{count} row of “{table}” points to no row of “{base}” and is not counted.",
                      "{count} rows of “{table}” point to no row of “{base}” and are not counted.",
                      table=warning["table"], base=warning["base"])
    if code == "unconnected":
        return _("Not linked to the analysis rows and left out: {tables}.",
                 tables=", ".join(f"“{name}”" for name in warning["tables"]))
    return str(warning.get("text", ""))


def describe_assembly(report: Mapping[str, Any]) -> str:
    """Plain words: what one row is, what was added from where, and what to check."""
    parts: List[str] = [
        _("Joined {count} files into one table: one row is one row of “{base}” ({rows} rows).",
          count=len(report["tables"]), base=report["base"], rows=f"{report['rows']:,}"),
        _("Chosen from your question.") if report["base_reason"] == "question" else (
            _("Chosen by you.") if report["base_reason"] == "requested" else
            _("This is the largest file that points to the others; if your question is about another file "
              "(for example one row per customer), choose it as the row.")),
    ]
    if report.get("snapshot"):
        snapshot = report["snapshot"]
        parts.append(_("Only data before {date} at 00:00 UTC was used for dated joins.", date=snapshot["before"]))
        for table in snapshot["tables"]:
            if table["columns"]:
                parts.append(_("“{table}” used {used} rows and excluded {excluded} by “{columns}”.",
                               table=table["table"], used=table["used"], excluded=table["excluded"],
                               columns="”, “".join(table["columns"])))
            else:
                parts.append(_("“{table}” has no detected dates. Verify that its predictors were available then.",
                               table=table["table"]))
    for lookup in report["lookups"]:
        parts.append(_("Columns of “{table}” were added by {link}; {share} of rows matched.",
                       table=lookup["table"], link=lookup["on"], share=f"{lookup['matched_share']:.0%}"))
    for summary in report["summaries"]:
        parts.append(_("Rows of “{table}” were summarized per row: {columns}.", table=summary["table"],
                       columns=", ".join(f"“{column['name']}”" for column in summary["columns"])))
    parts.extend(_warning_text(warning) for warning in report["warnings"])
    return " ".join(part for part in parts if part)
