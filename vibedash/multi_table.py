"""Several uploaded files -> one analysis table (see ``src.table_relations``).

The combined table is written as one CSV and read back through the normal
reader, so the preflight, the queued job and the worker see exactly the same
table, and every later step (readiness, column review, engines, report) works
unchanged.  Each file is read, and its personal data replaced, before joining:
the keyed codes are the same in every file, so masked e-mails still join.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from src.table_relations import MAX_TABLES, TableRelationError, assemble, table_names

from .i18n import gettext as _
from .i18n import plural

MAX_FILES = MAX_TABLES


def combine_uploads(
    uploads: Sequence[Tuple[str, Any]],
    *,
    read: Callable[[Any], Any],
    question: str = "",
    grain: Optional[str] = None,
) -> Tuple[bytes, Dict[str, Any]]:
    """``uploads`` = (file name, readable stream); returns the combined CSV and the assembly report."""
    if len(uploads) > MAX_FILES:
        raise TableRelationError("too_many", f"Upload at most {MAX_FILES} related files at once.", limit=MAX_FILES)
    names = table_names(name for name, _stream in uploads)
    tables, reads = {}, []
    for name, (filename, stream) in zip(names, uploads):
        result = read(stream)
        tables[name] = result.frame
        reads.append({"table": name, "file": filename, "summary": result.report.get("summary")})
    assembly = assemble(tables, grain=grain or None, question=question)
    report = dict(assembly.report, files=reads)
    report["summary"] = describe_assembly(report)
    return assembly.frame.to_csv(index=False).encode("utf-8"), report


def relation_error_message(error: TableRelationError) -> str:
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
    for lookup in report["lookups"]:
        parts.append(_("Columns of “{table}” were added by {link}; {share} of rows matched.",
                       table=lookup["table"], link=lookup["on"], share=f"{lookup['matched_share']:.0%}"))
    for summary in report["summaries"]:
        parts.append(_("Rows of “{table}” were summarized per row: {columns}.", table=summary["table"],
                       columns=", ".join(f"“{column['name']}”" for column in summary["columns"])))
    parts.extend(_warning_text(warning) for warning in report["warnings"])
    return " ".join(part for part in parts if part)
