"""Load a table from PostgreSQL or Google Sheets (see ``src/data_sources.py``).

The server fetches the table and sends it back as CSV; the page puts it into the file field,
so everything after (readiness, question check, joins, the analysis) is the upload path.

Each table comes with a signed receipt: where it came from, when, and the SHA-256 of the
exact bytes.  When the analysis is started, a receipt whose hash matches an uploaded file is
kept with the result, and the evidence page says where the data came from.  A receipt for a
file that was changed afterwards does not match and is dropped, so the page never claims a
source for data that did not come from it.
"""

from __future__ import annotations

import base64
import threading
import time
from collections import defaultdict, deque
from typing import Any, Deque, Dict, Mapping, Sequence

from flask import current_app, jsonify, request

from src.data_sources import (
    DEFAULT_MAX_BYTES,
    DEFAULT_MAX_ROWS,
    MAX_TABLES,
    SourceError,
    SourceTable,
    fetch_postgres,
    fetch_sheet,
    list_tables,
    postgres_settings,
)

from . import vibedash_bp
from .i18n import N_
from .i18n import gettext as _
from .routes import _analysis_scope_id
from .source_receipts import describe_source, sign_receipt

QUERY_SHOWN_CHARS = 2000
RATE_WINDOW_SECONDS = 600
RATE_MAX_CALLS = 30

_calls: Dict[str, Deque[float]] = defaultdict(deque)
_calls_lock = threading.Lock()


def _enabled() -> bool:
    return str(current_app.config.get("DATA_PRISM_DATA_SOURCES", "on")).lower() not in {"off", "false", "0", "no"}


def _allow_private() -> bool:
    return str(current_app.config.get("DATA_PRISM_SOURCE_PRIVATE_HOSTS", "deny")).lower() in {"allow", "true", "1", "yes"}


def _limits() -> Dict[str, int]:
    upload_cap = int(current_app.config.get("MAX_CONTENT_LENGTH") or DEFAULT_MAX_BYTES)
    return {"max_rows": int(current_app.config.get("DATA_PRISM_SOURCE_MAX_ROWS") or DEFAULT_MAX_ROWS),
            # The table is sent back as an upload: leave room under the upload limit for the form.
            "max_bytes": min(DEFAULT_MAX_BYTES, int(upload_cap * 0.9))}


def _rate_limited(scope: str) -> bool:
    """At most RATE_MAX_CALLS connections per person in ten minutes (per server process)."""
    now = time.monotonic()
    with _calls_lock:
        calls = _calls[scope]
        while calls and now - calls[0] > RATE_WINDOW_SECONDS:
            calls.popleft()
        if len(calls) >= RATE_MAX_CALLS:
            return True
        calls.append(now)
        if len(_calls) > 10_000:  # forget idle people so the map stays small
            for key in [key for key, value in _calls.items() if not value]:
                _calls.pop(key, None)
        return False


MESSAGES = {
    "bad_host": N_("The host name is not valid."),
    "bad_port": N_("The port must be between 1 and 65535."),
    "unknown_host": N_("The host name could not be found."),
    "private_host": N_("This server connects only to databases on public addresses."),
    "bad_url": N_("A connection URL starts with postgresql://"),
    "missing_fields": N_("Fill in the host, the database and the user."),
    "bad_sslmode": N_("Unknown SSL mode."),
    "empty_query": N_("Write a query, or pick tables."),
    "long_query": N_("The query is too long."),
    "several_statements": N_("Send one query at a time."),
    "not_a_read": N_("Only a query that reads (SELECT or WITH) can be run."),
    "no_driver": N_("PostgreSQL support is not installed on this server."),
    "auth_failed": N_("The user name or password was not accepted."),
    "no_database": N_("There is no database with this name on the server."),
    "ssl_failed": N_("The secure connection (SSL) failed; check the SSL mode."),
    "unreachable": N_("The database server could not be reached. Is it open to connections from this service?"),
    "query_timeout": N_("The query ran longer than {seconds} seconds."),
    "no_permission": N_("This user may not read that table."),
    "no_table": N_("There is no such table."),
    "query_error": N_("The database did not accept the query: {detail}"),
    "query_failed": N_("The query failed in the database."),
    "tables_or_query": N_("Pick tables or write a query (not both)."),
    "too_many": N_("Pick at most {limit} tables."),
    "too_many_rows": N_("“{table}” has more than {limit} rows. Filter or group it in a query (for example one "
                     "period, or one row per customer)."),
    "too_large": N_("The result is larger than {megabytes} MB."),
    "bad_sheet_link": N_("Paste a link that starts with https://docs.google.com/spreadsheets/"),
    "sheet_private": N_("This sheet is not shared. Set its access to “Anyone with the link”, or download it as CSV "
                     "and upload the file."),
    "sheet_missing": N_("No sheet at this link (deleted, or a wrong tab)."),
    "sheet_unreachable": N_("Google Sheets could not be reached."),
    "sheet_empty": N_("The sheet is empty."),
}


def _error(error: SourceError, status: int = 422):
    values = {key: (f"{value:,}" if isinstance(value, int) and key == "limit" and value >= 1000 else value)
              for key, value in error.values.items() if not isinstance(value, (list, dict))}
    text = MESSAGES.get(error.code, "The data could not be loaded.")
    return jsonify({"error": _(text, **values), "code": error.code}), status


def _refuse():
    if not _enabled():
        return jsonify({"error": _("Loading from databases and Google Sheets is turned off on this server."),
                        "code": "off"}), 404
    if _rate_limited(_analysis_scope_id()):
        return jsonify({"error": _("Too many connections in a short time. Wait a few minutes."),
                        "code": "rate_limited"}), 429
    return None


def _form() -> Mapping[str, Any]:
    # JSON only: a page on another site cannot send JSON without the browser asking this server first.
    body = request.get_json(silent=True) if request.is_json else None
    return body if isinstance(body, Mapping) else {}


def _notes(table: SourceTable) -> list:
    notes = []
    if table.dropped:
        notes.append(_("Binary columns left out: {columns}.", columns=", ".join(table.dropped)))
    if table.renamed:
        notes.append(_("Repeated column names renamed: {columns}.", columns=", ".join(table.renamed)))
    return notes


def _answer(tables: Sequence[SourceTable], origins: Sequence[Mapping[str, Any]]):
    current_app.logger.info("VibeDash source table loaded", extra={
        "event": "vibedash_source_loaded", "source": origins[0].get("kind") if origins else None,
        "tables": len(tables), "rows": sum(table.rows for table in tables)})
    return jsonify({"files": [{
        "name": table.name, "rows": table.rows, "columns": table.columns, "notes": _notes(table),
        # Base64 keeps the exact bytes: the receipt's hash is checked against them later.
        "content": base64.b64encode(table.data).decode("ascii"),
        "receipt": sign_receipt(table, origin),
    } for table, origin in zip(tables, origins)]})


@vibedash_bp.post("/sources/postgres/tables")
def postgres_tables():
    """The tables a connection can read, to pick from."""
    refused = _refuse()
    if refused is not None:
        return refused
    try:
        settings = postgres_settings(_form())
        tables = list_tables(settings, allow_private=_allow_private())
    except SourceError as error:
        return _error(error)
    return jsonify({"tables": tables, "max_tables": MAX_TABLES, "max_rows": _limits()["max_rows"]})


@vibedash_bp.post("/sources/postgres/fetch")
def postgres_fetch():
    """Whole tables (up to five, joined later by their keys) or the result of one query."""
    refused = _refuse()
    if refused is not None:
        return refused
    form = _form()
    raw_tables = form.get("tables")
    tables = [table for table in raw_tables or [] if isinstance(table, Mapping)] if isinstance(raw_tables, list) else []
    query = str(form.get("query") or "")
    try:
        settings = postgres_settings(form)
        fetched = fetch_postgres(settings, tables=tables, query=query, allow_private=_allow_private(), **_limits())
    except SourceError as error:
        return _error(error)
    base = dict(kind="postgresql", **settings.describe())
    if tables:
        origins = [dict(base, table=f"{table.get('schema') or 'public'}.{table.get('name')}") for table in tables]
    else:
        origins = [dict(base, query=query.strip()[:QUERY_SHOWN_CHARS])]
    return _answer(fetched, origins)


@vibedash_bp.post("/sources/sheets/fetch")
def sheets_fetch():
    """One tab of a Google Sheet shared with anyone who has the link."""
    refused = _refuse()
    if refused is not None:
        return refused
    link = str(_form().get("link") or "").strip()
    try:
        table = fetch_sheet(link, max_bytes=_limits()["max_bytes"])
    except SourceError as error:
        return _error(error)
    return _answer([table], [{"kind": "google_sheets", "link": link[:500]}])


@vibedash_bp.app_context_processor
def _source_helpers():
    return {"describe_source": describe_source}
