"""Signed receipts for tables loaded from a database or a sheet (see ``source_routes.py``).

A receipt says where a table came from, when, and the SHA-256 of its exact bytes.  When an
analysis starts, only receipts whose hash matches an uploaded file are kept, so the result
never names a source for data that did not come from it (a file edited after loading has
another hash).  Receipts are signed with the app secret: the page cannot invent one.
"""

from __future__ import annotations

import datetime as dt
import hashlib
from typing import Any, Dict, List, Mapping, Sequence

from flask import current_app
from itsdangerous import BadSignature, URLSafeTimedSerializer

from src.data_sources import MAX_TABLES, SourceTable

from .i18n import gettext as _

RECEIPT_SALT = "data-prism-source-receipt"
RECEIPT_MAX_AGE = 24 * 3600


def _serializer() -> URLSafeTimedSerializer:
    return URLSafeTimedSerializer(current_app.secret_key, salt=RECEIPT_SALT)


def sign_receipt(table: SourceTable, origin: Mapping[str, Any]) -> str:
    return _serializer().dumps(dict(origin, file=table.name, sha256=table.sha256, rows=table.rows,
                                    columns=len(table.columns),
                                    fetched_at=dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()))


def verified_sources(uploads: Sequence[Any], receipts: Sequence[str]) -> List[Dict[str, Any]]:
    """The receipts whose file is among ``uploads`` byte for byte (``uploads`` = (name, FileStorage))."""
    if not receipts:
        return []
    digests = {}
    for _name, upload in uploads:
        stream = upload.stream
        position = stream.tell()
        digests[hashlib.sha256(stream.read()).hexdigest()] = True
        stream.seek(position)
    found = []
    for token in receipts[:MAX_TABLES]:
        try:
            receipt = _serializer().loads(str(token), max_age=RECEIPT_MAX_AGE)
        except BadSignature:
            continue
        if isinstance(receipt, dict) and receipt.get("sha256") in digests:
            found.append(receipt)
    return found


def describe_source(source: Mapping[str, Any]) -> str:
    """One line for the evidence page."""
    when = str(source.get("fetched_at") or "").replace("T", " ").replace("+00:00", " UTC")
    if source.get("kind") == "google_sheets":
        return _("Google Sheets tab, loaded {when}: {rows} rows.", when=when, rows=f"{int(source.get('rows') or 0):,}")
    where = f"{source.get('database')} @ {source.get('host')}"
    if source.get("table"):
        return _("PostgreSQL table “{table}” in {where}, loaded {when}: {rows} rows.", table=source["table"],
                 where=where, when=when, rows=f"{int(source.get('rows') or 0):,}")
    return _("PostgreSQL query on {where}, loaded {when}: {rows} rows.", where=where, when=when,
             rows=f"{int(source.get('rows') or 0):,}")
