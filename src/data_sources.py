"""Tables from outside a file: a PostgreSQL table or query, a Google Sheets tab shared by link.

Every source ends as the same thing an upload is: CSV bytes with a file name.  The page puts
them into the file field, so the readiness check, the question check, the join of several
tables and the analysis run exactly as for a file, and an answer from a database can be
compared with the answer from the same table exported by hand.

Safety, in the order a request meets it:

* **Where the server connects.**  The host is resolved once and every address is checked: a
  hosted server refuses private, loopback, link-local and other non-public addresses (a
  database form must not become a way into the hosting network).  The connection then goes to
  the checked address (``hostaddr``), so a second DNS answer cannot point elsewhere.  A server
  inside a company network (on-prem) allows private addresses with
  ``DATA_PRISM_SOURCE_PRIVATE_HOSTS=allow``.
* **What the query can do.**  One statement that reads (``SELECT``, ``WITH``, ``TABLE``,
  ``VALUES``); the transaction is opened ``READ ONLY`` with a statement timeout, so the
  database itself refuses a write even when the text check is fooled.  A read-only database
  role is still recommended and the page says so.
* **How much comes back.**  At most ``max_rows`` rows: the query is wrapped in ``LIMIT
  max_rows + 1``.  More rows is an error, not a silent cut: the first rows of an unordered
  query are an arbitrary sample, and an analysis of them looks like an analysis of the table.
* **Secrets.**  The password is used for one connection and kept nowhere; error texts are
  built from error classes, never from the connection string.
"""

from __future__ import annotations

import datetime as dt
import decimal
import hashlib
import ipaddress
import json
import re
import socket
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence, Tuple
from urllib.parse import parse_qs, unquote, urlparse

import pandas as pd

DEFAULT_MAX_ROWS = 200_000
DEFAULT_MAX_BYTES = 50 * 1024 * 1024
MAX_TABLES = 5
MAX_QUERY_CHARS = 20_000
CONNECT_TIMEOUT_SECONDS = 10
STATEMENT_TIMEOUT_MS = 60_000
HTTP_TIMEOUT_SECONDS = 30
MAX_REDIRECTS = 5
TABLE_LIST_LIMIT = 500


class SourceError(Exception):
    """A source could not give a table; ``code`` says why (the page words it)."""

    def __init__(self, code: str, message: str, **values: Any) -> None:
        super().__init__(message)
        self.code = code
        self.values = values


@dataclass
class SourceTable:
    """One table from a source, ready to be treated as an uploaded file."""

    name: str
    data: bytes
    rows: int
    columns: List[str]
    dropped: List[str] = field(default_factory=list)   # binary columns left out
    renamed: List[str] = field(default_factory=list)   # "id -> id_2" for repeated names

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.data).hexdigest()


# ------------------------------------------------------------------ where the server may connect

def _public(address: ipaddress._BaseAddress) -> bool:
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return address.is_global and not address.is_multicast


def resolve_host(host: str, port: int, *, allow_private: bool,
                 resolver: Callable[..., Sequence[Tuple[Any, ...]]] = socket.getaddrinfo) -> str:
    """The address to connect to, after every address the name has was checked."""
    host = str(host or "").strip()
    if not host or len(host) > 253 or not re.fullmatch(r"[A-Za-z0-9.\-:\[\]_]+", host):
        raise SourceError("bad_host", "The host name is not valid.")
    if not 0 < int(port) < 65536:
        raise SourceError("bad_port", "The port must be between 1 and 65535.")
    try:
        answers = resolver(host.strip("[]"), int(port), type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError, OSError) as error:
        raise SourceError("unknown_host", "The host name could not be found.") from error
    addresses = []
    for answer in answers:
        try:
            addresses.append(ipaddress.ip_address(answer[4][0].split("%")[0]))
        except (ValueError, IndexError, TypeError):
            continue
    if not addresses:
        raise SourceError("unknown_host", "The host name could not be found.")
    if not allow_private and not all(_public(address) for address in addresses):
        raise SourceError("private_host", "This server connects only to databases on public addresses.")
    return str(addresses[0])


# ------------------------------------------------------------------ PostgreSQL

@dataclass
class PostgresSettings:
    host: str
    database: str
    user: str
    password: str = field(default="", repr=False)
    port: int = 5432
    sslmode: str = "prefer"

    def describe(self) -> Dict[str, Any]:
        """What may be shown and stored: never the password."""
        return {"host": self.host, "port": self.port, "database": self.database, "user": self.user}


SSL_MODES = ("disable", "allow", "prefer", "require", "verify-ca", "verify-full")


def postgres_settings(values: Mapping[str, Any]) -> PostgresSettings:
    """Settings from a form: a connection URL, or host / port / database / user / password."""
    url = str(values.get("url") or "").strip()
    fields: Dict[str, Any] = {}
    if url:
        parsed = urlparse(url)
        if parsed.scheme not in {"postgres", "postgresql"}:
            raise SourceError("bad_url", "A connection URL starts with postgresql://")
        query = parse_qs(parsed.query)
        try:
            port = parsed.port
        except ValueError as error:
            raise SourceError("bad_port", "The port must be between 1 and 65535.") from error
        fields = {"host": parsed.hostname or "", "port": port or 5432,
                  "database": unquote(parsed.path.lstrip("/")), "user": unquote(parsed.username or ""),
                  "password": unquote(parsed.password or ""),
                  "sslmode": (query.get("sslmode") or ["prefer"])[0]}
    for name in ("host", "database", "user", "password", "sslmode"):
        if values.get(name):
            fields[name] = str(values[name]).strip() if name != "password" else str(values[name])
    if values.get("port"):
        try:
            fields["port"] = int(values["port"])
        except (TypeError, ValueError) as error:
            raise SourceError("bad_port", "The port must be between 1 and 65535.") from error
    missing = [name for name in ("host", "database", "user") if not fields.get(name)]
    if missing:
        raise SourceError("missing_fields", "Fill in the host, the database and the user.", fields=missing)
    if fields.get("sslmode", "prefer") not in SSL_MODES:
        raise SourceError("bad_sslmode", "Unknown SSL mode.")
    return PostgresSettings(**fields)


_READS = re.compile(r"^\s*\(*\s*(select|with|table|values)\b", re.IGNORECASE)


def _scan(text: str) -> Tuple[str, str]:
    """(the query's own words with strings and comments blanked, the query without its semicolons)."""
    bare, clean, index, length = [], [], 0, len(text)
    while index < length:
        char, rest = text[index], text[index:index + 2]
        if rest == "--":
            end = text.find("\n", index)
            end = length if end < 0 else end
            clean.append(text[index:end]); bare.append(" "); index = end
        elif rest == "/*":
            end = text.find("*/", index + 2)
            end = length if end < 0 else end + 2
            clean.append(text[index:end]); bare.append(" "); index = end
        elif char in "'\"":
            end = index + 1
            while end < length:
                if text[end] == char and text[end + 1:end + 2] == char:
                    end += 2
                elif text[end] == char:
                    end += 1
                    break
                else:
                    end += 1
            clean.append(text[index:end]); bare.append(" '' " if char == "'" else " name "); index = end
        elif char == "$" and re.match(r"\$\w*\$", text[index:]):
            tag = re.match(r"\$\w*\$", text[index:]).group(0)
            end = text.find(tag, index + len(tag))
            end = length if end < 0 else end + len(tag)
            clean.append(text[index:end]); bare.append(" '' "); index = end
        else:
            bare.append(char)
            if char != ";":
                clean.append(char)
            index += 1
    return "".join(bare), "".join(clean)


def check_query(query: str) -> str:
    """One statement that reads, without its trailing semicolon (it is wrapped in a sub-query).

    The text check gives a clear message first; the read-only transaction is the real guard
    ("WITH gone AS (DELETE ...) SELECT ..." passes here and is refused by the database)."""
    text = str(query or "").strip()
    if not text:
        raise SourceError("empty_query", "Write a query, or pick tables.")
    if len(text) > MAX_QUERY_CHARS:
        raise SourceError("long_query", "The query is too long.", limit=MAX_QUERY_CHARS)
    bare, clean = _scan(text)
    if ";" in bare.strip().rstrip(";").rstrip():
        raise SourceError("several_statements", "Send one query at a time.")
    if not _READS.match(bare):
        raise SourceError("not_a_read", "Only a query that reads (SELECT or WITH) can be run.")
    return clean.strip()


def _connect(settings: PostgresSettings, *, allow_private: bool, resolver=socket.getaddrinfo):
    try:
        import psycopg
    except ImportError as error:  # pragma: no cover - the dependency is in requirements.txt
        raise SourceError("no_driver", "PostgreSQL support is not installed on this server.") from error
    address = resolve_host(settings.host, settings.port, allow_private=allow_private, resolver=resolver)
    try:
        connection = psycopg.connect(
            host=settings.host, hostaddr=address, port=settings.port, dbname=settings.database,
            user=settings.user, password=settings.password, sslmode=settings.sslmode,
            connect_timeout=CONNECT_TIMEOUT_SECONDS, application_name="data-prism (read only)")
    except psycopg.OperationalError as error:
        raise _connection_error(error) from None
    # BEGIN READ ONLY on every transaction (works through connection poolers, unlike startup options).
    connection.read_only = True
    return connection


def _connection_error(error: Exception) -> SourceError:
    text = str(error).lower()
    if "password authentication failed" in text or "no password supplied" in text or "authentication" in text:
        return SourceError("auth_failed", "The user name or password was not accepted.")
    if "does not exist" in text and "database" in text:
        return SourceError("no_database", "There is no database with this name on the server.")
    if "ssl" in text:
        return SourceError("ssl_failed", "The secure connection (SSL) failed; check the SSL mode.")
    if "timeout" in text or "timed out" in text:
        return SourceError("unreachable", "The server did not answer in time. Is it open to connections from "
                                          "this service?")
    return SourceError("unreachable", "The database server could not be reached.")


def _query_error(error: Exception) -> SourceError:
    import psycopg

    if isinstance(error, psycopg.errors.ReadOnlySqlTransaction):
        return SourceError("not_a_read", "Only a query that reads (SELECT or WITH) can be run.")
    if isinstance(error, psycopg.errors.QueryCanceled):
        return SourceError("query_timeout", "The query ran longer than {seconds} seconds.",
                           seconds=STATEMENT_TIMEOUT_MS // 1000)
    if isinstance(error, psycopg.errors.InsufficientPrivilege):
        return SourceError("no_permission", "This user may not read that table.")
    if isinstance(error, psycopg.errors.UndefinedTable):
        return SourceError("no_table", "There is no such table.")
    if isinstance(error, psycopg.OperationalError):
        return _connection_error(error)
    primary = str(getattr(getattr(error, "diag", None), "message_primary", None) or "")
    if "data-modifying" in primary:
        return SourceError("not_a_read", "Only a query that reads (SELECT or WITH) can be run.")
    if primary and isinstance(error, psycopg.DatabaseError):
        # The database's own words ("division by zero", "column x does not exist"): no secrets in them.
        return SourceError("query_error", "The database did not accept the query: {detail}", detail=primary[:300])
    return SourceError("query_failed", "The query failed in the database.")


def _begin(cursor) -> None:
    cursor.execute(f"SET LOCAL statement_timeout = {int(STATEMENT_TIMEOUT_MS)}")
    cursor.execute("SET LOCAL lock_timeout = 5000")
    cursor.execute("SET LOCAL idle_in_transaction_session_timeout = 60000")


def list_tables(settings: PostgresSettings, *, allow_private: bool, resolver=socket.getaddrinfo) -> List[Dict[str, Any]]:
    """Tables and views the user can read, with an estimate of their rows (from statistics, not a count)."""
    import psycopg

    connection = _connect(settings, allow_private=allow_private, resolver=resolver)
    try:
        with connection.cursor() as cursor:
            _begin(cursor)
            cursor.execute(
                """
                SELECT t.table_schema, t.table_name, t.table_type,
                       GREATEST(COALESCE(c.reltuples, -1), -1)::bigint,
                       (SELECT count(*) FROM information_schema.columns k
                         WHERE k.table_schema = t.table_schema AND k.table_name = t.table_name)
                  FROM information_schema.tables t
                  LEFT JOIN pg_catalog.pg_namespace n ON n.nspname = t.table_schema
                  LEFT JOIN pg_catalog.pg_class c ON c.relnamespace = n.oid AND c.relname = t.table_name
                 WHERE t.table_schema NOT IN ('pg_catalog', 'information_schema')
                   AND t.table_schema NOT LIKE 'pg\\_%%'
                   AND has_table_privilege(quote_ident(t.table_schema) || '.' || quote_ident(t.table_name), 'SELECT')
                 ORDER BY t.table_schema = 'public' DESC, t.table_schema, t.table_name
                 LIMIT %s
                """, (TABLE_LIST_LIMIT,))
            rows = cursor.fetchall()
    except psycopg.Error as error:
        raise _query_error(error) from None
    finally:
        connection.close()
    return [{"schema": schema, "name": name, "view": kind == "VIEW",
             "rows": None if estimate is None or estimate < 0 else int(estimate), "columns": int(columns)}
            for schema, name, kind, estimate, columns in rows]


def _cell(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, decimal.Decimal):
        return float(value) if value.is_finite() else None
    if isinstance(value, dt.datetime):
        return value.isoformat(sep=" ")
    if isinstance(value, (dt.date, dt.time)):
        return value.isoformat()
    if isinstance(value, dt.timedelta):
        return value.total_seconds()
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, default=str)
    return str(value)


def _unique_names(names: Iterable[str]) -> Tuple[List[str], List[str]]:
    seen: Dict[str, int] = {}
    result, renamed = [], []
    for name in names:
        base = str(name or "column").strip() or "column"
        count = seen.get(base.lower(), 0)
        seen[base.lower()] = count + 1
        if count:
            new = f"{base}_{count + 1}"
            while new.lower() in seen:
                count += 1
                new = f"{base}_{count + 1}"
            seen[new.lower()] = 1
            renamed.append(f"{base} -> {new}")
            base = new
        result.append(base)
    return result, renamed


def _binary_type(type_code: int) -> bool:
    return type_code == 17  # bytea


_INTEGER_TYPES = {20, 21, 23}  # int8, int2, int4


def rows_to_table(name: str, description: Sequence[Any], rows: Sequence[Sequence[Any]],
                  *, max_bytes: int = DEFAULT_MAX_BYTES) -> SourceTable:
    """Database rows -> CSV bytes, the way a careful export would write them."""
    names, renamed = _unique_names(column.name for column in description)
    keep = [index for index, column in enumerate(description) if not _binary_type(column.type_code)]
    dropped = [names[index] for index in range(len(names)) if index not in keep]
    frame = pd.DataFrame([[_cell(row[index]) for index in keep] for row in rows],
                         columns=[names[index] for index in keep])
    for index in keep:
        column = names[index]
        if description[index].type_code in _INTEGER_TYPES and len(frame):
            frame[column] = pd.array(frame[column], dtype="Int64")  # 3, not 3.0, when a value is missing
    data = frame.to_csv(index=False).encode("utf-8")
    if len(data) > max_bytes:
        raise SourceError("too_large", "The result is larger than {megabytes} MB.", megabytes=max_bytes // (1024 * 1024))
    return SourceTable(name=name, data=data, rows=len(frame), columns=list(frame.columns), dropped=dropped,
                       renamed=renamed)


def _file_name(text: str) -> str:
    name = re.sub(r"[^\w\-]+", "_", str(text), flags=re.UNICODE).strip("_")[:80]
    return f"{name or 'query'}.csv"


def _primary_key(cursor, schema: str, name: str) -> List[str]:
    cursor.execute(
        """
        SELECT a.attname
          FROM pg_catalog.pg_index i
          JOIN pg_catalog.pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = ANY (i.indkey)
         WHERE i.indisprimary AND i.indrelid = to_regclass(format('%%I.%%I', %s::text, %s::text))
         ORDER BY array_position(i.indkey::int2[], a.attnum)
        """, (schema, name))
    return [row[0] for row in cursor.fetchall()]


def _row_key(row: Sequence[Any]) -> Tuple[Any, ...]:
    return tuple((value is None, str(value)) for value in row)


def fetch_postgres(settings: PostgresSettings, *, tables: Sequence[Mapping[str, str]] = (), query: str = "",
                   allow_private: bool, max_rows: int = DEFAULT_MAX_ROWS, max_bytes: int = DEFAULT_MAX_BYTES,
                   resolver=socket.getaddrinfo) -> List[SourceTable]:
    """Up to ``MAX_TABLES`` whole tables, or the result of one query, each as a CSV file."""
    import psycopg
    from psycopg import sql

    if bool(tables) == bool(str(query or "").strip()):
        raise SourceError("tables_or_query", "Pick tables or write a query (not both).")
    if len(tables) > MAX_TABLES:
        raise SourceError("too_many", "Pick at most {limit} tables.", limit=MAX_TABLES)
    jobs: List[Tuple[str, Any, Any]] = []  # (file label, table identifier or None, query)
    if tables:
        used = set()
        for table in tables:
            schema, name = str(table.get("schema") or "public"), str(table.get("name") or "")
            if not name:
                raise SourceError("no_table", "There is no such table.")
            label = name if name not in used else f"{schema}_{name}"
            used.add(label)
            jobs.append((label, (schema, name), None))
    else:
        jobs.append(("query", None, sql.SQL(check_query(query))))
    connection = _connect(settings, allow_private=allow_private, resolver=resolver)
    results = []
    limit = sql.Literal(int(max_rows) + 1)
    try:
        for label, table, statement in jobs:
            with connection.cursor() as cursor:
                _begin(cursor)
                if table is not None:
                    # A table has no row order of its own (rows move inside the file the database keeps):
                    # by its primary key, so loading the same table twice gives the same file.
                    key = _primary_key(cursor, *table)
                    order = sql.SQL(" ORDER BY {}").format(sql.SQL(", ").join(map(sql.Identifier, key))) if key else sql.SQL("")
                    cursor.execute(sql.SQL("SELECT * FROM {}{} LIMIT {}").format(sql.Identifier(*table), order, limit))
                else:
                    # New lines around the query: a closing "-- comment" must not swallow the wrapper. The
                    # query's own ORDER BY is kept.
                    key = None
                    cursor.execute(sql.SQL("SELECT * FROM (\n{}\n) AS data_prism_source LIMIT {}").format(statement, limit))
                rows = cursor.fetchall()
                description = cursor.description or []
            connection.rollback()  # read only: nothing to keep; ends the transaction
            if len(rows) > max_rows:
                raise SourceError("too_many_rows", "“{table}” has more than {limit} rows. Filter or group it in a "
                                  "query (for example one period, or one row per customer).",
                                  table=label, limit=max_rows)
            if table is not None and not key:
                rows.sort(key=_row_key)  # no key: one fixed order of the same rows
            results.append(rows_to_table(_file_name(label), description, rows, max_bytes=max_bytes))
    except psycopg.Error as error:
        raise _query_error(error) from None
    finally:
        connection.close()
    if sum(len(table.data) for table in results) > max_bytes:
        raise SourceError("too_large", "The result is larger than {megabytes} MB.", megabytes=max_bytes // (1024 * 1024))
    return results


# ------------------------------------------------------------------ Google Sheets

_SHEET = re.compile(r"^/spreadsheets/d/(?P<id>[A-Za-z0-9_-]{20,})(?:/|$)")
_PUBLISHED = re.compile(r"^/spreadsheets/d/e/(?P<id>[A-Za-z0-9_-]{20,})(?:/|$)")
_ALLOWED_HOSTS = ("docs.google.com",)
_ALLOWED_SUFFIXES = (".googleusercontent.com",)


def sheet_export_url(link: str) -> str:
    """The CSV export address of the tab a Google Sheets link points to."""
    parsed = urlparse(str(link or "").strip())
    if parsed.scheme != "https" or parsed.hostname != "docs.google.com":
        raise SourceError("bad_sheet_link", "Paste a link that starts with https://docs.google.com/spreadsheets/")
    gid = None
    for part in (parsed.query, parsed.fragment):
        found = re.search(r"(?:^|[&#?])gid=(\d+)", part)
        if found:
            gid = found.group(1)
    published = _PUBLISHED.match(parsed.path)
    if published:
        url = f"https://docs.google.com/spreadsheets/d/e/{published.group('id')}/pub?output=csv"
    else:
        match = _SHEET.match(parsed.path)
        if not match:
            raise SourceError("bad_sheet_link", "Paste a link that starts with https://docs.google.com/spreadsheets/")
        url = f"https://docs.google.com/spreadsheets/d/{match.group('id')}/export?format=csv"
    return url + (f"&gid={gid}" if gid else "")


def _allowed(url: str) -> bool:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    return parsed.scheme == "https" and (host in _ALLOWED_HOSTS or host.endswith(_ALLOWED_SUFFIXES))


def _download_name(header: str) -> str:
    found = re.search(r"filename\*=UTF-8''([^;]+)", header or "") or re.search(r'filename="([^"]+)"', header or "")
    if not found:
        return "sheet.csv"
    stem = re.sub(r"\.csv$", "", unquote(found.group(1)), flags=re.IGNORECASE)
    return _file_name(stem)


def fetch_sheet(link: str, *, session: Any = None, max_bytes: int = DEFAULT_MAX_BYTES) -> SourceTable:
    """One tab of a sheet shared with "anyone with the link", as its CSV export."""
    import requests

    session = session or requests.Session()
    url = sheet_export_url(link)
    for _hop in range(MAX_REDIRECTS + 1):
        if not _allowed(url):
            raise SourceError("bad_sheet_link", "Paste a link that starts with https://docs.google.com/spreadsheets/")
        try:
            response = session.get(url, timeout=HTTP_TIMEOUT_SECONDS, allow_redirects=False, stream=True)
        except requests.RequestException as error:
            raise SourceError("sheet_unreachable", "Google Sheets could not be reached.") from error
        if response.status_code in {301, 302, 303, 307, 308}:
            location = response.headers.get("Location", "")
            response.close()
            if location.startswith("https://accounts.google.com") or "ServiceLogin" in location:
                raise SourceError("sheet_private", "This sheet is not shared. Set its access to “Anyone with the "
                                                   "link”, or download it as CSV and upload the file.")
            url = location
            continue
        break
    else:
        raise SourceError("sheet_unreachable", "Google Sheets could not be reached.")
    with response:
        if response.status_code in {401, 403}:
            raise SourceError("sheet_private", "This sheet is not shared. Set its access to “Anyone with the "
                                               "link”, or download it as CSV and upload the file.")
        if response.status_code == 404:
            raise SourceError("sheet_missing", "No sheet at this link (deleted, or a wrong tab).")
        if response.status_code >= 400:
            raise SourceError("sheet_unreachable", "Google Sheets could not be reached.")
        kind = response.headers.get("Content-Type", "").lower()
        chunks, size = [], 0
        for chunk in response.iter_content(64 * 1024):
            size += len(chunk)
            if size > max_bytes:
                raise SourceError("too_large", "The result is larger than {megabytes} MB.",
                                  megabytes=max_bytes // (1024 * 1024))
            chunks.append(chunk)
        data = b"".join(chunks)
        name = _download_name(response.headers.get("Content-Disposition", ""))
    if "html" in kind or data[:200].lstrip().lower().startswith((b"<!doctype html", b"<html")):
        raise SourceError("sheet_private", "This sheet is not shared. Set its access to “Anyone with the link”, "
                                           "or download it as CSV and upload the file.")
    if not data.strip():
        raise SourceError("sheet_empty", "The sheet is empty.")
    lines = data.count(b"\n") + (0 if data.endswith(b"\n") else 1)
    header = data.split(b"\n", 1)[0].decode("utf-8", "replace")
    return SourceTable(name=name, data=data, rows=max(lines - 1, 0), columns=[part for part in header.split(",")])
