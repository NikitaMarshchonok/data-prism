"""An append-only audit log whose records are chained by hashes.

Who ran which analysis on which file, who downloaded a report, deleted an
account, or sent anything to an outside language model: a bank or a clinic
must be able to answer that later, and to show that the answer was not
edited. Each record holds the SHA-256 hash of the record before it, and its
own hash covers its content and that link. Changing, removing or reordering
any record in the middle breaks every hash after it, which ``verify`` finds.

What the chain does not prove on its own: someone who can rewrite the whole
file can rebuild a consistent chain, and cutting records off the end leaves
a valid shorter chain. Both are caught only by comparing the head (the last
hash and the record count, shown by ``/readyz`` and ``verify``) with a copy
kept elsewhere, for example in the operator's ticket system once a day.

The log holds no data values, prompts or file names: actors are keyed
pseudonyms, datasets are their SHA-256 hash, sizes and the kinds of personal
data found. Writes take an exclusive file lock, so several worker processes
can share one log.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional

try:  # POSIX; the container and every supported server
    import fcntl
except ImportError:  # pragma: no cover - Windows development only
    fcntl = None

AUDIT_CONTRACT = "audit-log-v1"
GENESIS = "0" * 64
EVENTS = {
    "analysis_completed", "analysis_failed", "report_downloaded", "result_exported", "external_ai_request",
    "account_exported", "account_deleted", "audit_exported", "checkout_started", "plan_changed",
    "analysis_refused_limit",
}
_MAX_DETAIL = 2000


class AuditError(RuntimeError):
    """The audit log cannot be written or read."""


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def record_hash(record: Mapping[str, Any]) -> str:
    body = {key: value for key, value in record.items() if key != "hash"}
    return hashlib.sha256(_canonical(body)).hexdigest()


def actor_id(scope: Optional[str], key: bytes) -> Optional[str]:
    """A stable pseudonym of the account or browser scope: the log never holds the scope itself."""
    if not scope:
        return None
    return "actor_" + hmac.new(key, f"actor\x00{scope}".encode(), hashlib.sha256).hexdigest()[:16]


class AuditLog:
    def __init__(self, path: os.PathLike):
        self.path = Path(path)
        self.lock_path = self.path.with_name(self.path.name + ".lock")

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.lock_path, "a+") as lock:
            if fcntl is not None:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def _last(self) -> Optional[Dict[str, Any]]:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return None
        with self.path.open("rb") as handle:  # read backwards to the last full line
            handle.seek(0, os.SEEK_END)
            end = handle.tell()
            step, data = 4096, b""
            while end > 0 and data.count(b"\n") < 2:
                start = max(0, end - step)
                handle.seek(start)
                data = handle.read(end - start) + data
                end = start
        lines = [line for line in data.splitlines() if line.strip()]
        try:
            return json.loads(lines[-1])
        except (IndexError, ValueError) as error:
            raise AuditError(f"The last audit record is unreadable: {error}") from error

    def append(self, event: str, *, actor: Optional[str] = None, details: Optional[Mapping[str, Any]] = None,
               now: Optional[datetime] = None) -> Dict[str, Any]:
        if event not in EVENTS:
            raise AuditError(f"Unknown audit event {event!r}.")
        details = dict(details or {})
        if len(_canonical(details)) > _MAX_DETAIL:
            raise AuditError("Audit details are too large; log facts, not data.")
        with self._locked():
            last = self._last()
            record = {
                "contract": AUDIT_CONTRACT,
                "seq": (last["seq"] + 1) if last else 1,
                "time": (now or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
                "event": event, "actor": actor, "details": details,
                "prev": last["hash"] if last else GENESIS,
            }
            record["hash"] = record_hash(record)
            descriptor = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0),
                                 0o600)
            with os.fdopen(descriptor, "ab") as handle:
                handle.write(_canonical(record) + b"\n")
                handle.flush()
                os.fsync(handle.fileno())
        return record

    def records(self) -> Iterator[Dict[str, Any]]:
        if not self.path.exists():
            return
        with self.path.open("rb") as handle:
            for number, line in enumerate(handle, start=1):
                if line.strip():
                    try:
                        yield json.loads(line)
                    except ValueError as error:
                        raise AuditError(f"Line {number} of the audit log is not a record.") from error

    def verify(self) -> Dict[str, Any]:
        """Walk the chain: every link, every hash, every sequence number."""
        previous, count = GENESIS, 0
        try:
            for count, record in enumerate(self.records(), start=1):
                if record.get("seq") != count:
                    return _broken(count, "a record is missing or out of order", previous)
                if record.get("prev") != previous:
                    return _broken(count, "the link to the previous record does not match", previous)
                if record.get("hash") != record_hash(record):
                    return _broken(count, "the record was changed after it was written", previous)
                previous = record["hash"]
        except AuditError as error:
            return _broken(count + 1, str(error), previous)
        return {"contract": AUDIT_CONTRACT, "status": "intact", "records": count, "head": previous,
                "head_fingerprint": previous[:12]}

    def export(self, since: Optional[str] = None) -> List[Dict[str, Any]]:
        return [record for record in self.records() if since is None or record.get("time", "") >= since]


def _broken(position: int, reason: str, last_good: str) -> Dict[str, Any]:
    return {"contract": AUDIT_CONTRACT, "status": "broken", "first_bad_record": position, "reason": reason,
            "records_before": position - 1, "last_good_head": last_good}


def default_path(state_dir: os.PathLike) -> Path:
    return Path(state_dir) / "audit" / "audit-log.jsonl"


# ------------------------------------------------- the deployment's one log

_CONFIGURED: Dict[str, Any] = {"log": None, "required": False}


def configure(path: Optional[os.PathLike], *, required: bool = False) -> None:
    """Set the log that :func:`record` writes to (``None`` turns logging off)."""
    _CONFIGURED["log"] = AuditLog(path) if path else None
    _CONFIGURED["required"] = bool(required)


def configured() -> Optional[AuditLog]:
    return _CONFIGURED["log"]


def record(event: str, *, actor: Optional[str] = None, details: Optional[Mapping[str, Any]] = None
           ) -> Optional[Dict[str, Any]]:
    """Write one event. A failure is logged and ignored, unless the deployment requires the audit log."""
    log = _CONFIGURED["log"]
    if log is None:
        return None
    try:
        return log.append(event, actor=actor, details=details)
    except Exception as error:  # noqa: BLE001 - see the docstring
        if _CONFIGURED["required"]:
            raise AuditError("The audit log could not be written.") from error
        import logging
        logging.getLogger(__name__).error("Audit record %s could not be written: %s", event, type(error).__name__)
        return None


def head(log: Optional[AuditLog] = None) -> Dict[str, Any]:
    """The last record's position and hash, cheap enough for every health check (no full walk)."""
    log = log or _CONFIGURED["log"]
    if log is None:
        return {"status": "off"}
    try:
        last = log._last()
    except (AuditError, OSError):
        return {"status": "unreadable"}
    if last is None:
        return {"status": "empty", "records": 0}
    return {"status": "writing", "records": last.get("seq"), "head_fingerprint": str(last.get("hash"))[:12],
            "last_time": last.get("time")}
