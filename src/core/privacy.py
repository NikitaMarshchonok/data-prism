"""Personal data in an uploaded table: find it, replace it before the analysis, say what was done.

A bank or a clinic cannot send a table of e-mails, phone numbers and card
numbers through an analysis service and hope that nothing keeps them. Here
the table is cleaned the moment it is read, before profiling, engines,
reports, saved sessions or any language model see it:

* **direct identifiers** (e-mail, phone, card number, IBAN, IP address,
  national id, person name, street address) are replaced by a *pseudonym*:
  ``email_3f9a1c0b7d2e``. The same value always gets the same code (a keyed
  HMAC-SHA256), so counting customers, joining, repeated-order checks and
  per-customer models still work, but the value itself is gone;
* a **date of birth** keeps only its year;
* e-mails, international phone numbers and card numbers written **inside
  free text** (a comment, a note) are cut out of the text;
* **quasi-identifiers** (sex, age, birth year, postcode, ...) are left in
  place but measured: the share of rows that sit in a group of fewer than
  ``K_ANONYMITY`` rows with the same combination, which is how a person is
  re-identified from "harmless" columns.

Values are checked, not only names: a card number must pass the Luhn check,
an IBAN its mod-97 check, so a column of random 16-digit ids is not taken for
cards. Honest limits: pseudonymised data is still personal data in the sense
of the GDPR (whoever holds the key can test a guess), a person's name in an
oddly named column without a recognisable shape is missed, and phone numbers
without a ``+`` are found only in a column named like a phone.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import os
import re
import secrets
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

PRIVACY_CONTRACT = "privacy-v1"
POLICIES = ("mask", "report")
SAMPLE = 2000
K_ANONYMITY = 5
_KEY_ENV = "DATA_PRISM_PSEUDONYM_KEY"
_POLICY_ENV = "DATA_PRISM_PII_POLICY"

TITLES = {
    "email": "e-mail addresses", "phone": "phone numbers", "card": "card numbers", "iban": "bank account numbers",
    "ip": "IP addresses", "national_id": "national id numbers", "name": "people's names",
    "address": "street addresses", "birth_date": "dates of birth",
}
KINDS = tuple(TITLES)
TOKEN = re.compile(r"^(?:%s)_[0-9a-f]{12}$" % "|".join(KINDS))

_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s.]{2,}$")
_EMAIL_IN = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}")
_PHONE_INTERNATIONAL = re.compile(r"^\+\d[\d\s().-]{6,20}$")
_PHONE_IN = re.compile(r"\+\d[\d\s().-]{6,18}\d")
_CARD_IN = re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])")
_IBAN = re.compile(r"^[A-Z]{2}\d{2}[A-Z0-9]{11,30}$")
_SSN = re.compile(r"^\d{3}-\d{2}-\d{4}$")
_SNILS = re.compile(r"^\d{3}-\d{3}-\d{3}[ -]\d{2}$")
_HONORIFIC = re.compile(r"\b(?:mr|mrs|ms|miss|dr|master|mme|mlle)\b\.?", re.IGNORECASE)
_NAME_WORD = re.compile(r"^[A-ZА-ЯЁ][a-zа-яё'’-]+$")

# Column names, as sets of lower-case words (``CustomerEmail`` -> {customer, email}).
_HINTS = {
    "email": {"email", "e_mail", "mail", "почта", "емейл", "имейл"},
    "phone": {"phone", "telephone", "tel", "mobile", "cell", "msisdn", "телефон", "тел", "мобильный"},
    "card": {"card_number", "pan", "cc_number", "номер_карты"},
    "iban": {"iban"},
    "ip": {"ip", "ip_address"},
    "national_id": {"ssn", "snils", "passport", "national_id", "id_number", "teudat_zehut", "inn", "паспорт",
                    "снилс", "инн", "tax_id"},
    "address": {"address", "street", "addr", "street_address", "адрес", "улица"},
    "birth_date": {"dob", "birth_date", "birthdate", "date_of_birth", "birthday", "дата_рождения",
                   "день_рождения"},
}
_PERSON_WORDS = {"first", "last", "full", "customer", "client", "patient", "employee", "contact", "user", "given",
                 "family", "middle", "person", "buyer", "member", "student", "passenger", "holder"}
_PERSON_NAMES = {"surname", "fio", "фио", "имя", "фамилия", "отчество", "firstname", "lastname", "fullname"}
_QUASI = {
    "sex": {"sex", "gender", "пол"},
    "age": {"age", "возраст"},
    "birth year": {"birth_year", "year_of_birth", "dob", "birth_date", "birthdate", "date_of_birth", "birthday",
                   "дата_рождения", "год_рождения"},
    "postcode": {"zip", "zipcode", "zip_code", "postcode", "post_code", "postal_code", "postal", "индекс"},
    "ethnicity": {"race", "ethnicity", "nationality", "национальность"},
}


class PrivacyError(ValueError):
    """The privacy settings of the deployment are invalid."""


# ------------------------------------------------------------------ settings

def policy(environ: Optional[Mapping[str, str]] = None) -> str:
    """``mask`` (default): replace personal data before the analysis; ``report``: only say where it is."""
    value = ((environ if environ is not None else os.environ).get(_POLICY_ENV) or "mask").strip().lower()
    if value not in POLICIES:
        raise PrivacyError(f"{_POLICY_ENV} must be one of {POLICIES}, not {value!r}.")
    return value


def pseudonym_key(directory: Optional[os.PathLike] = None, environ: Optional[Mapping[str, str]] = None) -> bytes:
    """The key of the pseudonyms: from the environment, else ``pseudonym.key`` in ``directory`` (made once).

    Without either, a key for this process only: codes then change after a restart. Whoever holds the
    key can check a guess ("is email_3f9a… alice@x.com?"), so it is kept like a password and backed up
    with the state: without it, new uploads get new codes for the same people.
    """
    configured = ((environ if environ is not None else os.environ).get(_KEY_ENV) or "").strip()
    if configured:
        if len(configured) < 32:
            raise PrivacyError(f"{_KEY_ENV} must be at least 32 characters.")
        return configured.encode("utf-8")
    if directory is None:
        return _PROCESS_KEY
    path = Path(directory) / "pseudonym.key"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    except FileExistsError:
        key = path.read_bytes()
        if len(key) < 32:
            raise PrivacyError(f"{path} is damaged: the pseudonym key is shorter than 32 bytes.")
        return key
    key = secrets.token_bytes(32)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(key)
    return key


_PROCESS_KEY = secrets.token_bytes(32)


def pseudonym(value: Any, kind: str, key: bytes) -> str:
    """A stable code for one value; equal values (after normalising) get equal codes."""
    text = str(value).strip()
    if TOKEN.match(text):
        return text
    if kind in {"phone", "card"}:
        text = re.sub(r"\D", "", text)
    elif kind == "iban":
        text = re.sub(r"\s", "", text).upper()
    else:
        text = " ".join(text.casefold().split())
    digest = hmac.new(key, f"{kind}\x00{text}".encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{kind}_{digest[:12]}"


# ----------------------------------------------------------------- detection

def _words(column: Any) -> Tuple[str, set]:
    text = re.sub(r"([a-zа-яё0-9])([A-ZА-ЯЁ])", r"\1_\2", str(column).strip())
    normal = re.sub(r"[^0-9a-zа-яё]+", "_", text.lower()).strip("_")
    return normal, set(normal.split("_"))


def _hinted(column: Any, names: set) -> bool:
    normal, words = _words(column)
    return normal in names or bool(words & {name for name in names if "_" not in name})


def _luhn(digits: str) -> bool:
    total = 0
    for position, digit in enumerate(reversed(digits)):
        number = int(digit)
        if position % 2:
            number = number * 2 - 9 if number > 4 else number * 2
        total += number
    return total % 10 == 0


def _is_card(value: str) -> bool:
    digits = re.sub(r"[ -]", "", value)
    return digits.isdigit() and 13 <= len(digits) <= 19 and len(set(digits)) > 1 and _luhn(digits)


def _is_iban(value: str) -> bool:
    text = re.sub(r"\s", "", value).upper()
    if not _IBAN.match(text):
        return False
    moved = text[4:] + text[:4]
    return int("".join(str(int(char, 36)) for char in moved)) % 97 == 1


def _is_ip(value: str) -> bool:
    if not re.fullmatch(r"[0-9a-fA-F:.]{7,45}", value) or ("." not in value and ":" not in value):
        return False
    try:
        ipaddress.ip_address(value)
    except ValueError:
        return False
    return True


def _is_snils(value: str) -> bool:
    if not _SNILS.match(value):
        return False
    digits = re.sub(r"\D", "", value)
    total = sum(int(digit) * weight for digit, weight in zip(digits[:9], range(9, 0, -1)))
    check = total % 101 if total > 100 else total
    return (0 if check in (100, 101) else check) == int(digits[9:])


def _is_person(value: str) -> bool:
    words = value.split()
    return 2 <= len(words) <= 4 and all(_NAME_WORD.match(word) for word in words)


def _strings(values: pd.Series) -> pd.Series:
    present = values.dropna()
    if pd.api.types.is_float_dtype(present):
        present = present[present == present.round()].astype("int64")  # 7.9e10 read as float is still a phone
    present = present.astype(str).str.strip()
    present = present[present != ""]
    return present.sample(SAMPLE, random_state=0) if len(present) > SAMPLE else present


def _share(values: pd.Series, test) -> float:
    return float(values.map(test).mean()) if len(values) else 0.0


def _detect_column(column: Any, values: pd.Series, people: bool = False) -> Optional[Dict[str, Any]]:
    """The kind of personal data a column holds, or ``None``.

    ``people``: the table already holds e-mails, phones or ids, so a plain ``name`` column of
    capitalised words is people's names and not, say, product names.
    """
    sample = _strings(values)
    if sample.empty or _share(sample, lambda text: bool(TOKEN.match(text))) > 0.5:
        return None
    unique = sample.nunique() / len(sample)
    numeric = pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)

    def found(kind: str, evidence: str, share: float) -> Dict[str, Any]:
        return {"column": str(column), "kind": kind, "title": TITLES[kind], "evidence": evidence,
                "share": round(share, 3)}

    tests = (("email", lambda text: bool(_EMAIL.match(text))), ("card", _is_card), ("iban", _is_iban),
             ("ip", _is_ip), ("national_id", lambda text: bool(_SSN.match(text)) or _is_snils(text)))
    for kind, test in tests:  # a shape no ordinary measure has: the values decide
        share = _share(sample, test)
        if share >= (0.5 if _hinted(column, _HINTS[kind]) else 0.9):
            return found(kind, "name and values" if _hinted(column, _HINTS[kind]) else "values", share)
    phone = _share(sample, lambda text: bool(_PHONE_INTERNATIONAL.match(text)))
    if phone >= 0.9:
        return found("phone", "values", phone)
    digits = _share(sample, lambda text: 7 <= len(re.sub(r"\D", "", text)) <= 15
                    and bool(re.fullmatch(r"[\d\s().+-]+", text)))
    if _hinted(column, _HINTS["phone"]) and digits >= 0.8:
        return found("phone", "name and values", digits)
    if _hinted(column, _HINTS["national_id"]) and unique >= 0.5:
        return found("national_id", "name", unique)
    if _hinted(column, _HINTS["birth_date"]):
        return found("birth_date", "name", 1.0)
    if numeric:
        return None
    normal, words = _words(column)
    person = _share(sample, _is_person)
    if normal in _PERSON_NAMES or words & _PERSON_NAMES or ("name" in words and words & _PERSON_WORDS):
        return found("name", "name", person)
    formal = _share(sample, lambda text: bool(_HONORIFIC.search(text) or re.fullmatch(r"[^\d,]{2,40},\s*[^\d,]{2,60}", text)))
    if normal == "name" and unique >= 0.5 and (formal >= 0.5 or (people and person >= 0.7)):
        return found("name", "name and values", person)
    if _hinted(column, _HINTS["address"]):
        return found("address", "name", unique)
    return None


def _quasi(frame: pd.DataFrame, masked: Mapping[str, str]) -> Dict[str, str]:
    columns = {}
    for column in frame.columns:
        if masked.get(str(column)) not in {None, "birth_date"}:
            continue
        normal, words = _words(column)
        for label, names in _QUASI.items():
            if label not in columns.values() and (normal in names or words & {n for n in names if "_" not in n}):
                columns[str(column)] = label
                break
    return columns


def reidentification(frame: pd.DataFrame, columns: Sequence[str]) -> Optional[Dict[str, Any]]:
    """How many rows share their combination of quasi-identifiers with fewer than ``K_ANONYMITY`` rows."""
    if len(columns) < 2 or frame.empty:
        return None
    combination = pd.util.hash_pandas_object(frame[list(columns)].astype(str), index=False)
    sizes = combination.map(combination.value_counts())
    below = int((sizes < K_ANONYMITY).sum())
    return {"columns": list(columns), "k": int(sizes.min()), "rows_below_k": below,
            "share_below_k": round(below / len(frame), 4), "threshold": K_ANONYMITY}


# -------------------------------------------------------------------- action

def _redact(text: Any, key: bytes, free_text: bool) -> Tuple[Any, set]:
    """E-mails anywhere; cards and phones only inside a longer text, never a bare number (an id is no card)."""
    if not isinstance(text, str) or len(text) < 7:
        return text, set()
    kinds = set()

    def swap(kind):
        def replace(match):
            kinds.add(kind)
            return pseudonym(match.group(0), kind, key)
        return replace

    text = _EMAIL_IN.sub(swap("email"), text)
    if free_text:
        text = _CARD_IN.sub(lambda match: swap("card")(match) if _is_card(match.group(0))
                            and len(text) > len(match.group(0)) + 3 else match.group(0), text)
        text = _PHONE_IN.sub(lambda match: swap("phone")(match) if len(text) > len(match.group(0)) + 3
                             else match.group(0), text)
    return text, kinds


def _birth_year(values: pd.Series) -> pd.Series:
    """Only the year of a date of birth: a year alone is shared by many people, a day is not."""
    if pd.api.types.is_numeric_dtype(values):
        numbers = pd.to_numeric(values, errors="coerce")
        if numbers.dropna().between(1800, 2100).all():
            return numbers.astype("Int64")  # already a year
        values = numbers.astype("Int64").astype(str)  # 19850214
        dates = pd.to_datetime(values, errors="coerce", format="%Y%m%d")
    elif pd.api.types.is_datetime64_any_dtype(values):
        dates = values
    else:
        dates = pd.to_datetime(values, errors="coerce", format="mixed")
    return dates.dt.year.astype("Int64")


def protect(frame: pd.DataFrame, *, key: Optional[bytes] = None, mode: Optional[str] = None
            ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Find personal data and, under the ``mask`` policy, replace it. Returns the table and the report.

    The input is not changed. Under ``report`` the table comes back as it was. Columns are handled by
    position, so repeated or non-text column names (which the readiness check reports) do not break it.
    """
    mode = policy() if mode is None else mode
    if mode not in POLICIES:
        raise PrivacyError(f"policy must be one of {POLICIES}")
    key = key or _PROCESS_KEY
    columns = [frame.iloc[:, position] for position in range(frame.shape[1])]
    names = [str(column) for column in frame.columns]
    found: Dict[int, Dict[str, Any]] = {}
    for people in (False, True):
        if people and not any(item["kind"] in {"email", "phone", "national_id", "card", "iban"}
                              for item in found.values()):
            break
        for position, values in enumerate(columns):
            if position not in found:
                item = _detect_column(names[position], values, people=people)
                if item:
                    found[position] = item
    changed = list(columns)
    redacted = []
    if mode == "mask":
        for position, item in found.items():
            values = columns[position]
            if item["kind"] == "birth_date":
                changed[position] = _birth_year(values).rename(values.name)
                item["action"] = "year kept"
                continue
            present = values.notna()
            if pd.api.types.is_float_dtype(values):
                text = values.map(lambda value: str(int(value)) if pd.notna(value) and value == int(value) else value)
            else:
                text = values
            codes = {raw: pseudonym(raw, item["kind"], key) for raw in pd.unique(text[present])}
            changed[position] = text.map(codes).where(present, None).astype(object)
            item["action"] = "replaced with codes"
    for position, values in enumerate(columns):
        if position in found or not (values.dtype == object or pd.api.types.is_string_dtype(values)):
            continue
        text = values.astype(str)
        hits = text.str.contains(r"@|\+\d|\d{4}[ -]?\d{4}[ -]?\d{4}", regex=True, na=False) & values.notna()
        if not hits.any():
            continue
        free_text = bool(text[values.notna()].str.contains(r"\s").mean() >= 0.3)
        edited, cells, found_kinds = values.copy(), 0, set()
        for row in np.flatnonzero(hits.to_numpy()):
            new, hit = _redact(values.iat[row], key, free_text)
            if hit:
                cells += 1
                found_kinds |= hit
                edited.iat[row] = new
        if cells:
            redacted.append({"column": names[position], "cells": cells, "kinds": sorted(found_kinds),
                             "action": "cut out of the text" if mode == "mask" else "found"})
            if mode == "mask":
                changed[position] = edited
    if mode == "mask" and (found or redacted):
        result = pd.concat(changed, axis=1, ignore_index=True)
        result.columns = frame.columns
        result.index = frame.index
    else:
        result = frame.copy() if mode == "mask" else frame
    items = [found[position] for position in sorted(found)]
    for item in items:
        item.setdefault("action", "found")
    unique_names = ~frame.columns.duplicated(keep=False)
    quasi = _quasi(result.loc[:, unique_names], {item["column"]: item["kind"] for item in items})
    risk = reidentification(result.loc[:, unique_names].rename(columns=str), list(quasi))
    if risk is not None:
        risk["labels"] = [quasi[column] for column in risk["columns"]]
    report = {"contract": PRIVACY_CONTRACT, "policy": mode, "masked": mode == "mask" and bool(items or redacted),
              "columns": items, "redacted": redacted, "reidentification": risk}
    report["summary"] = summary(report)
    return result, report


def summary(report: Mapping[str, Any]) -> str:
    """One sentence for people: what was found and what was done."""
    columns = list(report.get("columns") or [])
    redacted = list(report.get("redacted") or [])
    if not columns and not redacted:
        return "No personal data was found in the columns."
    masked = report.get("policy") == "mask"
    parts = []
    if columns:
        named = [f"'{item['column']}' ({item['title']})" for item in columns[:4]]
        if len(columns) > 4:
            named.append(f"{len(columns) - 4} more columns")
        names = named[0] if len(named) == 1 else ", ".join(named[:-1]) + " and " + named[-1]
        parts.append(f"Personal data in {names} " + (
            "was replaced with codes before the analysis" if masked else "was found and left as it is"))
    for item in redacted[:2]:
        parts.append(f"{item['cells']} entries of '{item['column']}' held "
                     + " or ".join(TITLES[kind] for kind in item["kinds"])
                     + (", cut out of the text" if masked else ""))
    return "; ".join(parts) + "."


def describe_risk(risk: Optional[Mapping[str, Any]]) -> str:
    if not risk or not risk.get("rows_below_k"):
        return ""
    labels = " + ".join(risk.get("labels") or risk["columns"])
    return (f"{risk['rows_below_k']} rows ({risk['share_below_k']:.1%}) share their {labels} with fewer than "
            f"{risk['threshold']} rows; together these columns can point to one person.")


def mask_preview(frame: pd.DataFrame, *, key: Optional[bytes] = None) -> pd.DataFrame:
    """The table with personal data replaced, whatever the policy: for anything that leaves the server."""
    return protect(frame, key=key, mode="mask")[0]


def masked_columns(report: Optional[Mapping[str, Any]]) -> Iterable[str]:
    return [item["column"] for item in (report or {}).get("columns") or []]
