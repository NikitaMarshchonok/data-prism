"""Read uploaded tables from any field and record exactly how they were read.

Spreadsheet exports differ by country and tool: Excel saves CSV in the
system code page (cp1251 in Russian, cp1255 in Hebrew, cp1252 in Western
locales) with ``;`` separators and decimal commas, "Unicode text" is
tab-separated UTF-16, and many people simply upload the workbook. A reader
that assumes UTF-8 and commas does not fail on such files; it silently returns
one column of mojibake. Every decision below is therefore detected from the
bytes, applied deterministically, and reported back so a person can check it.
"""

from __future__ import annotations

import csv
import io
import math
import re
import threading
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


SUPPORTED_EXTENSIONS = frozenset({".csv", ".tsv", ".txt", ".xlsx", ".xlsm", ".xls", ".parquet"})
SUPPORTED_ACCEPT = ",".join(sorted(SUPPORTED_EXTENSIONS))
SAMPLE_BYTES = 256 * 1024
DELIMITERS = (",", ";", "\t", "|")
HEADER_SCAN_ROWS = 30
NUMERIC_SHARE = 0.98

_ZIP_MAGIC = b"PK\x03\x04"
_OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_PARQUET_MAGIC = b"PAR1"

# Unigram letter frequencies (percent). Only the ranking matters: a decoding
# whose letters are typical for its own script scores higher than mojibake.
_RUSSIAN = (
    "о10.97 е8.45 а8.01 и7.35 н6.70 т6.26 с5.47 р4.73 в4.54 л4.40 к3.49 м3.21 "
    "д2.98 п2.81 у2.62 я2.01 ы1.90 ь1.74 г1.70 з1.65 б1.59 ч1.44 й1.21 х0.97 "
    "ж0.94 ш0.73 ю0.64 ц0.48 щ0.36 э0.32 ф0.26 ъ0.04 ё0.04"
)
_HEBREW = (
    "י11.06 ו10.38 ה8.68 ל7.15 א6.34 מ6.17 ר5.59 ת5.27 ב4.74 נ4.25 ש4.17 ע3.13 "
    "כ2.71 ם2.61 ד2.58 ח2.33 ק1.88 פ1.45 ן1.43 ס1.33 ג1.26 צ1.24 ט1.17 ז0.92 "
    "ך0.77 ף0.36 ץ0.32"
)
_LATIN = (
    "e12.0 a8.5 t7.8 o7.3 i7.1 n7.0 s6.6 r6.4 h4.2 l4.3 d3.9 c3.3 u3.4 m2.8 "
    "p2.3 f2.0 g2.1 w1.6 y1.6 b1.6 v1.2 k1.0 z0.6 j0.3 x0.3 q0.2 é0.6 ä0.25 "
    "ö0.2 ü0.25 ß0.1 è0.15 à0.15 ç0.06 ê0.05 ô0.03 â0.03 î0.02 û0.02 ñ0.06 "
    "á0.08 í0.06 ó0.08 ú0.03 å0.08 ø0.06 æ0.03 ë0.01 ï0.01"
)
_FLOOR_LOG_PROBABILITY = math.log(1e-5)
_CANDIDATE_ENCODINGS = ("cp1251", "cp1255", "cp1252")


def _model(table: str) -> Dict[str, float]:
    pairs = [(item[0], float(item[1:])) for item in table.split()]
    total = sum(weight for _, weight in pairs)
    return {letter: math.log(weight / total) for letter, weight in pairs}


_LETTER_MODELS = (_model(_RUSSIAN), _model(_HEBREW), _model(_LATIN))
_WORD = re.compile(r"[^\W\d_]+")


_CSV_FIELD_LIMIT_LOCK = threading.Lock()


class TableReadError(ValueError):
    """The upload is not a table this reader can interpret safely."""


@dataclass
class TableRead:
    frame: pd.DataFrame
    report: Dict[str, Any] = field(default_factory=dict)


Source = Union[str, Path, bytes, BinaryIO]


def is_supported_upload(filename: Optional[str]) -> bool:
    return bool(filename) and Path(str(filename)).suffix.lower() in SUPPORTED_EXTENSIONS


def read_table(
    source: Source,
    *,
    nrows: Optional[int] = None,
    max_columns: Optional[int] = None,
) -> TableRead:
    """Return the table and a report of format, encoding, delimiter and fixes."""
    data = _read_bytes(source)
    if not data.strip():
        raise TableReadError("The file is empty.")
    if data.startswith(_ZIP_MAGIC) or data.startswith(_OLE_MAGIC):
        result = _read_workbook(data, nrows=nrows)
    elif data.startswith(_PARQUET_MAGIC):
        result = _read_parquet(data, nrows=nrows)
    else:
        result = _read_delimited(data, nrows=nrows, max_columns=max_columns)
    frame = result.frame
    if max_columns is not None and frame.shape[1] > max_columns:
        raise TableReadError("The table exceeds the column limit.")
    frame.columns = [str(column).strip() for column in frame.columns]
    frame, totals = drop_total_rows(frame)
    if totals:
        result.report["dropped_total_rows"] = totals
    frame, compact = convert_compact_dates(frame)
    if compact:
        result.report["compact_dates"] = compact
    frame, decimal = convert_decimal_years(frame)
    if decimal:
        result.report["decimal_dates"] = decimal
    frame, quarters = convert_quarter_labels(frame)
    if quarters:
        result.report["quarter_dates"] = quarters
    frame, derived = derive_calendar_date(frame)
    result.frame = frame
    if derived:
        result.report["derived_date"] = derived
    result.report["rows"] = int(len(frame))
    result.report["columns"] = int(frame.shape[1])
    result.report["warnings"] = result.report.get("warnings", []) + _suspicious_read_warnings(frame)
    return result


def _read_bytes(source: Source) -> bytes:
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    if isinstance(source, (str, Path)):
        return Path(source).read_bytes()
    if hasattr(source, "seek"):
        source.seek(0)
    data = source.read()
    if isinstance(data, str):
        return data.encode("utf-8")
    return bytes(data)


# ---------------------------------------------------------------- text files


def detect_encoding(data: bytes) -> Tuple[str, str]:
    """Return ``(encoding, how)`` for delimited text."""
    if data.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig", "byte-order mark"
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16", "byte-order mark"
    sample = data[:SAMPLE_BYTES]
    if len(sample) >= 4:
        even_zero = sample[0::2].count(0) / max(1, len(sample[0::2]))
        odd_zero = sample[1::2].count(0) / max(1, len(sample[1::2]))
        if odd_zero > 0.3 and even_zero < 0.05:
            return "utf-16-le", "zero-byte pattern"
        if even_zero > 0.3 and odd_zero < 0.05:
            return "utf-16-be", "zero-byte pattern"
    try:
        data.decode("utf-8")
        return "utf-8", "valid UTF-8"
    except UnicodeDecodeError:
        pass
    best = max(_CANDIDATE_ENCODINGS, key=lambda encoding: _letter_score(sample, encoding))
    return best, "letter-frequency match"


def _script(character: str) -> int:
    code = ord(character)
    if 0x0400 <= code <= 0x04FF:
        return 0
    if 0x0590 <= code <= 0x05FF:
        return 1
    return 2


def _letter_score(sample: bytes, encoding: str) -> float:
    """Mean letter log-probability of the words that contain non-ASCII bytes.

    Each letter is scored by the model of its own script. A word that mixes
    scripts (``GrцЯe`` from German read as Cyrillic, for example) is what a
    wrong code page produces, so all of its letters get the floor value.
    """
    text = sample.decode(encoding, errors="replace")
    total, letters = 0.0, 0
    for word in _WORD.findall(text):
        if word.isascii():
            continue
        word = word.lower()
        scripts = {_script(character) for character in word}
        letters += len(word)
        if len(scripts) > 1:
            total += _FLOOR_LOG_PROBABILITY * len(word)
            continue
        model = _LETTER_MODELS[scripts.pop()]
        total += sum(model.get(character, _FLOOR_LOG_PROBABILITY) for character in word)
    return total / letters if letters else _FLOOR_LOG_PROBABILITY


def detect_delimiter(text: str) -> str:
    """Pick the delimiter that splits the first lines into the most consistent columns."""
    lines = [line for line in text.splitlines()[:60] if line.strip()]
    if len(lines) > 1:
        lines = lines[:-1]  # the sample may cut the last line
    best, best_score = ",", (0.0, 0)
    for delimiter in DELIMITERS:
        try:
            counts = [len(row) for row in csv.reader(lines, delimiter=delimiter)]
        except csv.Error:
            continue
        if not counts:
            continue
        mode, frequency = Counter(counts).most_common(1)[0]
        if mode < 2:
            continue
        score = (frequency / len(counts), mode)
        if score > best_score:
            best, best_score = delimiter, score
    return best


def first_record(data: bytes, encoding: str, delimiter: str) -> List[str]:
    """Parse the complete first CSV record, however wide its fields are.

    A fixed-size sample can cut a very wide header and hide columns from the
    column-limit check. ``csv.field_size_limit`` is process-global, so the
    enlarged limit is held under a lock and restored afterwards.
    """
    with _CSV_FIELD_LIMIT_LOCK:
        previous_limit = csv.field_size_limit()
        csv.field_size_limit(max(previous_limit, len(data)))
        try:
            text = io.TextIOWrapper(
                io.BytesIO(data), encoding=encoding, errors="replace", newline=""
            )
            return next(csv.reader(text, delimiter=delimiter), [])
        finally:
            csv.field_size_limit(previous_limit)


def _read_delimited(
    data: bytes, *, nrows: Optional[int], max_columns: Optional[int]
) -> TableRead:
    encoding, encoding_reason = detect_encoding(data)
    sample = data[:SAMPLE_BYTES].decode(encoding, errors="replace")
    delimiter = detect_delimiter(sample)
    header = [str(name).strip() for name in first_record(data, encoding, delimiter)]
    if max_columns is not None and len(header) > max_columns:
        raise TableReadError("The table exceeds the column limit.")
    options: Dict[str, Any] = {
        "sep": delimiter,
        "encoding": encoding,
        "encoding_errors": "replace",
    }
    if nrows is not None:
        options["nrows"] = nrows
    headerless = numeric_header(header)
    if headerless:
        options["header"] = None
        options["names"] = [f"Column {index + 1}" for index in range(len(header))]
    try:
        frame = pd.read_csv(io.BytesIO(data), **options)
    except (pd.errors.ParserError, csv.Error, UnicodeError) as error:
        raise TableReadError("The table rows could not be split into columns.") from error
    if len(header) == frame.shape[1] and len(set(header)) != len(header):
        # pandas renames duplicates to ``name.1``; keep the real names so the
        # readiness check can report the duplicate columns.
        frame.columns = header
    frame, converted, missing = read_numbers(frame, comma_delimited=delimiter == ",")
    warnings: List[str] = []
    if headerless:
        warnings.append(_HEADERLESS_WARNING)
    if "\ufffd" in sample:
        warnings.append(
            f"Some characters could not be decoded as {encoding}; text values may be damaged."
        )
    return TableRead(
        frame,
        {
            "format": "delimited text",
            "encoding": encoding,
            "encoding_detection": encoding_reason,
            "delimiter": _delimiter_name(delimiter),
            "number_formats": converted,
            "missing_markers": missing,
            "header_row": None if headerless else 1,
            "warnings": warnings,
        },
    )


_HEADERLESS_WARNING = (
    "The first row holds only numbers, so it was read as data, not as column names; "
    "columns were named Column 1, Column 2, …"
)


def numeric_header(header: List[Any]) -> bool:
    """A first row of numbers only is data: real headers name at least one column.

    A row of consecutive years (2019, 2020, 2021) is a typical wide-table
    header and is kept.
    """
    cells = [str(value).strip() for value in header]
    if len(cells) < 2 or any(not cell for cell in cells):
        return False
    numbers = []
    for cell in cells:
        text = cell.replace(",", ".", 1) if cell.count(",") == 1 and "." not in cell else cell
        try:
            number = float(text)
        except ValueError:
            return False
        if not math.isfinite(number):
            return False
        numbers.append(number)
    years = all(float(n).is_integer() and 1800 <= n <= 2100 for n in numbers)
    increasing = all(b > a for a, b in zip(numbers, numbers[1:]))
    return not (years and increasing)


def _delimiter_name(delimiter: str) -> str:
    return {",": "comma", ";": "semicolon", "\t": "tab", "|": "pipe"}[delimiter]


_DECIMAL_COMMA = re.compile(r"^[+-]?(\d{1,3}([ .\u00a0\u202f']\d{3})+|\d+)(,\d+)?$")
_THOUSANDS_COMMA = re.compile(r"^[+-]?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?$")


# Cell values that mean "no value" in exports (pandas already reads NA, N/A, null, NaN, None and #N/A).
MISSING_MARKERS = frozenset({
    "", "-", "--", "—", "–", "?", "??", ".", "..", "...", "na", "n/a", "n.a.", "nan", "null", "none", "nil",
    "unknown", "missing", "not available", "#n/a", "#na", "#value!", "#div/0!", "#ref!", "#num!", "#null!",
    "н/д", "нд", "нет данных", "неизвестно",
})
_CURRENCY = r"(?:[$€£¥₽₪₴₸₹]|usd|eur|gbp|rub|руб\.?|р\.|ils|nis)"
_UNIT_PREFIX = re.compile(rf"^(?P<sign>[+-]?)\s*{_CURRENCY}\s*", re.IGNORECASE)
_UNIT_SUFFIX = re.compile(rf"\s*(?:{_CURRENCY}|%)$", re.IGNORECASE)
_ACCOUNTING = re.compile(r"^\((?P<body>[^()]+)\)$")


def convert_text_numbers(
    frame: pd.DataFrame, *, comma_delimited: bool
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Convert text columns such as ``1 200,5`` or ``"1,200.5"`` to numbers (see ``read_numbers``)."""
    frame, converted, _ = read_numbers(frame, comma_delimited=comma_delimited)
    return frame, converted


def _strip_units(values: pd.Series) -> Tuple[pd.Series, List[str]]:
    """Remove currency signs, a trailing %, and accounting brackets for negatives: ``($1,200)`` -> ``-1,200``."""
    marks: List[str] = []
    accounting = values.str.match(_ACCOUNTING)
    if accounting.any():
        values = values.where(~accounting, "-" + values.str.replace(_ACCOUNTING, r"\g<body>", regex=True))
        marks.append("accounting negatives")
    prefixed = values.str.match(_UNIT_PREFIX)
    suffixed = values.str.contains(_UNIT_SUFFIX)
    if prefixed.mean() >= 0.5 or suffixed.mean() >= 0.5:
        percent = values.str.endswith("%")
        if percent.mean() >= 0.5:
            marks.append("percent sign")
        if (prefixed | (suffixed & ~percent)).mean() >= 0.5:
            marks.append("currency sign")
        values = values.str.replace(_UNIT_PREFIX, r"\g<sign>", regex=True).str.replace(_UNIT_SUFFIX, "", regex=True)
        values = values.str.replace(r"^([+-])\s+", r"\1", regex=True).str.strip()
    return values, marks


def read_numbers(
    frame: pd.DataFrame, *, comma_delimited: bool
) -> Tuple[pd.DataFrame, Dict[str, str], Dict[str, Dict[str, Any]]]:
    """Turn text columns that hold numbers into numbers, and say how.

    Handles ``1 200,5`` and ``"1,200.5"``, currency signs (``$1,234``, ``1 234 ₽``), a trailing ``%``
    (kept in percent units: ``12%`` -> 12), accounting negatives ``(1,200)``, and cells that mean "no
    value" (``-``, ``?``, ``Unknown``, a blank): those become missing and are counted, so a number
    column with a few dashes is no longer read as text.  A column is converted only when at least 98%
    of its other filled values fit one format.  ``1,234`` alone is ambiguous: in a comma-separated
    file the comma can only appear inside quotes, which is how US-style exports write thousands, so
    it is read as 1234 there and as 1.234 everywhere else.  Digits with leading zeros (postcodes,
    codes) stay text.

    Returns the frame, ``{column: format}`` and ``{column: {"markers": [...], "cells": n}}``.
    """
    converted: Dict[str, str] = {}
    missing: Dict[str, Dict[str, Any]] = {}
    for column in frame.columns:
        series = frame[column]
        if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            continue
        text = series.astype("string").str.strip()
        filled = text.dropna()
        if filled.empty:
            continue
        marker = filled.str.lower().isin(MISSING_MARKERS)
        values = filled[~marker]
        if len(values) < 2 or len(values) < marker.sum() or not values.str.contains(r"\d", regex=True).all():
            continue
        if values.str.fullmatch(r"0\d+").mean() > 0.05:
            continue  # codes with leading zeros
        values, marks = _strip_units(values)
        style = None
        if values.str.contains(",", regex=False).any():
            decimal = values.str.fullmatch(_DECIMAL_COMMA).mean() >= NUMERIC_SHARE
            thousands = values.str.fullmatch(_THOUSANDS_COMMA).mean() >= NUMERIC_SHARE
            if thousands and (comma_delimited or not decimal):
                style, cleaned = "thousands comma", values.str.replace(",", "", regex=False)
            elif decimal:
                style = "decimal comma"
                cleaned = values.str.replace(r"[ .\u00a0\u202f']", "", regex=True).str.replace(",", ".", regex=False)
        else:
            spaced = values.str.replace(r"(?<=\d)[\u00a0\u202f ](?=\d{3}\b)", "", regex=True)
            if pd.to_numeric(spaced, errors="coerce").notna().mean() >= NUMERIC_SHARE:
                style, cleaned = "plain", spaced
        if style is None:
            continue
        numbers = pd.to_numeric(cleaned, errors="coerce")
        if numbers.notna().mean() < NUMERIC_SHARE:
            continue
        result = pd.Series(np.nan, index=series.index, dtype="float64")
        result.loc[numbers.index] = numbers.astype("float64")
        frame[column] = result
        label = ", ".join(([] if style == "plain" else [style]) + marks)
        if label:
            converted[str(column)] = label
        unreadable = filled.loc[numbers.index[numbers.isna()]]
        if marker.any() or len(unreadable):
            found = filled[marker]
            missing[str(column)] = {
                "markers": sorted({value if value else "(blank)" for value in found.tolist()})[:5],
                "cells": int(marker.sum()),
                "unreadable": sorted(set(unreadable.tolist()))[:5],
                "unreadable_cells": int(len(unreadable)),
            }
    return frame, converted, missing


# ----------------------------------------------------------------- workbooks


def _read_workbook(data: bytes, *, nrows: Optional[int]) -> TableRead:
    engine = "openpyxl" if data.startswith(_ZIP_MAGIC) else "xlrd"
    try:
        sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, header=None, engine=engine)
    except Exception as error:  # corrupt or password-protected workbooks
        raise TableReadError("The workbook could not be opened.") from error
    filled = {
        name: sheet.dropna(how="all").dropna(axis=1, how="all")
        for name, sheet in sheets.items()
    }
    filled = {name: sheet for name, sheet in filled.items() if not sheet.empty}
    if not filled:
        raise TableReadError("The workbook does not contain any filled cells.")
    sheet_name = max(filled, key=lambda name: filled[name].size)
    raw = filled[sheet_name]
    header_row = _header_row(raw)
    sheet_header_row = int(raw.index[header_row]) + 1
    first = raw.iloc[header_row].tolist()
    headerless = numeric_header(["" if isinstance(value, float) and math.isnan(value) else value for value in first])
    if headerless:
        header = [f"Column {index + 1}" for index in range(len(first))]
        frame = raw.iloc[header_row:].reset_index(drop=True)
    else:
        header = [
            value if not (isinstance(value, float) and math.isnan(value)) else f"column_{index + 1}"
            for index, value in enumerate(first)
        ]
        frame = raw.iloc[header_row + 1:].reset_index(drop=True)
    frame.columns = header
    if nrows is not None:
        frame = frame.head(nrows)
    frame = frame.infer_objects()
    frame, converted, missing = read_numbers(frame, comma_delimited=False)
    warnings = []
    others = [name for name in sheets if name != sheet_name]
    if others:
        warnings.append(
            f"The workbook has {len(sheets)} sheets; the largest one, “{sheet_name}”, was analysed. "
            f"Other sheets: {', '.join(map(str, others[:5]))}{'…' if len(others) > 5 else ''}."
        )
    if headerless:
        warnings.append(_HEADERLESS_WARNING)
    elif sheet_header_row > 1:
        warnings.append(
            f"Column names were taken from row {sheet_header_row}; "
            f"the {sheet_header_row - 1} row(s) above it were treated as titles."
        )
    return TableRead(
        frame,
        {
            "format": "Excel workbook",
            "sheet": str(sheet_name),
            "sheet_count": len(sheets),
            "header_row": None if headerless else sheet_header_row,
            "number_formats": converted,
            "missing_markers": missing,
            "warnings": warnings,
        },
    )


def _header_row(raw: pd.DataFrame) -> int:
    """First row that is as wide as the table body: titles above it are skipped."""
    counts = raw.notna().sum(axis=1).to_numpy()
    width = int(np.median(counts[: max(HEADER_SCAN_ROWS * 3, 1)]))
    for index in range(min(HEADER_SCAN_ROWS, len(raw))):
        if counts[index] >= max(2, width) or (width < 2 and counts[index] >= 1):
            return index
    return 0


# ------------------------------------------------------------------- parquet


def _read_parquet(data: bytes, *, nrows: Optional[int]) -> TableRead:
    try:
        frame = pd.read_parquet(io.BytesIO(data))
    except Exception as error:
        raise TableReadError("The Parquet file could not be read.") from error
    if nrows is not None:
        frame = frame.head(nrows)
    return TableRead(frame, {"format": "Parquet", "warnings": []})


# -------------------------------------------------------- calendar columns

_MONTH_PREFIXES = {
    **{name: number for number, name in enumerate(
        ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), start=1)},
    **{name: number for number, name in enumerate(
        ("янв", "фев", "мар", "апр", "ма", "июн", "июл", "авг", "сен", "окт", "ноя", "дек"), start=1)},
}
_DATE_PART_TERMS = {
    "year": {"year", "yr", "год"},
    "month": {"month", "mnth", "месяц"},
    "day": {"day", "dayofmonth", "день", "число"},
}


def _name_terms(column: Any) -> set:
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(column))
    return {token for token in re.split(r"[^a-zA-Z0-9а-яА-ЯёЁ]+", name.lower()) if token}


def _month_numbers(series: pd.Series) -> Optional[pd.Series]:
    """Months 1-12 or English/Russian month names (full or short) as numbers."""
    values = series.dropna()
    if values.empty:
        return None
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.notna().all():
        if ((numeric % 1) == 0).all() and numeric.between(1, 12).all():
            return pd.to_numeric(series, errors="coerce")
        return None
    text = series.astype("string").str.strip().str.lower()

    def month(value: Any) -> Any:
        if value is pd.NA or not value:
            return np.nan
        if value.startswith(("май", "мая")):
            return 5
        key = value[:3] if not value.startswith("ма") or value.startswith("мар") else value[:2]
        return _MONTH_PREFIXES.get(key, np.nan)

    numbers = text.map(month).astype("float64")
    if numbers[series.notna()].notna().mean() < NUMERIC_SHARE:
        return None
    return numbers


def _holds_dates(series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
        return False
    sample = series.dropna().astype(str).head(50)
    if sample.empty or not sample.str.contains(r"\d", regex=True).all():
        return False
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(sample, errors="coerce")
    return bool(parsed.notna().mean() >= 0.9 and parsed.dropna().dt.year.between(1800, 2100).all())


def derive_calendar_date(frame: pd.DataFrame) -> Tuple[pd.DataFrame, Optional[Dict[str, Any]]]:
    """Build one date column when the date is split into year, month (and day) columns.

    Statistics offices and trackers often store ``year`` and ``month``
    separately.  Without a joined date the year is the only time axis, the
    history looks twelve times shorter than it is, and the monthly season is
    invisible.  The source columns are kept; the new column is reported.
    """
    if frame.empty or frame.shape[1] < 2:
        return frame, None
    for column in frame.columns:
        if _holds_dates(frame[column]):
            return frame, None
    parts: Dict[str, Any] = {}
    for column in frame.columns:
        terms = _name_terms(column)
        for part, words in _DATE_PART_TERMS.items():
            if part not in parts and terms & words and len(terms) <= 2:
                parts[part] = column
                break
    if "year" not in parts or "month" not in parts:
        return frame, None
    years = pd.to_numeric(frame[parts["year"]], errors="coerce")
    filled = years.dropna()
    if filled.empty or not ((filled % 1) == 0).all() or not filled.between(1800, 2100).all():
        return frame, None
    months = _month_numbers(frame[parts["month"]])
    if months is None:
        return frame, None
    days = pd.Series(1.0, index=frame.index)
    used = ["year", "month"]
    if "day" in parts:
        candidate = pd.to_numeric(frame[parts["day"]], errors="coerce")
        present = candidate.dropna()
        if not present.empty and ((present % 1) == 0).all() and present.between(1, 31).all():
            days = candidate
            used.append("day")
    pieces = pd.DataFrame({"year": years, "month": months, "day": days})
    complete = pieces.notna().all(axis=1)
    dates = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
    if complete.any():
        dates[complete] = pd.to_datetime(pieces[complete].astype("int64"), errors="coerce")
    if dates.notna().mean() < 0.95 or dates.nunique() < 3:
        return frame, None
    name = "Date"
    while name in frame.columns:
        name = f"{name} (built)"
    position = list(frame.columns).index(parts["year"])
    frame = frame.copy()
    frame.insert(position, name, dates)
    return frame, {"column": name, "from": [str(parts[part]) for part in used]}


# ------------------------------------------------------- totals and dates

_TOTAL_LABEL = re.compile(r"^\s*(?:grand\s+)?(?:total|totals|sum|subtotal|итого|всего|сумма|итог|סה\"?כ)\s*:?\s*$",
                          re.IGNORECASE)
TOTAL_SCAN_ROWS = 3


def drop_total_rows(frame: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Remove "Total" / "Итого" rows at the bottom of an exported report.

    A totals row counted as one more record doubles every sum and distorts every mean.  A row is
    dropped only when it is among the last three, a text cell says total, and its number in at least
    one column equals the sum of the rows above (within 0.5%), or its other text cells are empty.
    """
    if len(frame) < 4:
        return frame, []
    numbers = [column for column in frame.columns if pd.api.types.is_numeric_dtype(frame[column])
               and not pd.api.types.is_bool_dtype(frame[column])]
    texts = [column for column in frame.columns if column not in numbers]
    if not numbers or not texts:
        return frame, []
    dropped: List[Dict[str, Any]] = []
    for position in range(len(frame) - 1, max(-1, len(frame) - 1 - TOTAL_SCAN_ROWS), -1):
        row = frame.iloc[position]
        labels = [column for column in texts if isinstance(row[column], str) and _TOTAL_LABEL.match(row[column])]
        if not labels:
            continue
        above = frame.iloc[:position]
        sums = [column for column in numbers if pd.notna(row[column]) and above[column].notna().any()
                and math.isclose(float(row[column]), float(above[column].sum()), rel_tol=0.005, abs_tol=1e-9)]
        others_empty = all(pd.isna(row[column]) or not str(row[column]).strip()
                           for column in texts if column not in labels)
        if sums or others_empty:
            dropped.append({"row": int(position) + 2, "label": str(row[labels[0]]).strip()[:40],
                            "matches_sum_of": [str(column) for column in sums[:5]]})
    if not dropped:
        return frame, []
    keep = np.ones(len(frame), dtype=bool)
    for item in dropped:
        keep[item["row"] - 2] = False
    return frame.loc[keep].reset_index(drop=True), dropped


def convert_compact_dates(frame: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Read whole numbers such as 20250131 as dates in a column whose name says date.

    Databases and banking exports often store dates as YYYYMMDD numbers; read as numbers they become a
    meaningless measure in the tens of millions.  Every value must be a valid calendar date from 1800
    to 2100, so an ordinary eight-digit id is never touched.
    """
    converted: List[str] = []
    for column in frame.columns:
        series = frame[column]
        terms = _name_terms(column)
        if not terms & {"date", "dt", "day", "дата", "period", "период", "yyyymmdd"}:
            continue
        numbers = pd.to_numeric(series, errors="coerce") if not pd.api.types.is_bool_dtype(series) else None
        if numbers is None or numbers.notna().sum() < 2 or numbers.notna().mean() < 0.95:
            continue
        filled = numbers.dropna()
        if not ((filled % 1) == 0).all() or not filled.between(18000101, 21001231).all():
            continue
        dates = pd.to_datetime(numbers.astype("Int64").astype("string"), format="%Y%m%d", errors="coerce")
        if dates[numbers.notna()].isna().any():
            continue
        frame = frame.copy()
        frame[column] = dates
        converted.append(str(column))
    return frame, converted


def convert_decimal_years(frame: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Read decimal years such as 1920.083 (R's time series exported to CSV) as monthly or quarterly dates.

    ``write.csv`` of an R ``ts`` gives a ``time`` column of year + (month - 1) / 12.  Read as numbers it
    is a measure, and the table has no time axis.  The column's name must say time, its values must lie
    from 1000 to 2200, some must have a fraction, and every fraction must be a whole number of months
    (or quarters), so ordinary decimals are never touched.
    """
    converted: List[str] = []
    for column in frame.columns:
        if not _name_terms(column) & {"time", "year", "date", "period", "t", "время", "год", "период"}:
            continue
        series = frame[column]
        if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
            continue
        filled = pd.to_numeric(series, errors="coerce").dropna()
        if len(filled) < 4 or len(filled) < 0.95 * len(series) or not filled.between(1000, 2200).all():
            continue
        fraction = filled - np.floor(filled)
        if not (fraction > 1e-6).any():
            continue
        for steps, months in ((12, 1), (4, 3)):
            position = fraction * steps
            if (np.abs(position - np.round(position)) <= 1e-3 * steps).all():
                break
        else:
            continue
        years = np.floor(filled).astype(int)
        month = (np.round(fraction * steps).astype(int) % steps) * months + 1
        dates = pd.to_datetime({"year": years, "month": month, "day": 1}, errors="coerce")
        if dates.isna().any():
            continue
        frame = frame.copy()
        frame[column] = dates.reindex(series.index)
        converted.append(str(column))
    return frame, converted


_QUARTER_LABELS = (
    re.compile(r"^\s*q\s*([1-4])\s*[-/ ']?\s*(\d{4})\s*$", re.IGNORECASE),           # Q4 2010, Q42010
    re.compile(r"^\s*(\d{4})\s*[-/ ]?\s*q\s*([1-4])\s*$", re.IGNORECASE),           # 2010Q4, 2010-Q4
    re.compile(r"^\s*([1-4])\s*(?:кв\.?|квартал)\s*(\d{4})(?:\s*г\.?)?\s*$", re.IGNORECASE),  # 4 кв. 2010
)


def _quarter_start(text: str) -> Optional[pd.Timestamp]:
    for index, pattern in enumerate(_QUARTER_LABELS):
        match = pattern.match(text)
        if match:
            year, quarter = (int(match[1]), int(match[2])) if index == 1 else (int(match[2]), int(match[1]))
            if 1000 <= year <= 2200:
                return pd.Timestamp(year=year, month=3 * quarter - 2, day=1)
    return None


def convert_quarter_labels(frame: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Read quarter labels such as Q42010, Q4 2010, 2010-Q4 or «4 кв. 2010» as the quarter's first day.

    Spreadsheets and statistics offices write quarters this way; read as text the table has no time
    axis.  Every filled cell (at least four) must be such a label, so ordinary codes are never touched.
    """
    converted: List[str] = []
    for position, column in enumerate(frame.columns):  # by position: repeated header names stay apart
        series = frame.iloc[:, position]
        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
            continue
        filled = series.dropna().astype(str)
        if len(filled) < 4:
            continue
        dates = filled.map(_quarter_start)
        if dates.isna().any():
            continue
        frame = frame.copy()
        frame.isetitem(position, pd.to_datetime(dates.reindex(series.index)))
        converted.append(str(column))
    return frame, converted


# ------------------------------------------------------------------ checks


# Text decoded with the wrong code page: UTF-8 read as cp1252 ("Ã©"), or
# Cyrillic read as Latin-1 ("Äàòà"): whole words of accented Latin letters,
# which no Western language writes without a plain ASCII letter.
_MOJIBAKE = re.compile(r"Ã.|Â[\u00a0-\u00bf]|\ufffd|\b[\u00c0-\u00ff]{3,}\b")


def _suspicious_read_warnings(frame: pd.DataFrame) -> List[str]:
    warnings = []
    header = " ".join(map(str, frame.columns))
    if frame.shape[1] == 1 and any(mark in header for mark in DELIMITERS):
        warnings.append(
            "Only one column was found, but its name contains separator characters; "
            "check that the file is a table with one header row."
        )
    if _MOJIBAKE.search(header):
        warnings.append("Column names contain garbled characters; the text encoding may be wrong.")
    unnamed = sum(1 for column in frame.columns if str(column).startswith("Unnamed:"))
    if unnamed:
        warnings.append(f"{unnamed} column(s) have no name in the header row.")
    return warnings


def describe_read(report: Dict[str, Any]) -> str:
    """One plain sentence on how the file was interpreted."""
    kind = report.get("format")
    if kind == "Excel workbook":
        names = (
            "without a header row" if report.get("header_row") is None
            else f"column names from row {report.get('header_row')}"
        )
        text = f"Read as an Excel workbook, sheet “{report.get('sheet')}”, {names}."
    elif kind == "Parquet":
        text = "Read as a Parquet file."
    else:
        text = (
            f"Read as {report.get('delimiter')}-separated text in {report.get('encoding')} "
            f"({report.get('encoding_detection')})."
        )
        if "header_row" in report and report.get("header_row") is None:
            text += " The first row holds data, so columns were named Column 1, Column 2, …"
    formats = report.get("number_formats") or {}
    for style in ("decimal comma", "thousands comma"):
        columns = [name for name, value in formats.items() if value == style]
        if columns:
            noun = "decimal commas" if style == "decimal comma" else "thousands separators"
            text += f" Numbers with {noun} were converted in {len(columns)} column(s): {', '.join(columns[:5])}."
    marked = report.get("missing_markers") or {}
    if marked:
        cells = sum(int(item.get("cells") or 0) for item in marked.values())
        markers = sorted({marker for item in marked.values() for marker in item.get("markers") or []})
        if cells:
            text += (f" {cells} cell(s) such as {', '.join(f'“{marker}”' for marker in markers[:4])} in "
                     f"{len(marked)} number column(s) were read as missing values.")
        unreadable = {name: item for name, item in marked.items() if item.get("unreadable_cells")}
        for name, item in list(unreadable.items())[:3]:
            text += (f" In “{name}”, {item['unreadable_cells']} value(s) that are not numbers "
                     f"({', '.join(item['unreadable'][:3])}) were left empty.")
    units = [name for name, value in formats.items() if "currency" in value or "percent" in value]
    if units:
        text += f" Currency or percent signs were removed in: {', '.join(units[:5])}."
    totals = report.get("dropped_total_rows") or []
    for item in totals[:2]:
        text += f" Row {item['row']} (“{item['label']}”) is a totals row and was left out."
    compact = report.get("compact_dates") or []
    if compact:
        text += f" Numbers such as 20250131 were read as dates in: {', '.join(compact[:5])}."
    derived = report.get("derived_date")
    if derived:
        text += f" A “{derived['column']}” column was built from {' + '.join(derived['from'])}."
    return text
