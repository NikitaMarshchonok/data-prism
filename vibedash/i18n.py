"""The interface in English or Russian: which language a request gets, and the translated texts.

* **The key is the English text itself** (as with gettext): a page written in English stays readable
  when a translation is missing, and a reviewer sees both versions side by side in
  ``vibedash/translations/ru.json``.  Placeholders use ``{name}``: ``_('{count} rows', count=n)``.
* **Russian plurals have three forms** (1 строка, 2 строки, 5 строк): :func:`plural`; the catalog
  holds a list of the three forms under the English plural.
* **Which language**: ``?lang=ru`` (remembered in the ``dp_lang`` cookie for a year), then the cookie,
  then the browser's ``Accept-Language``, then English.
* **Completeness is a test**: every text marked for translation in the templates and in the Python
  code has a Russian version with the same placeholders (``tests/test_i18n.py``).

Only the interface is translated here.  Analysis results are built from the result contract and are
translated by their own renderer, with the same checks in both languages.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

LANGUAGES = {"en": "English", "ru": "Русский"}
DEFAULT = "en"
COOKIE = "dp_lang"
_DIRECTORY = Path(__file__).resolve().parent / "translations"
_PLACEHOLDER = re.compile(r"\{([a-z_][a-z0-9_]*)\}")


@lru_cache(maxsize=None)
def catalog(language: str) -> Mapping[str, str]:
    """The translations of one language, keyed by the English text."""
    if language == DEFAULT or language not in LANGUAGES:
        return {}
    path = _DIRECTORY / f"{language}.json"
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    return {key: value for key, value in data.items() if not key.startswith("//") and value}


def placeholders(text: str) -> frozenset:
    return frozenset(_PLACEHOLDER.findall(text))


def _from_header(header: str) -> Optional[str]:
    """The best supported language from an Accept-Language header (quality values respected)."""
    choices = []
    for index, part in enumerate((header or "").split(",")):
        piece = part.strip()
        if not piece:
            continue
        tag, _, params = piece.partition(";")
        quality = 1.0
        match = re.search(r"q=([0-9.]+)", params)
        if match:
            try:
                quality = float(match.group(1))
            except ValueError:
                quality = 0.0
        code = tag.strip().lower().split("-")[0]
        if code in LANGUAGES and quality > 0:
            choices.append((-quality, index, code))
    return min(choices)[2] if choices else None


def language() -> str:
    """The language of the current request ('en' outside a request)."""
    try:
        from flask import g, has_request_context, request
    except ImportError:  # pragma: no cover - Flask is a dependency of the web app only
        return DEFAULT
    if not has_request_context():
        return DEFAULT
    chosen = getattr(g, "data_prism_language", None)
    if chosen:
        return chosen
    requested = (request.args.get("lang") or "").lower()
    if requested in LANGUAGES:
        chosen = requested
        g.data_prism_language_changed = requested != request.cookies.get(COOKIE)
    elif request.cookies.get(COOKIE) in LANGUAGES:
        chosen = request.cookies[COOKIE]
    else:
        chosen = _from_header(request.headers.get("Accept-Language", "")) or DEFAULT
    g.data_prism_language = chosen
    return chosen


def translate(text: str, language_code: Optional[str] = None, **values: Any) -> str:
    """``text`` in the language of the request, with ``{placeholders}`` filled in."""
    translated = catalog(language_code or language()).get(text, text)
    if not isinstance(translated, str):
        translated = text
    if values:
        try:
            return translated.format(**values)
        except (KeyError, IndexError, ValueError):
            return text.format(**values)
    return translated


def gettext(text: str, **values: Any) -> str:
    return translate(text, None, **values)


_ = gettext


def N_(text: str) -> str:
    """Marks a text kept in a table (an error message by code) for the catalog; ``_`` translates it when shown."""
    return text


def _russian_form(count: int) -> int:
    number = abs(int(count))
    if number % 10 == 1 and number % 100 != 11:
        return 0  # 1, 21, 101: строка
    if 2 <= number % 10 <= 4 and not 12 <= number % 100 <= 14:
        return 1  # 2-4, 22-24: строки
    return 2      # 0, 5-20, 25-30: строк


def plural(count: int, one: str, many: str, **values: Any) -> str:
    """``one`` or ``many`` in English; in Russian the catalog holds three forms under the ``many`` key."""
    code = language()
    forms = catalog(code).get(many)
    if isinstance(forms, list) and len(forms) == 3:
        text = forms[_russian_form(count)]
    else:
        text = one if abs(int(count)) == 1 else many
    try:
        return text.format(count=count, **values)
    except (KeyError, IndexError, ValueError):
        return (one if abs(int(count)) == 1 else many).format(count=count, **values)


def install(app) -> None:
    """Make ``_`` and ``plural`` available to every template of ``app`` (English outside a request)."""
    app.jinja_env.globals.update({"_": gettext, "plural": plural, "script_text": script_text})


_SCRIPT_CALL = re.compile(r"""\bt\('((?:[^'\\]|\\.)*)'""")


def script_keys(source: str) -> frozenset:
    """The texts a page's script passes to ``t('...')``."""
    return frozenset(match.replace("\\'", "'") for match in _SCRIPT_CALL.findall(source))


@lru_cache(maxsize=None)
def _template_script_keys(path: str) -> frozenset:
    return script_keys(Path(path).read_text(encoding="utf-8"))


def script_text(template: str, folder: Optional[Path] = None) -> Dict[str, str]:
    """Translations for the ``t('...')`` calls of one template's script; empty in English."""
    code = language()
    if code == DEFAULT:
        return {}
    base = folder or Path(__file__).resolve().parents[1] / "templates"
    translations = catalog(code)
    return {key: translations[key] for key in _template_script_keys(str(base / template))
            if isinstance(translations.get(key), str)}
