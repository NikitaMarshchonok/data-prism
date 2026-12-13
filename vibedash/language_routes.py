"""The language switch: one link on every page, remembered in a cookie (see ``vibedash/i18n.py``)."""
import json
from urllib.parse import urlencode

from flask import g, redirect, request, url_for

from . import i18n, vibedash_bp

_YEAR = 365 * 24 * 3600


def _safe_next(value):
    """Only a path on this site: never another host (an open redirect)."""
    if isinstance(value, str) and value.startswith('/') and not value.startswith('//') and '\\' not in value:
        return value
    return url_for('vibedash.index')


def language_url(code):
    """Where the switch to ``code`` points: back to this page when it can be opened again (a GET)."""
    target = request.full_path.rstrip('?') if request.method == 'GET' else url_for('vibedash.index')
    return url_for('vibedash.set_language', code=code) + '?' + urlencode({'next': target})


vibedash_bp.record_once(lambda state: i18n.install(state.app))


def levels_for(dashboard):
    """The analysis's two-level report with its plain level in the language of the page."""
    from .two_level_report import report_in

    return report_in(dashboard or {}, i18n.language())


@vibedash_bp.app_context_processor
def _language_helpers():
    from .multi_table import describe_assembly

    return {'lang': i18n.language(), 'languages': i18n.LANGUAGES, 'language_url': language_url,
            'levels_for': levels_for, 'describe_assembly': describe_assembly}


@vibedash_bp.get('/language/<code>')
def set_language(code):
    response = redirect(_safe_next(request.args.get('next')))
    if code in i18n.LANGUAGES:
        response.set_cookie(i18n.COOKIE, code, max_age=_YEAR, samesite='Lax', httponly=True)
    return response


@vibedash_bp.after_app_request
def _remember_language(response):
    """``?lang=ru`` on any page is remembered, so a shared link opens in the language it was sent in."""
    if getattr(g, 'data_prism_language_changed', False):
        response.set_cookie(i18n.COOKIE, g.data_prism_language, max_age=_YEAR, samesite='Lax', httponly=True)
    response.headers.add('Vary', 'Accept-Language')
    response.headers.add('Vary', 'Cookie')
    return response


@vibedash_bp.after_request
def _translate_json_error(response):
    """Error messages in JSON answers (shown by the pages' scripts) in the language of the request."""
    if i18n.language() == i18n.DEFAULT or not response.is_json or response.direct_passthrough:
        return response
    data = response.get_json(silent=True)
    if isinstance(data, dict) and isinstance(data.get('error'), str):
        translated = i18n.gettext(data['error'])
        if translated != data['error']:
            data['error'] = translated
            response.set_data(json.dumps(data, ensure_ascii=False))
    return response
