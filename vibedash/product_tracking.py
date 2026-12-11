"""Product analytics on the web: which steps a browser reached, the opt-out and experiment variants.

Nothing here touches the analysis code.  One ``after_request`` hook looks at which page answered
and how (``RULES``: endpoint + status -> event), so the routes stay as they are and the list of
what is counted is in one place that a reviewer can read.

Not counted: when the operator turned it off (``DATA_PRISM_PRODUCT_ANALYTICS=off``), when the
browser opted out (a cookie set from the privacy page), when it sends Global Privacy Control or Do
Not Track, and when the user agent is a bot or a script.  The store and the report are in
``src.product_analytics``; experiments in ``src.product_experiments``.
"""
from __future__ import annotations

import os
import re
import secrets
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from flask import current_app, flash, g, jsonify, make_response, redirect, request, url_for

from src.product_analytics import ProductAnalytics, funnel_report, visitor_token
from src.product_experiments import EXPERIMENTS, active_experiments, analyze, assign

from . import vibedash_bp
from .routes import _auth_csrf_token, _current_account, _valid_auth_csrf_token

VISITOR_COOKIE = 'dp_visitor'
OPT_OUT_COOKIE = 'dp_analytics'
COOKIE_DAYS = 90
_BOT = re.compile(r'bot|crawl|spider|slurp|preview|headless|lighthouse|curl|wget|python-|httpx|go-http|java/|'
                  r'okhttp|uptime|monitor|pingdom|scan', re.IGNORECASE)
_ID = re.compile(r'[0-9a-f]{32}')

Event = Tuple[str, Optional[str]]


def settings_from_environment() -> Dict[str, object]:
    """``enabled`` (on unless set to off/0/false/no) and the experiments named in DATA_PRISM_EXPERIMENTS."""
    raw = os.getenv('DATA_PRISM_PRODUCT_ANALYTICS', 'on').strip().lower()
    return {'enabled': raw not in {'0', 'off', 'false', 'no'},
            'experiments': active_experiments(os.getenv('DATA_PRISM_EXPERIMENTS', ''))}


def _settings() -> Dict[str, object]:
    return current_app.config.get('DATA_PRISM_PRODUCT_ANALYTICS') or {'enabled': False, 'experiments': ()}


def store() -> Optional[ProductAnalytics]:
    path = current_app.config.get('DATA_PRISM_PRODUCT_ANALYTICS_PATH')
    if not path:
        return None
    application = current_app._get_current_object()
    current = application.extensions.get('data_prism_product_analytics')
    if current is None or str(current.path) != str(path):
        current = ProductAnalytics(path)
        application.extensions['data_prism_product_analytics'] = current
    return current


def browser_signals() -> Dict[str, bool]:
    return {
        'opted_out': request.cookies.get(OPT_OUT_COOKIE) == 'off',
        'global_privacy_control': request.headers.get('Sec-GPC', '').strip() == '1',
        'do_not_track': request.headers.get('DNT', '').strip() == '1',
        'automated': bool(_BOT.search(request.headers.get('User-Agent', ''))) or not request.headers.get('User-Agent'),
    }


def recording() -> bool:
    """True when this request may be counted."""
    if not _settings().get('enabled') or store() is None:
        return False
    return not any(browser_signals().values())


def _visitor(create: bool) -> Optional[str]:
    """The browser's pseudonym; a new random id is issued (and set on the response) when ``create``."""
    raw = request.cookies.get(VISITOR_COOKIE, '')
    if not _ID.fullmatch(raw or ''):
        raw = getattr(g, 'data_prism_new_visitor', None)
        if raw is None:
            if not create:
                return None
            raw = secrets.token_hex(16)
            g.data_prism_new_visitor = raw
    return visitor_token(raw, current_app.secret_key)


def _record(events: Iterable[Event]) -> None:
    target = store()
    visitor = _visitor(create=True)
    for event, label in events:
        target.record(visitor, event, label=label)


def variant(name: str) -> Optional[str]:
    """The variant of an active experiment for this browser, recording the exposure; None when off."""
    experiment = EXPERIMENTS.get(name)
    if experiment is None or name not in _settings().get('experiments', ()):
        return None
    if not recording():
        return experiment.variants[0]  # not counted: everyone outside the test sees the control
    visitor = _visitor(create=True)
    chosen = assign(experiment, visitor)
    try:
        store().expose(visitor, name, chosen)
    except Exception:
        current_app.logger.warning('Experiment exposure not recorded', extra={'event': 'product_exposure_failed'})
    return chosen


# ---------------------------------------------------------------------- which response is which step

def _json(response) -> dict:
    try:
        value = response.get_json(silent=True)
    except Exception:
        return {}
    return value if isinstance(value, dict) else {}


def _readiness(response) -> List[Event]:
    if response.status_code == 200:
        allowed = (_json(response).get('readiness') or {}).get('analysis_allowed')
        return [('data_checked' if allowed else 'upload_rejected', None)]
    if response.status_code in (400, 422):
        return [('upload_rejected', None)]
    return []


def _source() -> str:
    return 'demo' if request.form.get('demo_dataset', '').strip() else 'upload'


def _job_created(response) -> List[Event]:
    if response.status_code == 202:
        return [('analysis_started', _source())]
    if response.status_code == 402:
        return [('limit_reached', None)]
    return []


def _preview(response) -> List[Event]:
    if response.status_code == 200:  # the dashboard was rendered in the same request
        return [('analysis_started', _source()), ('result_ready', None)]
    if response.status_code in (301, 302, 303) and response.location and 'pricing' in response.location:
        return [('limit_reached', None)]
    return []


def _job_status(response) -> List[Event]:
    return [('analysis_failed', None)] if response.status_code == 200 and _json(response).get('status') == 'failed' else []


def _ok(event: str, label: Optional[str] = None) -> Callable:
    return lambda response: [(event, label)] if response.status_code == 200 else []


def _below_400(event: str, label: Optional[str] = None) -> Callable:
    return lambda response: [(event, label)] if response.status_code < 400 else []


def _redirect(event: str) -> Callable:
    return lambda response: [(event, None)] if response.status_code in (302, 303) else []


#: (endpoint, method) -> what the response means.  Everything counted is in this table.
RULES: Dict[Tuple[str, str], Callable] = {
    ('vibedash.index', 'GET'): _ok('landing_viewed'),
    ('vibedash.dataset_readiness', 'POST'): _readiness,
    ('vibedash.create_analysis_job', 'POST'): _job_created,
    ('vibedash.create_period_comparison_job', 'POST'): _job_created,
    ('vibedash.preview', 'POST'): _preview,
    ('vibedash.analysis_job_status', 'GET'): _job_status,
    ('vibedash.analysis_job_result', 'GET'): _ok('result_ready'),
    ('vibedash.audit_report', 'GET'): _ok('result_used', 'report'),
    ('vibedash.analysis_job_comparison_report', 'GET'): _ok('result_used', 'report'),
    ('vibedash.export', 'GET'): _ok('result_used', 'export'),
    ('vibedash.create_decision_case', 'POST'): _below_400('result_used', 'decision'),
    ('vibedash.register', 'POST'): _redirect('account_created'),
    ('vibedash.pricing', 'GET'): _ok('pricing_viewed'),
    ('vibedash.billing_checkout', 'POST'): lambda response: (
        [('checkout_started', (request.view_args or {}).get('plan'))] if response.status_code == 303 else []),
}
#: Pages where a signed-in account whose paid plan just became active is counted once (plan_started).
_PLAN_PAGES = {'vibedash.index', 'vibedash.account_settings', 'vibedash.pricing'}


def _plan_started() -> List[Event]:
    if request.endpoint not in _PLAN_PAGES or request.cookies.get('dp_plan_seen'):
        return []
    account = _current_account()
    if account is None:
        return []
    from .billing_routes import _account_billing_view

    view = _account_billing_view(account)
    allowance = view.get('allowance') or {}
    if view.get('subscription_active') and allowance.get('plan') in {'pro', 'team'}:
        g.data_prism_plan_seen = allowance['plan']
        return [('plan_started', allowance['plan'])]
    return []


@vibedash_bp.after_request
def _count_step(response):
    try:
        if (request.endpoint == 'vibedash.account_delete' and response.status_code in (302, 303)
                and (response.location or '').rstrip('/').endswith(url_for('vibedash.index').rstrip('/'))):
            _forget(response)  # the account is gone: so is its browser's product history
            return response
        rule = RULES.get((request.endpoint, request.method))
        if recording():
            events = (rule(response) if rule else []) + _plan_started()
            if events:
                _record(events)
    except Exception:
        # Counting must never break a page.
        current_app.logger.warning('Product analytics event not recorded', extra={'event': 'product_event_failed'})
    _set_cookies(response)
    return response


def _cookie_options() -> dict:
    return {'max_age': COOKIE_DAYS * 24 * 3600, 'httponly': True, 'samesite': 'Lax',
            'secure': bool(current_app.config.get('SESSION_COOKIE_SECURE'))}


def _set_cookies(response) -> None:
    new = getattr(g, 'data_prism_new_visitor', None)
    if new:
        response.set_cookie(VISITOR_COOKIE, new, **_cookie_options())
    plan = getattr(g, 'data_prism_plan_seen', None)
    if plan:
        response.set_cookie('dp_plan_seen', plan, **_cookie_options())


def _forget(response) -> int:
    removed = 0
    visitor = _visitor(create=False)
    target = store()
    if visitor and target is not None:
        removed = target.forget(visitor)
    response.delete_cookie(VISITOR_COOKIE)
    response.delete_cookie('dp_plan_seen')
    return removed


# ---------------------------------------------------------------------- pages

@vibedash_bp.app_context_processor
def _template_helpers():
    return {'product_variant': variant, 'product_analytics_status': status}


def status() -> Dict[str, object]:
    """What the privacy page shows about this browser."""
    signals = browser_signals()
    return {'enabled': bool(_settings().get('enabled')), 'recording': recording(), **signals,
            'csrf_token': _auth_csrf_token()}


@vibedash_bp.post('/analytics/opt-out')
def analytics_opt_out():
    """Stop counting this browser and delete what was counted for it."""
    if not _valid_auth_csrf_token(request.form.get('csrf_token')):
        flash('This form has expired. Please try again.', 'error')
        return redirect(url_for('vibedash.privacy_policy'))
    response = redirect(url_for('vibedash.privacy_policy'))
    _forget(response)
    response.set_cookie(OPT_OUT_COOKIE, 'off', **{**_cookie_options(), 'max_age': 365 * 24 * 3600})
    flash('Product analytics is off for this browser, and what was counted for it is deleted.', 'success')
    return response


@vibedash_bp.post('/analytics/opt-in')
def analytics_opt_in():
    if not _valid_auth_csrf_token(request.form.get('csrf_token')):
        flash('This form has expired. Please try again.', 'error')
        return redirect(url_for('vibedash.privacy_policy'))
    response = redirect(url_for('vibedash.privacy_policy'))
    response.delete_cookie(OPT_OUT_COOKIE)
    flash('Product analytics is on again for this browser.', 'success')
    return response


def _authorized() -> Optional[tuple]:
    expected = current_app.config.get('DATA_PRISM_API_KEY')
    if not isinstance(expected, str) or len(expected) < 32:
        return jsonify({'error': 'The product report is disabled until DATA_PRISM_API_KEY (32+ characters) is set.'}), 503
    header = request.headers.get('Authorization', '')
    provided = header[7:].strip() if header.lower().startswith('bearer ') else request.headers.get('X-API-Key', '')
    if not provided or not secrets.compare_digest(provided, expected):
        return jsonify({'error': 'A valid monitoring key is required.'}), 401
    return None


@vibedash_bp.get('/product-report')
def product_report():
    """The funnel and every known experiment, for the operator (monitoring key, like /metrics)."""
    refused = _authorized()
    if refused is not None:
        return refused
    target = store()
    rows = target.events() if target is not None else []
    try:
        window = min(max(int(request.args.get('days', 28)), 7), 90)
    except ValueError:
        window = 28
    experiments = {}
    for name, experiment in EXPERIMENTS.items():
        exposures = target.exposures(name) if target is not None else []
        if exposures or name in _settings().get('experiments', ()):
            experiments[name] = {'active': name in _settings().get('experiments', ()),
                                 **analyze(experiment, exposures, rows)}
    response = make_response(jsonify({'enabled': bool(_settings().get('enabled')),
                                      'funnel': funnel_report(rows, window_days=window),
                                      'experiments': experiments}))
    response.headers['Cache-Control'] = 'no-store'
    return response
