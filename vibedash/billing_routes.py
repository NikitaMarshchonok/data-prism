"""Paid plans on the web: monthly limits, pricing, checkout, the payment webhook, terms and privacy policy.

The first screen moved out of ``routes.py`` (one screen per step). It uses
``routes.py`` only for who is asking (account, analysis scope, form tokens)
and for the audit log; ``routes.py`` uses the limit helpers here before it
starts an analysis and after it saves one. Plans, the store and the webhook
rules are in ``billing.py``.
"""
from flask import current_app, flash, jsonify, redirect, render_template, request, url_for

from . import legal, vibedash_bp
from .i18n import gettext as _
from .accounts import account_scope_id
from .billing import (
    PLANS,
    BillingError,
    BillingSettings,
    BillingStore,
    checkout_url as billing_checkout_url,
    verify_signature as verify_billing_signature,
)
from .routes import (
    _analysis_scope_id,
    _audit,
    _auth_csrf_token,
    _current_account,
    _valid_auth_csrf_token,
)


def _billing_store():
    """The plan and usage store, or ``None`` when this server sells no plans (nothing is limited)."""
    settings = current_app.config.get('DATA_PRISM_BILLING') or BillingSettings()
    if not settings.enabled:
        return None
    application = current_app._get_current_object()
    store = application.extensions.get('vibedash_billing_store')
    if store is None:
        store = BillingStore(current_app.config['DATA_PRISM_BILLING_STORE_PATH'])
        application.extensions['vibedash_billing_store'] = store
    return store


def _allowance(scope_id):
    store = _billing_store()
    return store.allowance(scope_id) if store is not None and scope_id else None


def _limit_reached(scope_id, demo_dataset=''):
    """The allowance when this scope has used its analyses for the month; demos never count."""
    if demo_dataset:
        return None
    allowance = _allowance(scope_id)
    if allowance is None or allowance['allowed']:
        return None
    _audit('analysis_refused_limit', {'plan': allowance['plan'], 'used': allowance['used']}, scope_id=scope_id)
    return allowance


def _limit_message(allowance):
    return _("You have used all {limit} analyses of the {title} plan this month. "
             "Upgrade on the pricing page, or wait for the first of next month.",
             limit=allowance['limit'], title=_(allowance['title']))


def _account_billing_view(account):
    """Plan, usage and portal link for the account page; empty when this server sells no plans."""
    store = _billing_store()
    if store is None:
        return {'allowance': None, 'subscription_active': False, 'portal_url': ''}
    try:
        scope = account_scope_id(account['id'], current_app.secret_key)
        subscription = store.subscription(scope)
        allowance = store.allowance(scope)
    except Exception:
        current_app.logger.warning('Billing state unavailable', extra={'event': 'billing_state_unavailable'})
        return {'allowance': None, 'subscription_active': False, 'portal_url': ''}
    return {
        'allowance': allowance,
        'subscription_active': _subscription_active(subscription),
        'portal_url': _billing_settings().portal_url,
    }


def _subscription_active(subscription):
    """A subscription that will charge again: deleting the account must not leave it running."""
    return bool(subscription) and subscription.get('status') in {'on_trial', 'active', 'past_due'}


def _billing_settings():
    return current_app.config.get('DATA_PRISM_BILLING') or BillingSettings()


@vibedash_bp.get('/pricing')
def pricing():
    """Plans, this month's usage and the buttons that start a checkout."""
    account = _current_account()
    settings = _billing_settings()
    return render_template(
        'vibedash_pricing.html',
        plans=list(PLANS.values()),
        allowance=_allowance(_analysis_scope_id()),
        checkout_plans=set(settings.checkout_urls) if settings.enabled else set(),
        account=account,
        auth_csrf_token=_auth_csrf_token(),
        billing_enabled=settings.enabled,
        retention_hours=current_app.config['VIBEDASH_RETENTION_HOURS'],
        contact_email=current_app.config.get('DATA_PRISM_CONTACT_EMAIL', ''),
    )


@vibedash_bp.post('/billing/checkout/<plan>')
def billing_checkout(plan):
    """Send a signed-in account to the hosted checkout, carrying a reference only this server can sign."""
    account = _current_account()
    if account is None:
        flash('Create an account or sign in first: a plan belongs to an account.', 'error')
        return redirect(url_for('vibedash.register'))
    if not _valid_auth_csrf_token(request.form.get('csrf_token')):
        flash('This form has expired. Please try again.', 'error')
        return redirect(url_for('vibedash.pricing'))
    settings = _billing_settings()
    if not settings.enabled:
        flash('Paid plans are not offered on this server.', 'error')
        return redirect(url_for('vibedash.pricing'))
    scope = account_scope_id(account['id'], current_app.secret_key)
    try:
        target = billing_checkout_url(settings, plan, scope, current_app.secret_key, account.get('email') or '')
    except BillingError as error:
        flash(str(error), 'error')
        return redirect(url_for('vibedash.pricing'))
    _audit('checkout_started', {'plan': plan}, scope_id=scope)
    return redirect(target, code=303)


@vibedash_bp.post('/billing/webhook')
def billing_webhook():
    """Subscription events from Lemon Squeezy: signed body, applied once, older updates never win."""
    settings = _billing_settings()
    store = _billing_store()
    if store is None:
        return jsonify({'error': 'Billing is not configured on this server.'}), 404
    body = request.get_data(cache=False)
    if not verify_billing_signature(body, request.headers.get('X-Signature'), settings.signing_secret):
        current_app.logger.warning('Billing webhook signature refused', extra={'event': 'billing_webhook_refused'})
        return jsonify({'error': 'Invalid signature.'}), 401
    try:
        result = store.apply_webhook(body, settings, current_app.secret_key)
    except BillingError as error:
        # A signed but unusable event: answering 4xx makes the sender retry and shows it in its log.
        current_app.logger.warning('Billing webhook not applied', extra={'event': 'billing_webhook_rejected',
                                                                       'reason': str(error)})
        return jsonify({'error': str(error)}), 400
    if result.get('applied'):
        _audit('plan_changed', {'event': result['event'], 'plan': result['plan'], 'status': result['status']},
               scope_id=result['scope'])
    return jsonify({'ok': True, 'applied': bool(result.get('applied')), 'reason': result.get('reason', '')})


def _render_legal(title, sections, *, analytics_controls=False):
    return render_template(
        'vibedash_legal.html',
        analytics_controls=analytics_controls,
        title=title,
        updated=legal.UPDATED,
        operator=legal.operator(current_app.config),
        contact_email=current_app.config.get('DATA_PRISM_CONTACT_EMAIL', ''),
        sections=sections,
    )


@vibedash_bp.get('/terms')
def terms():
    return _render_legal(_('Terms of service'), legal.terms(current_app.config))


@vibedash_bp.get('/privacy-policy')
def privacy_policy():
    return _render_legal(_('Privacy policy'), legal.privacy(current_app.config), analytics_controls=True)
