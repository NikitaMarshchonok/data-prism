"""
VibeDash Flask routes
"""
import io
import json
import os
import re
import secrets
import threading
import unicodedata
import uuid
from collections.abc import Mapping
from datetime import date, datetime, timezone
from pathlib import Path

try:
    from flask import (
        current_app,
        flash,
        jsonify,
        make_response,
        redirect,
        render_template,
        request,
        send_file,
        session,
        url_for,
    )
    from werkzeug.exceptions import RequestEntityTooLarge
    import pandas as pd
    from src.demo_data import (
        DEMO_DATASET_ID,
        DEMO_FILENAME,
        DEMO_PROMPT,
        create_saas_growth_demo,
    )
    from src.semantic_contract import (
        SemanticContractError,
        infer_semantic_contract,
        parse_semantic_contract_json,
        profiles_from_semantic_contract,
        validate_semantic_contract,
    )
    from src.forecast_artifact import ForecastHistoryError, create_artifact
    from src.table_reader import (
        SUPPORTED_ACCEPT,
        describe_read,
        is_supported_upload,
        read_table,
    )
    from src.row_selection import select_rows
    from src.table_relations import TableRelationError
    from .multi_table import combine_uploads, relation_error_message, snapshot_review
    from .task_router import route_task
    from .source_receipts import verified_sources
    from .question_gate import check_upload as check_question_upload, describe as describe_question_check
    from .clarification import InvalidReply, review as review_clarification
    from .i18n import language as page_language
    from src.core import audit_log
    from src.core.privacy import protect as protect_personal_data
    from src.forecasting import validate_forecast_date
    from .spec import create_saas_demo_viz_spec, parse_prompt_to_viz_spec
    from .generator_bridge import generate_dashboard_data as bridge_generate_dashboard_data
    from .exporter import (
        cleanup_expired_artifacts,
        load_session_data,
        make_single_file_html,
        save_export,
        save_session_data,
    )
    from .ollama_client import is_ollama_available
    from .analysis_jobs import (
        AnalysisJobDispatcher,
        AnalysisJobCapacityError,
        AnalysisJobStore,
        JOB_ID_PATTERN,
        MAX_HISTORY_JOBS,
        ScopeClosedError,
        ScopeHasActiveJobsError,
    )
    from .audit_manifest import (
        build_audit_manifest,
        build_period_comparison_manifest,
    )
    from .decision_brief import build_decision_brief
    from .findings import refresh_findings
    from .two_level_report import safe_build_two_level_report
    from .forecast_tasks import ForecastTaskError, forecast_task_from_form, run_confirmed_forecast, forecast_audit_view
    from .forecast_plan import (
        review_forecast_plan, MAX_REQUEST_BYTES as FORECAST_PLAN_MAX_BYTES,
        MAX_COLUMNS as FORECAST_PLAN_MAX_COLUMNS,
    )
    from src.forecasting import MAX_ROWS as FORECAST_MAX_ROWS
    from .forecast_models import ForecastModelNotFound, ForecastModelStore, RETENTION_CONTRACT, retention_days, storage_settings
    from .forecast_outcomes import (
        ForecastActualsTooLarge, ForecastCorrectionError, ForecastOutcomeError, MAX_ACTUALS_REQUEST_BYTES,
        RETENTION_DAYS as FORECAST_RETENTION_DAYS, correction_from_form, load_actuals,
    )
    from .forecast_series import (
        ForecastCandidateReviewError, ForecastSeriesError, candidate_review_from_form, series_from_form,
    )
    from .forecast_prediction import ForecastHistoryTooLarge, MAX_HISTORY_REQUEST_BYTES, load_prediction_history
    from .task_capabilities import (
        TaskAdmissionError, capability_catalog, assess_task_request,
        resolve_analysis_task, validate_stored_task_routing,
    )
    from .task_brief import (
        TaskBriefError, FORM_FIELDS as TASK_BRIEF_FORM_FIELDS, MAX_REVIEW_BYTES,
        parse_review_json, review_task_brief, prepare_task_brief, bind_task_brief,
        validate_stored_task_brief, task_brief_audit_view,
    )
    from .comparison_report import build_comparison_decision_guidance
    from .comparison_semantics import semantic_conflicts, validate_comparison_semantics
    from .pilot_metrics import (
        build_scope_value_feedback,
        feedback_available,
        forget_scope,
        record_feedback,
        scope_token,
    )
    from .decision_cases import (
        DecisionCaseCapacityError,
        DecisionCaseConflictError,
        DecisionCaseStore,
        IDENTIFIER_PATTERN as DECISION_CASE_ID_PATTERN,
        MAX_DECISION_CASES,
    )
    from .decision_calendar import build_decision_review_calendar
    from .decision_report import build_decision_report_context
    from .audit_report import (
        PDF_RENDER_SLOTS,
        PDF_RENDER_WAIT_SECONDS,
        build_audit_report_context,
    )
    from .decision_outcomes import build_decision_outcome_summary
    from .pilot_receipt import (
        PilotReceiptError,
        build_pilot_evidence_receipt,
        serialize_pilot_evidence_receipt,
    )
    from .decision_queue import (
        ALLOWED_DECISION_QUEUE_VIEWS,
        build_decision_queue,
    )
    from .readiness_engine import DatasetReadinessEngine
    from .accounts import (
        ACCOUNT_ID_PATTERN,
        AccountStore,
        AccountValidationError,
        account_scope_id,
        normalize_email,
    )
    from .period_comparison import (
        MAX_COLUMNS as COMPARISON_MAX_COLUMNS,
        MAX_MEMORY_BYTES as COMPARISON_MAX_MEMORY_BYTES,
        MAX_ROWS as COMPARISON_MAX_ROWS,
        MAX_REQUEST_BYTES as COMPARISON_MAX_REQUEST_BYTES,
        MAX_TOTAL_COLUMNS as COMPARISON_MAX_TOTAL_COLUMNS,
        MAX_TOTAL_ROWS as COMPARISON_MAX_TOTAL_ROWS,
        PeriodComparisonError,
        build_period_comparison,
    )
    from .account_export import (
        AccountExportTooLargeError,
        MAX_ACCOUNT_EXPORT_CASES,
        MAX_ACCOUNT_EXPORT_JOBS,
        MAX_ACCOUNT_EXPORT_SECURITY_EVENTS,
        build_account_export,
        serialize_account_export,
    )
    from .account_deletion_artifacts import (
        AccountArtifactCleanupError,
        purge_account_artifacts,
    )
    from . import vibedash_bp
except ImportError:
    # Flask не установлен, создаем заглушки
    vibedash_bp = None


if vibedash_bp:
    analysis_job_dispatcher = AnalysisJobDispatcher(max_workers=1)
    _ACCOUNT_STORE_INIT_LOCK = threading.Lock()
    _UNSET_SCOPE = object()
    UNSUPPORTED_UPLOAD_MESSAGE = (
        'Upload a table as CSV, TSV, TXT, Excel (.xlsx, .xlsm, .xls) or Parquet.'
    )
    UNREADABLE_UPLOAD_MESSAGE = (
        'The file could not be read as a table. Check that it has one header row '
        'and is not password-protected.'
    )
    _ACCOUNT_SESSION_KEY = 'vibedash_account_id'
    _ACCOUNT_CREDENTIAL_SESSION_KEY = 'vibedash_account_credential'
    _VIBEDASH_IDENTITY_SESSION_KEYS = (
        _ACCOUNT_SESSION_KEY,
        _ACCOUNT_CREDENTIAL_SESSION_KEY,
        'vibedash_analysis_scope_id',
        'vibedash_auth_csrf_token',
        'vibedash_decision_csrf_token',
    )

    class DatasetReadinessBlocked(ValueError):
        """The uploaded table failed one or more safe readiness contracts."""

        def __init__(self, report):
            super().__init__(report['summary'])
            self.report = report

    def _account_store():
        """Return the process-cached account store, failing closed on errors."""
        application = current_app._get_current_object()
        store = application.extensions.get('vibedash_account_store')
        if store is not None:
            return store
        with _ACCOUNT_STORE_INIT_LOCK:
            store = application.extensions.get('vibedash_account_store')
            if store is not None:
                return store
            try:
                store = AccountStore(application.config['VIBEDASH_ACCOUNT_STORE_PATH'])
            except Exception:
                application.logger.warning(
                    'VibeDash account store unavailable',
                    extra={'event': 'vibedash_account_store_unavailable'},
                )
                return None
            application.extensions['vibedash_account_store'] = store
            return store


    def _current_account():
        """Resolve an account only from one current id/token snapshot.

        The signed Flask cookie is only a transport envelope.  The account
        store's credential check binds the id and opaque token to the current
        password hash in one read, so copied cookies stop working after a
        password change without a server-side session table.
        """
        account_id = session.get(_ACCOUNT_SESSION_KEY)
        credential = session.get(_ACCOUNT_CREDENTIAL_SESSION_KEY)
        if (
            not isinstance(account_id, str)
            or ACCOUNT_ID_PATTERN.fullmatch(account_id) is None
            or not isinstance(credential, str)
            or not re.fullmatch(r'[0-9a-f]{64}', credential)
        ):
            if account_id is not None or credential is not None:
                _rotate_vibedash_identity()
            return None
        store = _account_store()
        if store is None:
            _rotate_vibedash_identity()
            return None
        try:
            account = store.account_for_credential(
                account_id, credential, current_app.secret_key
            )
        except Exception:
            account = None
        if not isinstance(account, dict) or account.get('id') != account_id:
            _rotate_vibedash_identity()
            return None
        try:
            if normalize_email(account.get('email')) != account.get('email'):
                raise ValueError('non-canonical account record')
            # The account must also be usable with this deployment's secret.
            # Otherwise the landing page must not advertise an identity whose
            # account-owned scope cannot be resolved.
            account_scope_id(account_id, current_app.secret_key)
        except Exception:
            _rotate_vibedash_identity()
            return None
        return account


    def _establish_account(account):
        """Replace VibeDash identity state and issue a fresh credential."""
        try:
            store = _account_store()
            if store is None or not isinstance(account, dict):
                raise RuntimeError('account establishment is unavailable')
            # Login, registration, and password-change operations attach a
            # credential derived from the exact password-hash snapshot they
            # verified or wrote while holding the store transaction.  There is
            # deliberately no fallback to credential_token(): a later hash
            # read would reintroduce the verification-to-session TOCTOU race
            # and let a public account record establish an identity without a
            # transaction-bound authentication result.
            credential = account.get('_vibedash_session_credential')
            if not isinstance(credential, str) or not re.fullmatch(r'[0-9a-f]{64}', credential):
                raise RuntimeError('account credential is unavailable')
            _rotate_vibedash_identity()
            session.permanent = True
            session[_ACCOUNT_SESSION_KEY] = account['id']
            session[_ACCOUNT_CREDENTIAL_SESSION_KEY] = credential
            _auth_csrf_token()
            _decision_csrf_token()
            return True
        except Exception:
            # Establishment must never leave an account id, credential, or
            # CSRF token behind when any part of minting or session mutation
            # fails.  Preserve only unrelated classic/monitoring state.
            try:
                _rotate_vibedash_identity()
            except Exception:
                # A broken session implementation is already fail-closed for
                # this request; do not surface a secondary exception here.
                pass
            return False


    def _auth_csrf_token():
        token = session.get('vibedash_auth_csrf_token')
        if not isinstance(token, str) or not re.fullmatch(r'[0-9a-f]{64}', token):
            token = secrets.token_hex(32)
            session['vibedash_auth_csrf_token'] = token
        return token


    def _valid_auth_csrf_token(token):
        expected = _auth_csrf_token()
        return (
            isinstance(token, str)
            and len(token) == len(expected)
            and secrets.compare_digest(token, expected)
        )


    def _rotate_vibedash_identity():
        """Rotate VibeDash identity state without destroying other app state.

        Flask's signed-cookie session has no server-side session identifier to
        rotate. Removing the VibeDash identity, guest scope, and CSRF tokens
        prevents guest-scope claiming and replay through the browser's next
        cookie while leaving the classic upload/report workflow and its
        independent monitoring scope intact in the same browser. Credential
        rotation on password change additionally invalidates separately copied
        old VibeDash cookies because their token is derived from the old hash.
        """
        for key in _VIBEDASH_IDENTITY_SESSION_KEYS:
            session.pop(key, None)


    def _render_auth(mode, *, error=None, status=200):
        # Resolve the account before minting the form token.  A deleted or
        # malformed account identity rotates all VibeDash keys; generating the
        # token first would render a token that the replacement session no
        # longer accepts, making the next form submission fail once more.
        account = _current_account()
        return render_template(
            'vibedash_auth.html',
            mode=mode,
            error=error,
            csrf_token=_auth_csrf_token(),
            account=account,
        ), status


    def _analysis_scope_id():
        account = _current_account()
        if account is not None:
            try:
                return account_scope_id(account['id'], current_app.secret_key)
            except Exception:
                # A malformed secret must never make an account appear to own
                # a guest scope.  Discard the account identity and force a
                # fresh guest scope instead of silently mixing identities.
                _rotate_vibedash_identity()
        scope_id = session.get('vibedash_analysis_scope_id')
        if not isinstance(scope_id, str) or not JOB_ID_PATTERN.fullmatch(scope_id):
            scope_id = uuid.uuid4().hex
            session['vibedash_analysis_scope_id'] = scope_id
        return scope_id


    def _load_owned_session_data(session_id, scope_id=_UNSET_SCOPE):
        """Load one retained result only when it belongs to this VibeDash scope."""
        expected_scope = (
            _analysis_scope_id() if scope_id is _UNSET_SCOPE else scope_id
        )
        # A scope explicitly carried by a durable job is an ownership
        # invariant, not a fallback hint.  Missing or malformed job metadata
        # must fail closed instead of falling back to request state.
        if not isinstance(expected_scope, str) or not JOB_ID_PATTERN.fullmatch(
            expected_scope
        ):
            return None
        return load_session_data(session_id, owner_id=expected_scope)


    def _session_persist_scope(scope_id=_UNSET_SCOPE):
        """Resolve the owner for request and worker persistence paths."""
        expected_scope = (
            _analysis_scope_id() if scope_id is _UNSET_SCOPE else scope_id
        )
        if not isinstance(expected_scope, str) or not JOB_ID_PATTERN.fullmatch(
            expected_scope
        ):
            raise ValueError('The analysis scope is invalid.')
        return expected_scope


    def _analysis_job_store():
        return AnalysisJobStore(current_app.config['VIBEDASH_JOB_STORE_PATH'])


    def _decision_case_store():
        return DecisionCaseStore(current_app.config['VIBEDASH_JOB_STORE_PATH'])


    def _forecast_model_completion(frame, forecast, *, job_id, scope_id):
        """Prepare an optional artifact without putting its parameters in the report."""
        try:
            settings = storage_settings(current_app.config)
            if settings is None or forecast['domain_constraints']['status'] == 'failed':
                return None
            task = forecast['confirmed_task']
            artifact = create_artifact(
                frame, task['settings'], forecast,
                decision_policy=task.get('decision_policy'), target_unit=task['target_unit'],
                model_id=job_id,
            )
            store = ForecastModelStore(**settings)
        except Exception:
            # The evaluated report is still useful. Do not log model data or
            # exception messages (which can contain target names or paths).
            current_app.logger.warning(
                'Forecast model could not be prepared', extra={'event': 'forecast_model_prepare_failed'},
            )
            return None

        def retain(connection):
            if storage_settings(current_app.config) != settings:
                return
            # An optional model write must not lose a valid report. Roll
            # back only the retention attempt, including failures after INSERT.
            connection.execute('SAVEPOINT retain_forecast_model')
            try:
                store.register_completed_job(
                    connection, job_id=job_id, scope_id=scope_id, artifact=artifact,
                )
            except Exception:
                connection.execute('ROLLBACK TO retain_forecast_model')
                current_app.logger.warning(
                    'Forecast model could not be retained', extra={'event': 'forecast_model_retention_failed'},
                )
            finally:
                connection.execute('RELEASE retain_forecast_model')

        return retain


    def _decision_csrf_token():
        token = session.get('vibedash_decision_csrf_token')
        if not isinstance(token, str) or not re.fullmatch(r'[0-9a-f]{64}', token):
            token = secrets.token_hex(32)
            session['vibedash_decision_csrf_token'] = token
        return token


    def _valid_decision_csrf_token(token):
        expected = _decision_csrf_token()
        return (
            isinstance(token, str)
            and len(token) == len(expected)
            and secrets.compare_digest(token, expected)
        )


    def _decision_evidence_snapshot(job, session_data, priority_number):
        dashboard_data = session_data.get('dashboard_data') or {}
        decision_brief = dashboard_data.get('decision_brief') or {}
        priorities = decision_brief.get('priorities') or []
        selected = next(
            (
                priority
                for priority in priorities
                if priority.get('priority') == priority_number
            ),
            None,
        )
        if selected is None:
            raise ValueError('The selected decision priority is unavailable.')

        manifest = job.get('manifest') or {}
        dataset = manifest.get('dataset') or {}
        specification = manifest.get('specification') or {}

        def bounded(value, maximum=500):
            return ' '.join(str(value or '').split())[:maximum]

        evidence = [
            bounded(item, 300)
            for item in (selected.get('evidence') or [])[:5]
            if bounded(item, 300)
        ]
        return {
            'contract': 'decision-case-source-v1',
            'analysis_job_id': job['id'],
            'analysis_contract': bounded(manifest.get('analysis_contract'), 80),
            'dataset_sha256': bounded(dataset.get('content_sha256'), 64),
            'analysis_title': bounded(
                specification.get('title')
                or session_data.get('filename')
                or 'Analysis',
                200,
            ),
            'priority': {
                'number': priority_number,
                'category': bounded(selected.get('category'), 80),
                'title': bounded(selected.get('title'), 200),
                'finding': bounded(selected.get('finding'), 800),
                'recommended_action': bounded(selected.get('action'), 800),
                'confidence': bounded(selected.get('confidence'), 40),
                'evidence': evidence,
            },
        }


    def _decision_case_view(decision_case):
        review_date = date.fromisoformat(decision_case['review_date'])
        return {
            **decision_case,
            'short_id': decision_case['id'][:10],
            'created_label': datetime.fromisoformat(
                decision_case['created_at']
            ).astimezone(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'),
            'review_label': review_date.strftime('%Y-%m-%d'),
            'overdue': decision_case.get('review_state') == 'overdue',
        }


    def _decision_queue(cases, *, default_view):
        requested_view = request.args.get('view', default_view)
        if requested_view not in ALLOWED_DECISION_QUEUE_VIEWS:
            requested_view = default_view
        queue = build_decision_queue(
            cases,
            view=requested_view,
            today=datetime.now(timezone.utc).date(),
        )
        queue['items'] = [_decision_case_view(case) for case in queue['items']]
        return queue


    def _decision_workspace_summary(status_counts, scope_id):
        return {
            'outcome_summary': build_decision_outcome_summary(status_counts),
            'pilot_value_summary': build_scope_value_feedback(
                current_app.config['VIBEDASH_JOB_STORE_PATH'],
                scope_token(scope_id, current_app.secret_key),
            ),
        }


    def _set_pilot_receipt_headers(response, *, generated_date=None):
        """Apply a private download policy to the aggregate pilot receipt."""
        response.headers['Cache-Control'] = 'private, no-store'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Referrer-Policy'] = 'no-referrer'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['X-Frame-Options'] = 'DENY'
        response.headers['Content-Security-Policy'] = "default-src 'none'; sandbox"
        if generated_date is not None:
            response.headers['Content-Type'] = 'application/json; charset=utf-8'
            response.headers['Content-Disposition'] = (
                'attachment; filename="data-prism-pilot-receipt-'
                f'{generated_date}.json"'
            )
        return response


    def _safe_upload_name(raw):
        """Return a display name in any script, without paths or control characters.

        ``secure_filename`` keeps ASCII only, so ``матчи.csv`` became ``csv``
        and lost its extension. The stored file always gets a generated name;
        this one is only shown back to the person.
        """
        if not isinstance(raw, str):
            return ''
        name = unicodedata.normalize('NFC', re.split(r'[\\/]', raw)[-1])
        name = re.sub(r'[^\w.\- ()]+', '_', name).lstrip('. ').rstrip()
        return name[:255] if Path(name).stem and Path(name).suffix else ''


    def _privacy_key():
        from src.core.privacy import _PROCESS_KEY

        return current_app.config.get('DATA_PRISM_PSEUDONYM_KEY_BYTES') or _PROCESS_KEY


    def _read_vibedash_table(source, *, nrows=None, max_columns=None):
        """Read any supported upload, replace personal data, and report how it was interpreted.

        Every VibeDash read (preflight, queued job, comparison, forecast)
        passes here, so no engine, report, saved session or language model
        sees a raw e-mail, phone or card number.  The codes are keyed, so the
        preflight and the worker get the same table.  A failure of the
        privacy step fails the read: an unchecked table is not analysed.
        """
        result = read_table(source, nrows=nrows, max_columns=max_columns)
        result.frame, result.report['privacy'] = protect_personal_data(
            result.frame,
            key=_privacy_key(),
            mode=current_app.config.get('DATA_PRISM_PII_POLICY', 'mask'),
        )
        result.report['summary'] = describe_read(result.report)
        return result


    def _keep_only_masked_upload(upload_path, frame, privacy_report):
        """Replace the stored upload by the masked table, so raw personal data is not kept at rest.

        Runs after the analysis has read the file; the audit manifest keeps
        the hash of the file as it was received.  Written beside the upload
        and renamed over it, so a reader sees one whole file or the other.
        """
        if not isinstance(privacy_report, Mapping) or not privacy_report.get('masked'):
            return False
        temporary = upload_path.with_name(upload_path.name + '.masked')
        descriptor = os.open(
            temporary,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0),
            0o600,
        )
        try:
            with os.fdopen(descriptor, 'w', encoding='utf-8', newline='') as handle:
                frame.to_csv(handle, index=False)
            os.replace(temporary, upload_path)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
        return True


    def _audit(event, details=None, *, scope_id=None):
        """Record a fact (never data values) in the deployment's audit log."""
        from src.core.audit_log import actor_id

        audit_log.record(event, actor=actor_id(scope_id, _privacy_key()), details=details)


    def _privacy_audit_view(report):
        if not isinstance(report, Mapping):
            return None
        kinds = {}
        for item in report.get('columns') or []:
            kinds[item['kind']] = kinds.get(item['kind'], 0) + 1
        risk = report.get('reidentification') or {}
        return {
            'policy': report.get('policy'),
            'columns': [
                {'column': item['column'], 'kind': item['kind'], 'action': item.get('action')}
                for item in (report.get('columns') or [])[:50]
            ],
            'personal_data_kinds': kinds,
            'cells_cut_from_text': sum(int(item.get('cells', 0)) for item in report.get('redacted') or []),
            'rows_below_k': risk.get('rows_below_k'),
        }


    def _load_vibedash_table(source, *, nrows=None, max_columns=None):
        return _read_vibedash_table(source, nrows=nrows, max_columns=max_columns).frame


    def _data_uploads():
        """The uploaded data files (one, or several related ones), or why not: 'missing' / 'unsupported'."""
        uploads = [item for item in request.files.getlist('datafile') if item and item.filename]
        if not uploads:
            return None, 'missing'
        names = [_safe_upload_name(item.filename) for item in uploads]
        if not all(name and is_supported_upload(name) for name in names):
            return None, 'unsupported'
        return list(zip(names, uploads)), None


    def _combined_upload(uploads, *, question='', grain=None, submitting=False):
        """Join related files into one CSV, each read (and its personal data replaced) first."""
        cutoff = request.form.get('prediction_cutoff') or None
        if submitting and not cutoff and route_task({}, question).get('task') == 'predict':
            raise TableRelationError("cutoff_required", "Missing decision date.")
        combined, report = combine_uploads(
            [(name, item.stream) for name, item in uploads], read=_read_vibedash_table,
            question=question, grain=grain or None, cutoff=cutoff,
        )
        if submitting and cutoff:
            if request.form.get('snapshot_confirmed') != 'yes':
                raise TableRelationError("cutoff_required", "Unconfirmed snapshot.")
            if request.form.get('table_review') != report['review']:
                raise TableRelationError("stale_review", "The reviewed snapshot changed.")
            report['snapshot_confirmed'] = True
        return combined, report


    def _comparison_label(value, field):
        if not isinstance(value, str):
            raise ValueError(f'{field} is invalid.')
        value = value.strip()
        if (
            not value
            or len(value) > 80
            or any(ord(character) < 32 or ord(character) == 127 for character in value)
        ):
            raise ValueError(f'{field} is invalid.')
        return value


    def _load_comparison_frames(baseline_source, current_source):
        """Apply identical bounded reads to preflight, queue, and worker inputs."""
        baseline_df = _load_vibedash_table(
            baseline_source,
            nrows=min(COMPARISON_MAX_ROWS, COMPARISON_MAX_TOTAL_ROWS) + 1,
            max_columns=COMPARISON_MAX_COLUMNS,
        )
        if len(baseline_df) > min(COMPARISON_MAX_ROWS, COMPARISON_MAX_TOTAL_ROWS):
            raise PeriodComparisonError('The comparison inputs exceed the row limit.')
        remaining_rows = COMPARISON_MAX_TOTAL_ROWS - len(baseline_df)
        remaining_columns = COMPARISON_MAX_TOTAL_COLUMNS - baseline_df.shape[1]
        if remaining_columns < 1:
            raise PeriodComparisonError('The comparison inputs exceed the combined column limit.')
        current_df = _load_vibedash_table(
            current_source,
            nrows=min(COMPARISON_MAX_ROWS, remaining_rows) + 1,
            max_columns=min(COMPARISON_MAX_COLUMNS, remaining_columns),
        )
        if len(current_df) > COMPARISON_MAX_ROWS:
            raise PeriodComparisonError('The comparison inputs exceed the row limit.')
        if len(baseline_df) + len(current_df) > COMPARISON_MAX_TOTAL_ROWS:
            raise PeriodComparisonError('The comparison inputs exceed the combined row limit.')
        if baseline_df.shape[1] + current_df.shape[1] > COMPARISON_MAX_TOTAL_COLUMNS:
            raise PeriodComparisonError('The comparison inputs exceed the combined column limit.')
        if sum(int(frame.memory_usage(index=True, deep=True).sum()) for frame in (baseline_df, current_df)) > COMPARISON_MAX_MEMORY_BYTES:
            raise PeriodComparisonError('The comparison inputs exceed the combined memory limit.')
        for frame in (baseline_df, current_df):
            frame.columns = [str(column).strip() for column in frame.columns]
        return baseline_df, current_df


    def _comparison_filename(value, field):
        if not isinstance(value, str):
            raise ValueError(f'{field} is invalid.')
        normalized = _safe_upload_name(value)
        if (
            not normalized
            or normalized != value
            or len(value) > 255
            or not is_supported_upload(value)
        ):
            raise ValueError(f'{field} is invalid.')
        return value


    def _cleanup_comparison_inputs(paths):
        for path in paths:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                current_app.logger.warning(
                    'Comparison input cleanup failed',
                    extra={'event': 'vibedash_comparison_input_cleanup_failed'},
                )


    def _save_comparison_upload(upload, path):
        """Create an upload without following a pre-existing symlink."""
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, 'O_NOFOLLOW'):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(path, flags, 0o600)
        try:
            with os.fdopen(descriptor, 'wb') as destination:
                descriptor = None
                upload.save(destination)
        except Exception:
            if descriptor is not None:
                os.close(descriptor)
            path.unlink(missing_ok=True)
            raise


    def _comparison_input_path(stored_filename):
        if not isinstance(stored_filename, str) or not re.fullmatch(
            r'vibedash-[0-9a-f]{32}\.csv', stored_filename
        ):
            raise ValueError('The comparison input reference is invalid.')
        upload_directory = Path(current_app.config['UPLOAD_FOLDER'])
        path = upload_directory / stored_filename
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError('The comparison input is unavailable.')
        return path


    def _comparison_payload_paths(payload):
        """Resolve only the two generated comparison input references."""
        if not isinstance(payload, dict) or payload.get('analysis_kind') != 'period_comparison':
            return []
        paths = []
        for key in ('baseline', 'current'):
            item = payload.get(key)
            if not isinstance(item, dict):
                continue
            stored_filename = item.get('stored_filename')
            try:
                paths.append(_comparison_input_path(stored_filename))
            except (FileNotFoundError, ValueError):
                # Cleanup should also be attempted for a missing input and
                # must never trust arbitrary paths from a persisted payload.
                if isinstance(stored_filename, str) and re.fullmatch(
                    r'vibedash-[0-9a-f]{32}\.csv', stored_filename
                ):
                    paths.append(Path(current_app.config['UPLOAD_FOLDER']) / stored_filename)
        return paths


    def _build_period_comparison_session(
        payload, *, run_id=None, scope_id=_UNSET_SCOPE
    ):
        """Build and persist an aggregate-only two-period comparison."""
        if not isinstance(payload, dict) or payload.get('analysis_kind') != 'period_comparison':
            raise ValueError('The comparison request is invalid.')
        baseline = payload.get('baseline')
        current = payload.get('current')
        if not isinstance(baseline, dict) or not isinstance(current, dict):
            raise ValueError('The comparison inputs are invalid.')
        paths = []
        try:
            if baseline.get('stored_filename') == current.get('stored_filename'):
                raise ValueError('The comparison inputs must be distinct.')
            # Register both deterministic paths before checking existence so a
            # missing first input cannot strand the second upload on a worker
            # failure/restart.
            stored_names = (
                baseline.get('stored_filename'),
                current.get('stored_filename'),
            )
            for stored_name in stored_names:
                if not isinstance(stored_name, str) or not re.fullmatch(
                    r'vibedash-[0-9a-f]{32}\.csv', stored_name
                ):
                    raise ValueError('The comparison input reference is invalid.')
            upload_directory = Path(current_app.config['UPLOAD_FOLDER'])
            paths.extend(upload_directory / stored_name for stored_name in stored_names)
            baseline_path, current_path = paths
            for path in paths:
                if path.is_symlink() or not path.is_file():
                    raise FileNotFoundError('The comparison input is unavailable.')
            baseline_label = _comparison_label(baseline.get('label'), 'baseline_label')
            current_label = _comparison_label(current.get('label'), 'current_label')
            if baseline_label.casefold() == current_label.casefold():
                raise ValueError('The comparison labels must be distinct.')

            baseline_df, current_df = _load_comparison_frames(baseline_path, current_path)
            before, after = validate_comparison_semantics(
                baseline_df, current_df,
                baseline.get('semantic_contract'), current.get('semantic_contract'),
            )

            report = build_period_comparison(
                baseline_df,
                current_df,
                baseline_label=baseline_label,
                current_label=current_label,
                baseline_semantic_contract=before,
                current_semantic_contract=after,
            )
            baseline_filename = _comparison_filename(
                baseline.get('filename'), 'baseline_filename'
            )
            current_filename = _comparison_filename(
                current.get('filename'), 'current_filename'
            )
            manifest = build_period_comparison_manifest(
                baseline_path=baseline_path,
                current_path=current_path,
                baseline_dataframe=baseline_df,
                current_dataframe=current_df,
                baseline_filename=baseline_filename,
                current_filename=current_filename,
                baseline_label=baseline_label,
                current_label=current_label,
                comparison_result=report,
                run_id=run_id,
                engine_version=current_app.config['SERVICE_VERSION'],
                retention_hours=current_app.config['VIBEDASH_RETENTION_HOURS'],
            )
            session_id = str(uuid.uuid4())
            session_data = {
                'analysis_kind': 'period_comparison',
                'comparison': report,
                'report': report,
                'comparison_result': report,
                'baseline_filename': baseline_filename,
                'current_filename': current_filename,
                'baseline_label': baseline_label,
                'current_label': current_label,
                'filenames': {
                    'baseline': baseline_filename,
                    'current': current_filename,
                },
                'labels': {
                    'baseline': baseline_label,
                    'current': current_label,
                },
                'filename': f'{baseline_filename} vs {current_filename}',
                'audit_manifest': manifest,
            }
            owner_scope = _session_persist_scope(scope_id)
            persisted = _analysis_job_store().run_if_scope_open(
                owner_scope,
                lambda _connection: save_session_data(
                    session_id,
                    session_data,
                    owner_id=owner_scope,
                ),
            )
            if not persisted:
                raise RuntimeError('The comparison session could not be persisted.')
            billing_store = _billing_store()
            if billing_store is not None:
                billing_store.count_analysis(owner_scope)
            return {'session_id': session_id, 'manifest': manifest}
        finally:
            # Uploads are worker inputs only. Retention cleanup remains the
            # fallback for an interrupted process where this finally is skipped.
            _cleanup_comparison_inputs(paths)


    def _build_dashboard_session(
        payload, *, run_id=None, scope_id=_UNSET_SCOPE
    ):
        """Build and persist one dashboard through the shared analysis path."""
        validate_stored_task_routing(payload)
        keep_days = retention_days(payload)
        if keep_days is not None and (not isinstance(run_id, str) or not JOB_ID_PATTERN.fullmatch(run_id)):
            raise ForecastTaskError('Model saving requires a queued forecast evaluation.')
        on_complete = None
        stored_filename = payload.get('stored_filename', '')
        if not isinstance(stored_filename, str) or not re.fullmatch(
            r'vibedash-[0-9a-f]{32}\.csv', stored_filename
        ):
            raise ValueError('The analysis input reference is invalid.')

        upload_path = Path(current_app.config['UPLOAD_FOLDER']) / stored_filename
        if upload_path.is_symlink() or not upload_path.is_file():
            raise FileNotFoundError('The analysis input is unavailable.')

        prompt = payload.get('prompt', '')
        filename = payload.get('filename', 'dataset.csv')
        demo_dataset = payload.get('demo_dataset', '')
        if (
            not isinstance(prompt, str)
            or not prompt.strip()
            or len(prompt) > 4000
        ):
            raise ValueError('The analysis request is invalid.')
        if not isinstance(filename, str) or not filename:
            raise ValueError('The dataset name is invalid.')

        assembly = payload.get('table_assembly')
        if assembly and assembly.get('snapshot'):
            reviewed_data = upload_path.read_bytes()
            if (assembly.get('snapshot_confirmed') is not True
                    or assembly.get('review') != snapshot_review(reviewed_data, assembly)):
                raise SemanticContractError('The reviewed prediction snapshot changed.')
            table = _read_vibedash_table(reviewed_data)
        else:
            table = _read_vibedash_table(upload_path)
        source_df = table.frame
        if source_df.empty:
            raise ValueError('The dataset does not contain any rows.')
        source_row_count = len(source_df)
        max_rows = current_app.config['MAX_ROWS_PREVIEW']
        truncated = source_row_count > max_rows
        df, row_selection = select_rows(source_df, max_rows)
        readiness = DatasetReadinessEngine(df).assess()
        if not readiness['analysis_allowed']:
            raise DatasetReadinessBlocked(readiness)

        submitted_contract = payload.get('semantic_contract')
        if demo_dataset:
            semantic_contract = infer_semantic_contract(
                source_df,
                confirmed=True,
            )
        else:
            semantic_contract = validate_semantic_contract(
                source_df,
                submitted_contract,
            )
        task_brief = None
        if 'task_brief' in payload:
            routing = payload.get('task_routing')
            if not isinstance(routing, Mapping):
                raise ValueError('A task brief requires an explicit routing record.')
            task_brief = validate_stored_task_brief(
                payload['task_brief'], task_type=routing['task_type'], question=prompt,
                semantics_sha256=semantic_contract['sha256'],
            )
        column_profiles = profiles_from_semantic_contract(
            df,
            semantic_contract,
            prevalidated=True,
        )

        if demo_dataset:
            if demo_dataset != DEMO_DATASET_ID:
                raise ValueError('The demonstration dataset is invalid.')
            viz_spec = create_saas_demo_viz_spec()
        else:
            viz_spec = parse_prompt_to_viz_spec(
                prompt,
                list(df.columns),
                dataframe=df,
                column_profiles=column_profiles,
            )
        dashboard_data = bridge_generate_dashboard_data(
            df,
            viz_spec,
            prompt=prompt,
            table_assembly=assembly,
            semantic_contract=semantic_contract,
            semantic_contract_prevalidated=True,
        )
        dashboard_data['readiness'] = readiness
        check = dashboard_data.get('question_check') or {}
        request_plan = (dashboard_data.get('task_route') or {}).get('calculation') or {}
        if truncated and (check.get('direct_answer') or request_plan.get('scope')):
            # A missing category or period can be present beyond the preview boundary.
            check.pop('direct_answer', None)
            check.pop('rechecked', None)
            check.pop('calculation', None)
            check.update(status='stop', codes=['partial_table'], items=[{
                'code': 'partial_table', 'kind': 'stop', 'values': {'used': len(df), 'total': source_row_count},
            }])
        dashboard_data['input_report'] = dict(table.report, row_selection=row_selection)
        if isinstance(payload.get('table_assembly'), Mapping):
            dashboard_data['input_report']['assembly'] = payload['table_assembly']
        if isinstance(payload.get('data_sources'), list) and payload['data_sources']:
            dashboard_data['input_report']['sources'] = payload['data_sources']
        dashboard_data['privacy'] = table.report.get('privacy')
        if task_brief is not None:
            dashboard_data['task_brief'] = task_brief
        if payload.get('analysis_kind') == 'daily_forecast' or payload.get('forecast_task') is not None:
            if payload.get('analysis_kind') != 'daily_forecast' or truncated:
                raise ForecastTaskError('Forecast history must be complete and submitted as an explicit forecasting task.')
            dashboard_data['forecast'] = run_confirmed_forecast(
                source_df, semantic_contract, payload.get('forecast_task'),
            )
            if keep_days is not None:
                on_complete = _forecast_model_completion(
                    source_df, dashboard_data['forecast'],
                    job_id=run_id, scope_id=_session_persist_scope(scope_id),
                )
        dashboard_data['decision_brief'] = build_decision_brief(
            dashboard_data,
            readiness,
        )
        dashboard_data['findings'] = refresh_findings(dashboard_data)
        dashboard_data['two_level_report'] = safe_build_two_level_report(
            dashboard_data['findings'], dashboard_data.get('task_route'), dashboard_data.get('domain'),
            dashboard_data.get('analysis_context'), gate=dashboard_data.get('question_check'),
        )

        viz_spec_data = viz_spec.model_dump()
        audit_manifest = build_audit_manifest(
            dataset_path=upload_path,
            dataframe=df,
            source_row_count=source_row_count,
            truncated=truncated,
            source_name=filename,
            prompt=prompt,
            demo_dataset=demo_dataset,
            run_id=run_id,
            viz_spec=viz_spec_data,
            dashboard_data=dashboard_data,
            engine_version=current_app.config['SERVICE_VERSION'],
            retention_hours=current_app.config['VIBEDASH_RETENTION_HOURS'],
            semantic_contract=semantic_contract,
            input_report=table.report,
            row_selection=row_selection,
        )
        if dashboard_data.get('forecast'):
            audit_manifest['forecast'] = forecast_audit_view(dashboard_data['forecast'])
        if assembly and assembly.get('snapshot'):
            snapshot = assembly['snapshot']
            audit_manifest['prediction_snapshot'] = {
                'before': snapshot['before'], 'timezone': snapshot['timezone'],
                'excluded_rows': sum(item['excluded'] for item in snapshot['tables']),
                'review_sha256': assembly['review'],
            }
        if task_brief is not None:
            audit_manifest['task_brief'] = task_brief_audit_view(task_brief)
        privacy_view = _privacy_audit_view(table.report.get('privacy'))
        if privacy_view is not None:
            audit_manifest['privacy'] = privacy_view
        session_id = str(uuid.uuid4())
        session_data = {
            'viz_spec': viz_spec_data,
            'dashboard_data': dashboard_data,
            'filename': filename,
            'stored_filename': stored_filename,
            'prompt': prompt,
            'df_shape': df.shape,
            'file_path': str(upload_path),
            'audit_manifest': audit_manifest,
            'semantic_contract': semantic_contract,
        }
        owner_scope = _session_persist_scope(scope_id)
        persisted = _analysis_job_store().run_if_scope_open(
            owner_scope,
            lambda _connection: save_session_data(
                session_id,
                session_data,
                owner_id=owner_scope,
            ),
        )
        if not persisted:
            raise RuntimeError('VibeDash session could not be persisted.')
        _keep_only_masked_upload(upload_path, source_df, table.report.get('privacy'))
        billing_store = _billing_store()
        if billing_store is not None and not demo_dataset:
            billing_store.count_analysis(owner_scope)
        route = dashboard_data.get('task_route') or {}
        _audit('analysis_completed', {
            'session': session_id,
            'run': run_id,
            'dataset_sha256': audit_manifest['dataset']['content_sha256'],
            'rows': int(len(df)),
            'columns': int(len(df.columns)),
            'task': route.get('task'),
            'demo': bool(demo_dataset),
            'privacy': {key: value for key, value in (privacy_view or {}).items() if key != 'columns'},
        }, scope_id=owner_scope)
        return {
            'session_id': session_id,
            'session_data': session_data,
            'viz_spec': viz_spec,
            'truncated': truncated,
            'manifest': audit_manifest,
            'on_complete': on_complete,
        }


    def _process_analysis_job(job):
        scope_id = job.get('scope_id')
        # Workers have no request session to fall back to.  Validate the
        # durable owner before touching inputs or writing a retained record.
        _session_persist_scope(scope_id)
        validate_stored_task_routing(job.get('payload') or {})
        if (job.get('payload') or {}).get('analysis_kind') == 'period_comparison':
            return _build_period_comparison_session(
                job.get('payload', {}),
                run_id=job['id'],
                scope_id=scope_id,
            )
        result = _build_dashboard_session(
            job.get('payload', {}),
            run_id=job['id'],
            scope_id=scope_id,
        )
        return {
            'session_id': result['session_id'],
            'manifest': result['manifest'],
            'on_complete': result.get('on_complete'),
        }


    def _history_entry(job):
        manifest = job.get('manifest') or {}
        payload = job.get('payload') or {}
        manifest_dataset = manifest.get('dataset') or {}
        manifest_inputs = manifest.get('inputs') or {}
        manifest_specification = manifest.get('specification') or {}
        manifest_evidence = manifest.get('evidence') or {}
        created_at = job.get('created_at')
        started_at = job.get('started_at')
        completed_at = job.get('completed_at')

        def parse_timestamp(value):
            if not value:
                return None
            try:
                return datetime.fromisoformat(value).astimezone(timezone.utc)
            except (TypeError, ValueError):
                return None

        created = parse_timestamp(created_at)
        started = parse_timestamp(started_at)
        completed = parse_timestamp(completed_at)
        duration_seconds = None
        if started and completed:
            duration_seconds = max(0.0, (completed - started).total_seconds())

        if payload.get('analysis_kind') == 'period_comparison':
            baseline = payload.get('baseline') or {}
            current = payload.get('current') or {}
            baseline_manifest = manifest_inputs.get('baseline') or {}
            current_manifest = manifest_inputs.get('current') or {}
            return {
                'id': job['id'],
                'short_id': job['id'][:10],
                'status': job['status'],
                'filename': (
                    f"{baseline.get('filename') or baseline_manifest.get('filename') or 'baseline.csv'}"
                    f" vs {current.get('filename') or current_manifest.get('filename') or 'current.csv'}"
                ),
                'prompt': 'Period comparison',
                'is_demo': False,
                'title': (
                    f"{baseline.get('label') or baseline_manifest.get('label') or 'Baseline'}"
                    f" vs {current.get('label') or current_manifest.get('label') or 'Current'}"
                ),
                'created_at': (
                    created.strftime('%Y-%m-%d %H:%M UTC')
                    if created else 'Unknown time'
                ),
                'duration_seconds': duration_seconds,
                'manifest': manifest,
                'audit_available': bool(
                    (baseline_manifest.get('content_sha256'))
                    and (current_manifest.get('content_sha256'))
                ),
                'analyzed_rows': (
                    f"{baseline_manifest.get('analyzed_rows', 0)} / "
                    f"{current_manifest.get('analyzed_rows', 0)}"
                ) if manifest_inputs else None,
                'column_count': (
                    f"{baseline_manifest.get('column_count', 0)} / "
                    f"{current_manifest.get('column_count', 0)}"
                ) if manifest_inputs else None,
                'insight_count': None,
                'statistical_test_count': (
                    (manifest.get('comparison') or {}).get('tested_metric_count')
                    or ((manifest.get('comparison') or {}).get('counts') or {}).get(
                        'tested_metrics'
                    )
                ),
                'dataset_sha256': None,
                'result_url': (
                    url_for('vibedash.analysis_job_result', job_id=job['id'])
                    if job['status'] == 'completed' and job.get('session_id')
                    else None
                ),
                'manifest_url': (
                    url_for('vibedash.analysis_job_manifest', job_id=job['id'])
                    if job['status'] == 'completed' and manifest
                    else None
                ),
            }

        return {
            'id': job['id'],
            'short_id': job['id'][:10],
            'status': job['status'],
            'filename': payload.get('filename') or 'dataset.csv',
            'prompt': payload.get('prompt') or 'Analysis request',
            'is_demo': bool(payload.get('demo_dataset')),
            'title': (
                manifest_specification.get('title')
                or payload.get('filename')
                or 'Analysis'
            ),
            'created_at': (
                created.strftime('%Y-%m-%d %H:%M UTC')
                if created else 'Unknown time'
            ),
            'duration_seconds': duration_seconds,
            'manifest': manifest,
            'audit_available': bool(manifest_dataset.get('content_sha256')),
            'analyzed_rows': manifest_dataset.get('analyzed_rows'),
            'column_count': manifest_dataset.get('column_count'),
            'insight_count': manifest_evidence.get('insight_count'),
            'statistical_test_count': manifest_evidence.get(
                'statistical_test_count'
            ),
            'dataset_sha256': manifest_dataset.get('content_sha256'),
            'result_url': (
                url_for('vibedash.analysis_job_result', job_id=job['id'])
                if job['status'] == 'completed' and job.get('session_id')
                else None
            ),
            'manifest_url': (
                url_for('vibedash.analysis_job_manifest', job_id=job['id'])
                if job['status'] == 'completed' and manifest
                else None
            ),
        }


    @vibedash_bp.before_request
    def cleanup_runtime_artifacts():
        """Apply the configured retention window before serving VibeDash."""
        result = cleanup_expired_artifacts(
            current_app.config['UPLOAD_FOLDER'],
            current_app.config['VIBEDASH_RETENTION_HOURS'],
        )
        removed = sum(
            result[key]
            for key in (
                'removed_sessions',
                'removed_uploads',
                'removed_exports',
            )
        )
        if removed:
            current_app.logger.info(
                "Expired VibeDash artifacts removed",
                extra={
                    "event": "vibedash_retention_cleanup",
                    **result,
                },
            )
        if result['errors']:
            current_app.logger.warning(
                "VibeDash artifact cleanup completed with errors",
                extra={
                    "event": "vibedash_retention_cleanup_error",
                    **result,
                },
            )

        store = _analysis_job_store()
        stale_job_records = store.fail_stale_running_jobs(
            current_app.config['VIBEDASH_JOB_TIMEOUT_SECONDS']
        )
        # A process restart can leave a comparison job in running state while
        # its worker is gone.  Remove both temporary inputs as part of the
        # stale-job transition instead of waiting for retention cleanup.
        for stale_job in stale_job_records:
            _cleanup_comparison_inputs(
                _comparison_payload_paths(stale_job.get('payload'))
            )
        removed_jobs = store.purge_terminal(
            current_app.config['VIBEDASH_RETENTION_HOURS']
        )
        removed_decisions = _decision_case_store().purge_terminal(
            current_app.config['VIBEDASH_DECISION_RETENTION_DAYS']
        )
        if stale_job_records:
            current_app.logger.warning(
                "Interrupted VibeDash jobs marked as failed",
                extra={"event": "vibedash_jobs_interrupted"},
            )
        if removed_jobs:
            current_app.logger.info(
                "Expired VibeDash jobs removed",
                extra={"event": "vibedash_jobs_retention_cleanup"},
            )
        if removed_decisions:
            current_app.logger.info(
                "Expired closed decision cases removed",
                extra={"event": "vibedash_decisions_retention_cleanup"},
            )

        application = current_app._get_current_object()
        jobs = store.list_for_scope(
            _analysis_scope_id(),
            limit=MAX_HISTORY_JOBS,
        )
        for job in jobs:
            if job['status'] == 'queued':
                analysis_job_dispatcher.submit(
                    application,
                    job['id'],
                    _process_analysis_job,
                )


    @vibedash_bp.route('/')
    def index():
        """Главная страница VibeDash"""
        # Проверяем доступность Ollama
        ollama_available = is_ollama_available()
        
        # Предустановленные промпты
        preset_prompts = {
            "saas_review": "Review weekly SaaS performance: compare revenue, customer count and churn across periods and available segments. Check data quality and show supporting numbers and limitations. Identify what needs investigation before making a business decision.",
            "sales": ("В каком регионе самая высокая выручка?" if page_language() == "ru"
                      else "Which region has the highest total revenue?"),
            "finance": "Show total income and expenses, their difference and weekly trends. Identify the largest expense categories, include a department filter, and flag unusual values for review.",
            "real_estate": "Real-estate listing analysis: median price by city, distribution by rooms, time trend by posting date (W), filter by city, show top 10 streets by average price."
        }
        
        # Resolve account state before minting VibeDash CSRF tokens.  Invalid
        # or deleted account identities rotate those keys and must not leave
        # stale tokens in the rendered forms.
        account = _current_account()
        return render_template('vibedash_landing.html',
                             preset_prompts=preset_prompts,
                             demo_prompt=DEMO_PROMPT,
                             retention_hours=current_app.config['VIBEDASH_RETENTION_HOURS'],
                             upload_accept=SUPPORTED_ACCEPT,
                             pilot_csrf_token=_decision_csrf_token(),
                             auth_csrf_token=_auth_csrf_token(),
                             account=account,
                             forecast_model_storage_available=bool(account and storage_settings(current_app.config)),
                             ollama_available=ollama_available)


    @vibedash_bp.route('/register', methods=['GET', 'POST'])
    def register():
        """Create a pilot account and establish its durable analysis scope."""
        if request.method == 'GET':
            return _render_auth('register')
        if not _valid_auth_csrf_token(request.form.get('csrf_token')):
            return _render_auth('register', error='This form has expired. Please try again.', status=400)
        email = request.form.get('email', '')
        password = request.form.get('password', '')
        store = _account_store()
        if store is None:
            return _render_auth('register', error='Account storage is temporarily unavailable.', status=503)
        try:
            account = store.register(
                email,
                password,
                credential_secret=current_app.secret_key,
            )
        except AccountValidationError as error:
            return _render_auth('register', error=str(error), status=400)
        except Exception:
            current_app.logger.warning(
                'VibeDash account registration failed',
                extra={'event': 'vibedash_account_registration_failed'},
            )
            return _render_auth('register', error='Account storage is temporarily unavailable.', status=503)
        if account is None:
            return _render_auth(
                'register',
                error='Unable to create an account with those details.',
                status=400,
            )
        if not _establish_account(account):
            return _render_auth(
                'register', error='Account storage is temporarily unavailable.', status=503
            )
        flash('Your pilot account is ready.', 'success')
        return redirect(url_for('vibedash.index'))


    @vibedash_bp.route('/login', methods=['GET', 'POST'])
    def login():
        """Authenticate a pilot account without disclosing account existence."""
        if request.method == 'GET':
            return _render_auth('login')
        if not _valid_auth_csrf_token(request.form.get('csrf_token')):
            return _render_auth('login', error='This form has expired. Please try again.', status=400)
        store = _account_store()
        if store is None:
            return _render_auth('login', error='Login is temporarily unavailable.', status=503)
        try:
            account = store.authenticate(
                request.form.get('email', ''),
                request.form.get('password', ''),
                credential_secret=current_app.secret_key,
            )
        except Exception:
            current_app.logger.warning(
                'VibeDash account login failed',
                extra={'event': 'vibedash_account_login_failed'},
            )
            return _render_auth('login', error='Login is temporarily unavailable.', status=503)
        if account is None:
            return _render_auth('login', error='Email or password is incorrect.', status=401)
        if not _establish_account(account):
            return _render_auth(
                'login', error='Login is temporarily unavailable.', status=503
            )
        flash('Welcome back.', 'success')
        return redirect(url_for('vibedash.index'))


    @vibedash_bp.route('/recover', methods=['GET', 'POST'])
    def recover_account():
        """Recover a pilot account with a previously issued one-time code."""
        if request.method == 'GET':
            return _render_auth('recover')
        if not _valid_auth_csrf_token(request.form.get('csrf_token')):
            return _render_auth('recover', error='This form has expired. Please try again.', status=400)
        new_password = request.form.get('new_password', '')
        confirmation = request.form.get('new_password_confirmation', '')
        if new_password != confirmation:
            return _render_auth('recover', error='New passwords do not match.', status=400)
        store = _account_store()
        if store is None:
            return _render_auth('recover', error='Account recovery is temporarily unavailable.', status=503)
        try:
            account = store.recover_account(
                request.form.get('email', ''),
                request.form.get('recovery_code', ''),
                new_password,
                credential_secret=current_app.secret_key,
            )
        except AccountValidationError as error:
            return _render_auth('recover', error=str(error), status=400)
        except Exception:
            current_app.logger.warning(
                'VibeDash account recovery failed',
                extra={'event': 'vibedash_account_recovery_failed'},
            )
            return _render_auth('recover', error='Account recovery is temporarily unavailable.', status=503)
        if account is None:
            return _render_auth(
                'recover',
                error='The email, recovery code, or account state is invalid.',
                status=401,
            )
        if not _establish_account(account):
            flash('Your password was reset. Please sign in with the new password.', 'success')
            return redirect(url_for('vibedash.login'))
        flash('Your password was reset. Other signed-in browsers must sign in again.', 'success')
        return redirect(url_for('vibedash.index'))


    @vibedash_bp.post('/logout')
    def logout():
        """End the account session; a fresh guest scope is created later."""
        if not _valid_auth_csrf_token(request.form.get('csrf_token')):
            return 'This form has expired. Please try again.', 400
        _rotate_vibedash_identity()
        _auth_csrf_token()
        _decision_csrf_token()
        flash('You are signed out. Guest analyses remain browser-scoped.', 'success')
        return redirect(url_for('vibedash.index'))


    def _render_account_settings(account, *, error=None, success=None, status=200,
                                 forecast_run=None, forecast_outcome=None, actuals_error=None,
                                 correction_error=None, candidate_review_error=None):
        security_activity = []
        security_activity_unavailable = False
        try:
            store = _account_store()
            if store is None:
                raise RuntimeError('account store is unavailable')
            security_activity = store.list_security_events(account['id'], limit=20)
        except Exception:
            security_activity_unavailable = True
        saved_models = []
        model_storage = storage_settings(current_app.config)
        model_list_unavailable = False
        saved_forecasts = []
        saved_series = []
        forecast_list_unavailable = False
        if model_storage is not None:
            try:
                model_store = ForecastModelStore(**model_storage)
                scope = account_scope_id(account['id'], current_app.secret_key)
            except Exception:
                model_list_unavailable = forecast_list_unavailable = True
            else:
                try:
                    saved_models = model_store.list_for_scope(scope, include_input_contract=True)
                except Exception:
                    model_list_unavailable = True
                try:
                    saved_forecasts = model_store.list_forecasts(scope)
                    saved_series = model_store.list_series(scope)
                except Exception:
                    forecast_list_unavailable = True
        rendered = render_template(
            'vibedash_account.html',
            account=account,
            security_activity=security_activity,
            security_activity_unavailable=security_activity_unavailable,
            model_storage_available=model_storage is not None,
            saved_models=saved_models,
            model_list_unavailable=model_list_unavailable,
            forecast_run=forecast_run,
            forecast_retention_days=FORECAST_RETENTION_DAYS,
            saved_forecasts=saved_forecasts,
            saved_series=saved_series,
            forecast_list_unavailable=forecast_list_unavailable,
            forecast_outcome=forecast_outcome,
            actuals_error=actuals_error,
            correction_error=correction_error,
            candidate_review_error=candidate_review_error,
            auth_csrf_token=_auth_csrf_token(),
            error=error,
            success=success,
            **_account_billing_view(account),
        )
        response = make_response(rendered, status)
        _set_account_private_headers(response)
        if forecast_run is not None or forecast_outcome is not None:
            response.headers['Content-Security-Policy'] = (
                "default-src 'none'; style-src 'self'; form-action 'self'; "
                "base-uri 'none'; frame-ancestors 'none'"
            )
        return response


    def _account_export_error(status):
        """Return a deliberately content-free account-export error response."""
        message = (
            'The account export is too large to prepare.'
            if status == 413
            else 'The account export is temporarily unavailable.'
        )
        response = make_response(jsonify(error=message), status)
        _set_account_export_headers(response)
        return response


    def _set_account_private_headers(response):
        response.headers['Cache-Control'] = 'private, no-store'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Referrer-Policy'] = 'no-referrer'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['X-Frame-Options'] = 'DENY'


    def _set_account_export_headers(response, *, account_id=None):
        """Apply the private, download-only policy for account exports."""
        _set_account_private_headers(response)
        response.headers['Content-Security-Policy'] = "default-src 'none'; sandbox"
        if account_id is not None:
            response.headers['Content-Type'] = 'application/json; charset=utf-8'
            response.headers['Content-Disposition'] = (
                'attachment; filename="data-prism-account-export-'
                f'{account_id[:12]}.json"'
            )
        return response


    def _account_export_failure_status(error):
        """Map only explicit bounded-input failures to HTTP 413."""
        if isinstance(error, AccountExportTooLargeError):
            return 413
        return 500


    @vibedash_bp.post('/account/models/<model_id>/export.json')
    def forecast_model_export(model_id):
        """Download only a retained model owned by the authenticated account."""
        account = _current_account()
        settings = storage_settings(current_app.config)
        status = 404
        if account is not None and settings is not None and JOB_ID_PATTERN.fullmatch(model_id):
            if not _valid_auth_csrf_token(request.form.get('csrf_token')):
                status = 400
            else:
                try:
                    model = ForecastModelStore(**settings).get(
                        account_scope_id(account['id'], current_app.secret_key), model_id,
                    )
                    if model is not None:
                        serialized = json.dumps(model, ensure_ascii=False, sort_keys=True,
                                                separators=(',', ':'), allow_nan=False).encode('utf-8')
                        response = make_response(serialized)
                        _set_account_export_headers(response)
                        response.headers['Content-Type'] = 'application/json; charset=utf-8'
                        response.headers['Content-Disposition'] = f'attachment; filename="{model_id}.forecast-model.json"'
                        return response
                except ScopeClosedError:
                    pass
                except Exception:
                    status = 503
        response = make_response(jsonify(error='Saved model is unavailable.'), status)
        _set_account_export_headers(response)
        return response


    @vibedash_bp.post('/account/models/<model_id>/predict')
    def forecast_model_predict(model_id):
        """Run a forecast on explicitly extended history, with separate opt-in saving."""
        account = _current_account()
        settings = storage_settings(current_app.config)

        def unavailable(status=404):
            response = make_response(jsonify(error='Saved model is unavailable.'), status)
            _set_account_private_headers(response)
            return response

        if account is None or settings is None or not JOB_ID_PATTERN.fullmatch(model_id):
            return unavailable()
        scope = account_scope_id(account['id'], current_app.secret_key)
        origin = ''

        def show_run(status=200, **result):
            return _render_account_settings(
                account, status=status, forecast_run={'model_id': model_id, 'origin': origin, **result},
            )

        try:
            store = ForecastModelStore(**settings)
            if store.get_summary(scope, model_id) is None:
                return unavailable()
            if request.content_length is not None and request.content_length > MAX_HISTORY_REQUEST_BYTES:
                raise ForecastHistoryTooLarge('The history CSV must be no larger than 2 MiB.')
            tokens = request.form.getlist('csrf_token')
            if len(tokens) != 1 or not _valid_auth_csrf_token(tokens[0]):
                return show_run(400, error='This form has expired. Reload Account settings and try again.')
            dates = request.form.getlist('forecast_origin')
            try:
                if len(dates) != 1:
                    raise ValueError('One date is required.')
                origin = validate_forecast_date(dates[0]).isoformat()
            except ValueError:
                raise ForecastHistoryError('Enter one valid issue date in YYYY-MM-DD format.', field='origin') from None
            if request.form.getlist('history_available') != ['yes']:
                raise ForecastHistoryError('Confirm that the observations were available by the chosen issue date.',
                                           field='availability')
            consent = request.form.getlist('retain_forecast')
            if consent not in ([], ['yes']):
                raise ForecastOutcomeError('Choose whether to save the forecast using the checkbox.')
            series_choice = series_from_form(request.form, retain=bool(consent))
            files = request.files.getlist('history_csv')
            if len(files) != 1:
                raise ForecastHistoryError('Choose one UTF-8 CSV file with the full updated history.')
            try:
                history = load_prediction_history(files[0])
            finally:
                files[0].close()
            prediction = store.predict(scope, model_id, history=history, forecast_origin=origin,
                                       require_new_history=True, retain_forecast=bool(consent),
                                       series_choice=series_choice)
        except (ScopeClosedError, ForecastModelNotFound):
            return unavailable()
        except (ForecastHistoryTooLarge, RequestEntityTooLarge):
            return show_run(413, error='The history CSV must be no larger than 2 MiB.', field='history')
        except ForecastHistoryError as error:
            return show_run(422, error=str(error), field=error.field)
        except ForecastSeriesError as error:
            return show_run(422, error=str(error), field='series')
        except ForecastOutcomeError as error:
            return show_run(422, error=str(error), field='retention')
        except Exception:
            current_app.logger.warning(
                'Saved forecast model prediction unavailable',
                extra={'event': 'forecast_model_prediction_unavailable'},
            )
            return unavailable(503)
        if prediction['status'] != 'ok':
            return show_run(422, error='The model or its baseline produced negative counts. No forecast is shown.')
        return show_run(prediction=prediction)


    @vibedash_bp.route('/account/forecasts/<prediction_id>', methods=['GET', 'POST'])
    @vibedash_bp.post('/account/forecasts/<prediction_id>/correct', endpoint='forecast_outcome_correct')
    @vibedash_bp.post('/account/forecasts/<prediction_id>/review', endpoint='forecast_candidate_review')
    def forecast_outcome(prediction_id):
        account = _current_account()
        settings = storage_settings(current_app.config)

        def unavailable(status=404):
            response = make_response(jsonify(error='Saved forecast is unavailable.'), status)
            _set_account_private_headers(response)
            return response

        if account is None or settings is None or not JOB_ID_PATTERN.fullmatch(prediction_id):
            return unavailable()
        scope = account_scope_id(account['id'], current_app.secret_key)
        is_correction = request.endpoint == 'vibedash.forecast_outcome_correct'
        is_review = request.endpoint == 'vibedash.forecast_candidate_review'
        comparison = request.args.getlist('compare') if request.method != 'POST' or is_review else []
        if comparison and (len(comparison) != 1 or not re.fullmatch(r'[0-9a-f]{64}', comparison[0])):
            return unavailable()
        if is_review and not comparison:
            return unavailable()
        compare_to = comparison[0] if comparison else None

        def form_error(message, status, field=None):
            if is_review:
                context = {'candidate_review_error': message}
            elif is_correction:
                context = {'correction_error': {'message': message, 'field': field}}
            else:
                context = {'actuals_error': message}
            return _render_account_settings(account, forecast_outcome=forecast, status=status, **context)

        try:
            store = ForecastModelStore(**settings)
            forecast = store.get_forecast(scope, prediction_id, compare_to=compare_to)
            if forecast is None or (comparison and forecast['series_label'] is None):
                return unavailable()
            if request.method != 'POST':
                return _render_account_settings(account, forecast_outcome=forecast)
            if is_review:
                if request.mimetype != 'application/x-www-form-urlencoded':
                    return form_error('Use the comparison form to record a decision.', 422)
                if request.content_length is not None and request.content_length > 8192:
                    return form_error('The review form is too large.', 413)
            elif is_correction:
                if request.mimetype != 'application/x-www-form-urlencoded':
                    return form_error('Use the correction form to submit a revised actual.', 422)
                if request.content_length is not None and request.content_length > 8192:
                    return form_error('The correction form is too large.', 413)
            elif request.content_length is not None and request.content_length > MAX_ACTUALS_REQUEST_BYTES:
                raise ForecastActualsTooLarge('Use an actuals CSV of at most 16 KiB.')
            tokens = request.form.getlist('csrf_token')
            if len(tokens) != 1 or not _valid_auth_csrf_token(tokens[0]):
                return form_error('This form has expired. Reload the forecast and try again.', 400)
            if is_review:
                updated = store.get_forecast(scope, prediction_id, compare_to=compare_to,
                                             candidate_review=candidate_review_from_form(request.form))
            elif is_correction:
                updated = store.get_forecast(scope, prediction_id, correction=correction_from_form(request.form))
            else:
                files = request.files.getlist('actuals_csv')
                if len(files) != 1:
                    raise ForecastOutcomeError('Choose one CSV file containing daily actuals.')
                try:
                    actuals = load_actuals(files[0])
                finally:
                    files[0].close()
                updated = store.get_forecast(scope, prediction_id, actuals=actuals)
            if updated is None:
                return unavailable()
        except ScopeClosedError:
            return unavailable()
        except (ForecastActualsTooLarge, RequestEntityTooLarge):
            if is_review:
                return form_error('The review form is too large.', 413)
            message = 'The correction form is too large.' if is_correction else 'Use an actuals CSV of at most 16 KiB.'
            return form_error(message, 413)
        except ForecastCandidateReviewError as error:
            return form_error(str(error), error.status)
        except ForecastCorrectionError as error:
            return form_error(str(error), error.status, error.field)
        except ForecastOutcomeError as error:
            return form_error(str(error), 422)
        except Exception:
            current_app.logger.warning('Saved forecast outcomes unavailable',
                                       extra={'event': 'forecast_outcomes_unavailable'})
            return unavailable(503)
        if is_correction:
            flash('Actual correction saved. Forecast errors reflect the latest actuals.', 'success')
        if is_review:
            flash('Model review recorded.', 'success')
        response = redirect(url_for('vibedash.forecast_outcome', prediction_id=prediction_id,
                                    compare=compare_to, _anchor='forecast-quality'), code=303)
        _set_account_private_headers(response)
        return response


    @vibedash_bp.post('/account/export.json')
    def account_export():
        """Download the bounded, aggregate account-owned history in memory."""
        account = _current_account()
        if account is None:
            return redirect(url_for('vibedash.login'))
        if not _valid_auth_csrf_token(request.form.get('csrf_token')):
            return _account_export_error(400)

        try:
            # Keep authorization entirely scope-derived.  No account, scope,
            # job, or decision identifiers are accepted from the request.
            # Derive the scope from the account already authenticated for this
            # request.  Re-authenticating here could fail transiently and make
            # the helper fall back to a guest scope while still exporting the
            # authenticated account envelope.
            scope_id = account_scope_id(account['id'], current_app.secret_key)
            account_store = _account_store()
            if account_store is None:
                raise RuntimeError('account store is unavailable')
            job_store = _analysis_job_store()
            case_store = _decision_case_store()
            # Use the same lock order as deletion: account fence first, then
            # analysis-scope fence.  This prevents a successful export from
            # being assembled after the account has been deleted and avoids
            # a process-local lock inversion with delete_account_with_cleanup.
            with account_store.deletion_lock(account['id']):
                security_events = account_store.list_security_events(
                    account['id'],
                    limit=MAX_ACCOUNT_EXPORT_SECURITY_EVENTS,
                )

                def build_export(connection):
                    jobs, jobs_truncated = job_store.list_for_scope_page(
                        scope_id,
                        limit=MAX_ACCOUNT_EXPORT_JOBS,
                        connection=connection,
                    )
                    cases, cases_truncated = case_store.list_for_scope_page(
                        scope_id,
                        limit=MAX_ACCOUNT_EXPORT_CASES,
                        connection=connection,
                    )
                    document = build_account_export(
                        account,
                        jobs,
                        jobs_truncated=jobs_truncated,
                        decision_cases=cases,
                        decisions_truncated=cases_truncated,
                        security_events=security_events,
                    )
                    return serialize_account_export(document)

                serialized = job_store.run_if_scope_open(
                    scope_id,
                    build_export,
                )
            if not isinstance(serialized, (str, bytes)):
                raise TypeError('account export serializer returned an invalid value')
        except Exception as error:
            # Deliberately do not log this exception: builder errors may carry
            # account-owned fields or implementation details.
            return _account_export_error(_account_export_failure_status(error))

        _audit('account_exported', {'security_events': len(security_events)}, scope_id=scope_id)
        response = make_response(serialized)
        _set_account_export_headers(response, account_id=account['id'])
        return response


    @vibedash_bp.route('/account/delete', methods=['POST'])
    def account_delete():
        """Delete the authenticated account and its safely owned VibeDash data."""
        account = _current_account()
        if account is None:
            return redirect(url_for('vibedash.login'))
        if not _valid_auth_csrf_token(request.form.get('csrf_token')):
            return _render_account_settings(
                account,
                error='This form has expired. Please try again.',
                status=400,
            )
        if request.form.get('delete_confirmation') != 'DELETE':
            return _render_account_settings(
                account,
                error='Type DELETE exactly to confirm account deletion.',
                status=400,
            )

        password = request.form.get('current_password', '')
        store = _account_store()
        if store is None:
            return _render_account_settings(
                account,
                error='Account deletion is temporarily unavailable. Please try again.',
                status=503,
            )
        billing_store = _billing_store()
        if billing_store is not None:
            try:
                billing_scope = account_scope_id(account['id'], current_app.secret_key)
                running = _subscription_active(billing_store.subscription(billing_scope))
            except Exception:
                running = True  # never delete an account whose subscription state is unknown
            if running:
                return _render_account_settings(
                    account,
                    error='Cancel the paid subscription first (link under Plan), then delete the account. '
                          'Otherwise the card would keep being charged for an account that no longer exists.',
                    status=409,
                )

        try:
            scope_id = account_scope_id(account['id'], current_app.secret_key)
            pilot_scope_token = scope_token(scope_id, current_app.secret_key)

            def cleanup_scope():
                def cleanup_artifacts(jobs):
                    # Unknown foreign payloads mean an upload cannot be proven
                    # safe to remove.  Fail closed while the scope transaction is
                    # still rollback-able, allowing a later retry.
                    if getattr(jobs, 'foreign_scope_payloads_unknown', False):
                        raise AccountArtifactCleanupError(
                            'Account artifact cleanup could not establish artifact ownership.'
                        )
                    return purge_account_artifacts(
                        scope_id,
                        jobs,
                        upload_dir=current_app.config['UPLOAD_FOLDER'],
                        protected_upload_names=getattr(
                            jobs, 'foreign_scope_upload_filenames', ()
                        ),
                    )

                return _analysis_job_store().erase_scope_if_idle(
                    scope_id,
                    pilot_scope_token=pilot_scope_token,
                    artifact_cleanup=cleanup_artifacts,
                )

            deleted = store.delete_account_with_cleanup(
                account['id'],
                password,
                cleanup_scope,
            )
        except ScopeHasActiveJobsError:
            return _render_account_settings(
                account,
                error='Account deletion is blocked while analysis jobs are still running. Please retry when they finish.',
                status=409,
            )
        except Exception:
            # Do not log this exception: cleanup failures can contain paths or
            # persisted account-owned metadata.  The durable account transaction
            # rolls back on callback failure, making this safely retryable.
            return _render_account_settings(
                account,
                error='Account deletion is incomplete. Please try again.',
                status=503,
            )
        if not deleted:
            return _render_account_settings(
                account,
                error='The current password or account state is invalid.',
                status=400,
            )

        _audit('account_deleted', {}, scope_id=scope_id)
        if billing_store is not None:
            try:
                billing_store.forget(scope_id)
            except Exception:
                current_app.logger.warning('Billing records of a deleted account remain',
                                           extra={'event': 'billing_forget_failed'})
        _rotate_vibedash_identity()
        _auth_csrf_token()
        _decision_csrf_token()
        flash('Your pilot account was deleted.', 'success')
        return redirect(url_for('vibedash.index'))


    @vibedash_bp.route('/account', methods=['GET'])
    def account_settings():
        """Show the authenticated pilot account settings."""
        account = _current_account()
        if account is None:
            return redirect(url_for('vibedash.login'))
        return _render_account_settings(account)


    @vibedash_bp.post('/account/recovery-codes')
    def account_recovery_codes():
        """Issue a replacement recovery-code set after re-authentication."""
        account = _current_account()
        if account is None:
            return redirect(url_for('vibedash.login'))
        if not _valid_auth_csrf_token(request.form.get('csrf_token')):
            return _render_account_settings(
                account,
                error='This form has expired. Please try again.',
                status=400,
            )
        store = _account_store()
        if store is None:
            return _render_account_settings(
                account,
                error='Recovery codes are temporarily unavailable.',
                status=503,
            )
        try:
            codes = store.generate_recovery_codes(
                account['id'],
                request.form.get('current_password', ''),
            )
        except Exception:
            current_app.logger.warning(
                'VibeDash recovery-code generation failed',
                extra={'event': 'vibedash_recovery_codes_failed'},
            )
            return _render_account_settings(
                account,
                error='Recovery codes are temporarily unavailable.',
                status=503,
            )
        if codes is None:
            return _render_account_settings(
                account,
                error='The current password or account state is invalid.',
                status=400,
            )
        response = make_response(
            render_template(
                'vibedash_recovery_codes.html',
                account=account,
                recovery_codes=codes,
            )
        )
        response.headers['Cache-Control'] = 'private, no-store'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Referrer-Policy'] = 'no-referrer'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['X-Frame-Options'] = 'DENY'
        response.headers['Content-Security-Policy'] = (
            "default-src 'none'; style-src 'self'; base-uri 'none'; "
            "form-action 'none'; frame-ancestors 'none'"
        )
        return response


    @vibedash_bp.route('/account/password', methods=['POST'])
    def account_password():
        """Change the authenticated account password with CSRF protection."""
        account = _current_account()
        if account is None:
            return redirect(url_for('vibedash.login'))
        if not _valid_auth_csrf_token(request.form.get('csrf_token')):
            return _render_account_settings(
                account,
                error='This form has expired. Please try again.',
                status=400,
            )

        current_password = request.form.get('current_password', '')
        new_password = request.form.get('new_password', '')
        confirmation = request.form.get('new_password_confirmation', '')
        if new_password != confirmation:
            return _render_account_settings(
                account,
                error='New passwords do not match.',
                status=400,
            )
        store = _account_store()
        if store is None:
            return _render_account_settings(
                account,
                error='Password change is temporarily unavailable.',
                status=503,
            )
        try:
            changed = store.change_password(
                account['id'],
                current_password,
                new_password,
                credential_secret=current_app.secret_key,
            )
        except AccountValidationError as error:
            # Password policy failures are intentionally explicit; current
            # password and lockout failures below remain generic.
            return _render_account_settings(account, error=str(error), status=400)
        except Exception:
            current_app.logger.warning(
                'VibeDash password change failed',
                extra={'event': 'vibedash_account_password_change_failed'},
            )
            return _render_account_settings(
                account,
                error='Password change is temporarily unavailable.',
                status=503,
            )
        if changed is None:
            return _render_account_settings(
                account,
                error='The current password or account state is invalid.',
                status=400,
            )
        if not _establish_account(changed):
            # The password hash has already rotated, so the old credential is
            # no longer usable.  Do not render the old account record with a
            # stale identity; send the browser through a clean login instead.
            flash('Your password was changed. Please sign in again.', 'success')
            return redirect(url_for('vibedash.login'))
        flash('Your password was changed. Other signed-in browsers must sign in again.', 'success')
        return redirect(url_for('vibedash.account_settings'))


    @vibedash_bp.get('/history')
    def analysis_history():
        """Show recent analysis jobs owned by this signed VibeDash scope."""
        jobs = _analysis_job_store().list_for_scope(
            _analysis_scope_id(),
            limit=MAX_HISTORY_JOBS,
        )
        return render_template(
            'vibedash_history.html',
            jobs=[_history_entry(job) for job in jobs],
            retention_hours=current_app.config['VIBEDASH_RETENTION_HOURS'],
        )


    @vibedash_bp.get('/decisions')
    def decision_cases():
        """Show evidence-linked decisions for this signed VibeDash scope."""
        scope_id = _analysis_scope_id()
        list_limit = min(
            current_app.config['VIBEDASH_MAX_DECISION_CASES_PER_SCOPE'],
            MAX_DECISION_CASES,
        )
        store = _decision_case_store()
        cases = store.list_for_scope(
            scope_id,
            limit=list_limit,
        )
        queue = _decision_queue(cases, default_view='active')
        summary = _decision_workspace_summary(
            store.count_by_status(scope_id),
            scope_id,
        )
        return render_template(
            'vibedash_decisions.html',
            decision_cases=queue['items'],
            selected_case=None,
            queue_view=queue['view'],
            queue_counts=queue['counts'],
            queue_window_days=queue['window_days'],
            csrf_token=_decision_csrf_token(),
            retention_days=current_app.config[
                'VIBEDASH_DECISION_RETENTION_DAYS'
            ],
            **summary,
        )


    @vibedash_bp.get('/decisions/<case_id>')
    def decision_case_detail(case_id):
        """Open one decision case owned by this signed VibeDash scope."""
        if not DECISION_CASE_ID_PATTERN.fullmatch(case_id):
            return jsonify({'error': 'Decision case not found.'}), 404
        scope_id = _analysis_scope_id()
        store = _decision_case_store()
        decision_case = store.get(case_id, scope_id)
        if decision_case is None:
            return jsonify({'error': 'Decision case not found.'}), 404
        list_limit = min(
            current_app.config['VIBEDASH_MAX_DECISION_CASES_PER_SCOPE'],
            MAX_DECISION_CASES,
        )
        cases = store.list_for_scope(
            scope_id,
            limit=list_limit,
        )
        queue = _decision_queue(cases, default_view='all')
        summary = _decision_workspace_summary(
            store.count_by_status(scope_id),
            scope_id,
        )
        selected_queue = build_decision_queue(
            [decision_case],
            view='all',
            today=datetime.now(timezone.utc).date(),
        )
        selected_view = _decision_case_view(selected_queue['items'][0])
        return render_template(
            'vibedash_decisions.html',
            decision_cases=queue['items'],
            selected_case=selected_view,
            queue_view=queue['view'],
            queue_counts=queue['counts'],
            queue_window_days=queue['window_days'],
            csrf_token=_decision_csrf_token(),
            retention_days=current_app.config[
                'VIBEDASH_DECISION_RETENTION_DAYS'
            ],
            **summary,
        )


    @vibedash_bp.post('/decisions/pilot-receipt.json')
    def pilot_evidence_receipt():
        """Download an aggregate-only receipt for the current signed scope."""
        if not _valid_decision_csrf_token(request.form.get('csrf_token')):
            response = make_response(
                jsonify(error='This form has expired. Please try again.'),
                400,
            )
            return _set_pilot_receipt_headers(response)

        scope_id = _analysis_scope_id()
        generated_at = datetime.now(timezone.utc)
        job_store = _analysis_job_store()
        case_store = _decision_case_store()

        def build_receipt(connection):
            outcome_summary = build_decision_outcome_summary(
                case_store.count_by_status(scope_id, connection=connection)
            )
            value_summary = build_scope_value_feedback(
                current_app.config['VIBEDASH_JOB_STORE_PATH'],
                scope_token(scope_id, current_app.secret_key),
                connection=connection,
            )
            document = build_pilot_evidence_receipt(
                outcome_summary,
                value_summary,
                service_version=current_app.config['SERVICE_VERSION'],
                decision_retention_days=current_app.config[
                    'VIBEDASH_DECISION_RETENTION_DAYS'
                ],
                generated_at=generated_at,
            )
            return serialize_pilot_evidence_receipt(document)

        try:
            serialized = job_store.run_if_scope_open(scope_id, build_receipt)
        except ScopeClosedError:
            response = make_response(
                jsonify(error='This VibeDash scope is no longer available.'),
                409,
            )
            return _set_pilot_receipt_headers(response)
        except PilotReceiptError:
            response = make_response(
                jsonify(error='The pilot evidence receipt is unavailable.'),
                500,
            )
            return _set_pilot_receipt_headers(response)
        except Exception:
            current_app.logger.exception(
                'Pilot evidence receipt could not be generated',
                extra={'event': 'vibedash_pilot_receipt_failed'},
            )
            response = make_response(
                jsonify(error='The pilot evidence receipt is unavailable.'),
                500,
            )
            return _set_pilot_receipt_headers(response)

        response = make_response(serialized)
        return _set_pilot_receipt_headers(
            response,
            generated_date=generated_at.date().isoformat(),
        )


    @vibedash_bp.get('/decisions/<case_id>/review.ics')
    def decision_case_review_calendar(case_id):
        """Download an all-day calendar reminder for one owned decision case."""
        if not DECISION_CASE_ID_PATTERN.fullmatch(case_id):
            return jsonify({'error': 'Decision case not found.'}), 404
        decision_case = _decision_case_store().get(
            case_id,
            _analysis_scope_id(),
        )
        if decision_case is None:
            return jsonify({'error': 'Decision case not found.'}), 404
        try:
            calendar = build_decision_review_calendar(decision_case)
        except ValueError:
            current_app.logger.warning(
                'Decision review calendar could not be generated',
                extra={'event': 'vibedash_decision_calendar_invalid'},
            )
            return jsonify({'error': 'Decision review reminder is unavailable.'}), 409
        response = make_response(calendar)
        response.headers['Content-Type'] = 'text/calendar; charset=utf-8'
        response.headers['Content-Disposition'] = (
            f'attachment; filename="data-prism-review-{case_id[:12]}.ics"'
        )
        response.headers['Cache-Control'] = 'private, no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        return response


    @vibedash_bp.get('/decisions/<case_id>/report.html')
    def decision_case_report(case_id):
        """Download one owned decision case as a standalone HTML report."""
        if not DECISION_CASE_ID_PATTERN.fullmatch(case_id):
            return jsonify({'error': 'Decision case not found.'}), 404
        decision_case = _decision_case_store().get(
            case_id,
            _analysis_scope_id(),
        )
        if decision_case is None:
            return jsonify({'error': 'Decision case not found.'}), 404
        try:
            report = build_decision_report_context(decision_case)
        except ValueError:
            current_app.logger.warning(
                'Decision case report contract is invalid',
                extra={'event': 'vibedash_decision_report_invalid'},
            )
            return jsonify({'error': 'Decision case report is unavailable.'}), 409

        css_path = Path(current_app.static_folder or '') / 'vibedash_decision_report.css'
        try:
            report_css = css_path.read_text(encoding='utf-8')
        except (OSError, UnicodeError):
            current_app.logger.exception(
                'Decision case report stylesheet could not be read',
                extra={'event': 'vibedash_decision_report_css_failed'},
            )
            return jsonify({'error': 'The decision case report could not be exported.'}), 500
        report_css = re.sub(
            r'</style', '<\\/style', report_css, flags=re.IGNORECASE
        )
        html = render_template(
            'vibedash_decision_report.html',
            report=report,
            report_css=report_css,
        )
        response = make_response(html)
        response.headers['Content-Type'] = 'text/html; charset=utf-8'
        response.headers['Content-Disposition'] = (
            f'attachment; filename="data-prism-decision-{case_id[:12]}.html"'
        )
        response.headers['Cache-Control'] = 'private, no-store'
        response.headers['Referrer-Policy'] = 'no-referrer'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['X-Frame-Options'] = 'DENY'
        response.headers['Content-Security-Policy'] = (
            "default-src 'none'; script-src 'none'; style-src 'unsafe-inline'; "
            "style-src-attr 'none'; img-src data:; font-src 'none'; "
            "base-uri 'none'; form-action 'none'; "
            "object-src 'none'; frame-ancestors 'none';"
        )
        return response


    @vibedash_bp.get('/task-capabilities')
    def task_capabilities():
        """Public static capabilities, not a claim that a dataset is suitable."""
        return jsonify(capability_catalog())


    @vibedash_bp.get('/task-intake')
    def task_intake():
        """Read-only guidance for an explicitly selected task; no upload or fit."""
        return jsonify(assess_task_request(request.args.get('task_type'), workflow=request.args.get('workflow')))


    @vibedash_bp.post('/task-brief')
    def task_brief_review():
        """Bounded, non-retained clarification from explicit user context only."""
        if not _valid_decision_csrf_token(request.headers.get('X-CSRF-Token')):
            return jsonify({'error': 'Refresh the page before reviewing the task.'}), 400
        if not request.is_json:
            return jsonify({'error': 'Task review accepts JSON metadata only, never a file.'}), 415
        if request.content_length is not None and request.content_length > MAX_REVIEW_BYTES:
            return jsonify({'error': 'The task review exceeds its byte limit.'}), 413
        raw = request.stream.read(MAX_REVIEW_BYTES + 1)
        if len(raw) > MAX_REVIEW_BYTES:
            return jsonify({'error': 'The task review exceeds its byte limit.'}), 413
        try:
            result = review_task_brief(parse_review_json(raw))
            response = jsonify(result)
        except TaskBriefError as error:
            response = jsonify({'error': str(error), 'task_brief': error.assessment})
            response.status_code = 422
        response.headers['Cache-Control'] = 'no-store'
        return response


    @vibedash_bp.post('/forecast-plan')
    def forecast_plan_review():
        """Review request streams without creating jobs or retained working copies."""
        def reply(http_status=200, **payload):
            response = jsonify(payload)
            response.headers['Cache-Control'] = 'no-store'
            return response, http_status
        if request.content_length is not None and request.content_length > FORECAST_PLAN_MAX_BYTES:
            return reply(413, error='Forecast review accepts requests up to 16 MiB.')
        if not _valid_decision_csrf_token(request.form.get('csrf_token')):
            return reply(400, error='Refresh the page before reviewing a forecast.')
        try:
            mode, routing = resolve_analysis_task(request.form)
        except TaskAdmissionError as error:
            return reply(422, error=str(error), task_intake=error.assessment)
        if mode != 'forecast' or request.form.get('demo_dataset'):
            return reply(422, error='Upload one confirmed daily CSV for the forecast review.')
        uploads = request.files.getlist('datafile')
        if len(uploads) != 1 or not uploads[0].filename:
            return reply(400, error='One data file is required.')
        uploaded = uploads[0]
        if not is_supported_upload(_safe_upload_name(uploaded.filename)):
            return reply(400, error=UNSUPPORTED_UPLOAD_MESSAGE)
        for field in request.form:
            if len(request.form.getlist(field)) != 1:
                return reply(422, error='Provide each forecast review field once.')
        raw = uploaded.stream.read(FORECAST_PLAN_MAX_BYTES + 1)
        if len(raw) > FORECAST_PLAN_MAX_BYTES:
            return reply(413, error='Forecast review accepts requests up to 16 MiB.')
        try:
            frame = _load_vibedash_table(io.BytesIO(raw), nrows=FORECAST_MAX_ROWS + 1,
                                      max_columns=FORECAST_PLAN_MAX_COLUMNS)
        except Exception:
            return reply(422, error='Use a readable CSV with at most 512 columns for forecast review.')
        try:
            readiness = DatasetReadinessEngine(frame).assess()
            if not readiness['analysis_allowed']:
                return reply(422, error=readiness['summary'], readiness=readiness)
            semantics = validate_semantic_contract(frame, parse_semantic_contract_json(request.form.get('semantic_contract')))
            task_form = request.form.copy()
            task_form['analysis_mode'] = mode
            plan = review_forecast_plan(frame, semantics, task_form,
                                        preview_row_limit=current_app.config['MAX_ROWS_PREVIEW'])
            if routing['intent_source'] == 'explicit_task_type' and plan['selection_objective'] != 'weighted_absolute_error':
                raise ForecastTaskError('An explicit daily forecast task requires reviewed and confirmed decision criteria.')
        except (SemanticContractError, ForecastTaskError) as error:
            return reply(422, error=str(error), forecast_plan={'status': 'input_checks_failed', 'training_started': False})
        return reply(**plan)


    def _uploaded_table():
        """The uploaded file(s) as one table read by the normal reader; errors as (json, status)."""
        uploads, upload_error = _data_uploads()
        if upload_error == 'missing':
            return None, (jsonify({'error': 'A data file is required.'}), 400)
        if upload_error is not None:
            return None, (jsonify({'error': UNSUPPORTED_UPLOAD_MESSAGE}), 400)
        try:
            if len(uploads) > 1:
                combined, assembly = _combined_upload(uploads, question=request.form.get('prompt', ''),
                                                      grain=request.form.get('table_grain'))
                table = _read_vibedash_table(io.BytesIO(combined))
                table.report['assembly'] = assembly
            else:
                table = _read_vibedash_table(uploads[0][1].stream)
        except TableRelationError as error:
            return None, (jsonify({'error': relation_error_message(error)}), 422)
        except Exception:
            return None, (jsonify({'error': UNREADABLE_UPLOAD_MESSAGE}), 422)
        return table, None

    def _question_check_view(table, question):
        """Whether the question fits the table, in the page language (``src.question_check``)."""
        check = check_question_upload(table.frame, question, table_assembly=table.report.get('assembly'))
        return describe_question_check(check, page_language())

    @vibedash_bp.post('/question-check')
    def question_check():
        """Before the run: does the question fit the uploaded table, or should the page ask or stop?"""
        table, failure = _uploaded_table()
        if failure is not None:
            return failure
        if 'clarification' in request.form:
            if (len(request.files.getlist('datafile')) != 1 or table.report.get('assembly')
                    or len(request.form.getlist('semantic_contract')) > 1 or len(request.form.getlist('clarification')) != 1
                    or len(request.form.getlist('prompt')) != 1 or len(request.form['prompt']) > 4000
                    or len(request.form['clarification']) > 2048):
                return jsonify(error="Use one table, question and answer."), 422
            try:
                raw = request.form['clarification']
                reply = json.loads(raw) if raw else None
                if raw and not isinstance(reply, dict):
                    raise InvalidReply()
                if reply and not DatasetReadinessEngine(table.frame).assess()['analysis_allowed']:
                    raise InvalidReply()
                contract = (parse_semantic_contract_json(request.form['semantic_contract'])
                            if 'semantic_contract' in request.form else None)
                result = review_clarification(
                    table.frame, request.form['prompt'], page_language(), reply=reply,
                    contract=contract, row_limit=current_app.config['MAX_ROWS_PREVIEW'])
            except (InvalidReply, json.JSONDecodeError, RecursionError, SemanticContractError):
                return jsonify(error="Review the question and select a current option."), 422
            response = jsonify(result)
            response.headers['Cache-Control'] = 'no-store'
            return response
        return jsonify({'question_check': _question_check_view(table, request.form.get('prompt', ''))})

    @vibedash_bp.post('/readiness')
    def dataset_readiness():
        """Assess an uploaded table without retaining its rows."""
        uploads, upload_error = _data_uploads()
        if upload_error == 'missing':
            return jsonify({'error': 'A data file is required.'}), 400
        if upload_error is not None:
            return jsonify({'error': UNSUPPORTED_UPLOAD_MESSAGE}), 400
        try:
            if len(uploads) > 1:
                combined, assembly = _combined_upload(uploads, question=request.form.get('prompt', ''),
                                                      grain=request.form.get('table_grain'))
                table = _read_vibedash_table(io.BytesIO(combined))
                table.report['assembly'] = assembly
            else:
                table = _read_vibedash_table(uploads[0][1].stream)
            dataframe = table.frame
            report = DatasetReadinessEngine(dataframe).assess()
            semantic_contract = (
                infer_semantic_contract(dataframe)
                if report['analysis_allowed']
                else None
            )
        except SemanticContractError as error:
            return jsonify({'error': str(error)}), 422
        except TableRelationError as error:
            return jsonify({'error': relation_error_message(error)}), 422
        except Exception:
            current_app.logger.info(
                "VibeDash readiness input rejected",
                extra={"event": "vibedash_readiness_rejected"},
            )
            return jsonify({
                'error': UNREADABLE_UPLOAD_MESSAGE
            }), 422

        current_app.logger.info(
            "VibeDash readiness completed",
            extra={"event": "vibedash_readiness_completed"},
        )
        payload = {
            'readiness': report,
            'semantic_contract': semantic_contract,
            'input': table.report,
        }
        if report['analysis_allowed'] and request.form.get('prompt', '').strip():
            payload['question_check'] = _question_check_view(table, request.form.get('prompt', ''))
        return jsonify(payload)


    @vibedash_bp.route('/preview', methods=['POST'])
    def preview():
        """Предварительный просмотр дашборда"""
        try:
            mode, _routing = resolve_analysis_task(request.form)
        except TaskAdmissionError as error:
            flash(str(error), 'error')
            return redirect(url_for('vibedash.index'))
        if any(field in request.form for field in TASK_BRIEF_FORM_FIELDS):
            flash('Confirmed task briefs use the queued workflow. Enable JavaScript or submit the reviewed request to /vibedash/jobs.', 'error')
            return redirect(url_for('vibedash.index'))
        if mode != 'evidence':
            flash('Forecasting uses the queued workflow. Enable JavaScript or submit the confirmed task to /vibedash/jobs.', 'error')
            return redirect(url_for('vibedash.index'))
        upload_path = None
        try:
            # Resolve the request's owner before any upload or CPU work.  A
            # copied account cookie can become invalid while this request is
            # processing; falling back to a fresh guest scope at persistence
            # time would otherwise bypass the deleted-scope fence.
            request_scope = _analysis_scope_id()
            current_app.logger.info(
                "VibeDash preview started",
                extra={"event": "vibedash_preview_started"},
            )

            prompt = request.form.get('prompt', '').strip()
            if not prompt:
                current_app.logger.warning(
                    "VibeDash preview rejected: prompt missing",
                    extra={"event": "vibedash_preview_rejected"},
                )
                flash('Please enter a dashboard description!', 'error')
                return redirect(url_for('vibedash.index'))

            demo_dataset = request.form.get('demo_dataset', '').strip()
            reached = _limit_reached(request_scope, demo_dataset)
            if reached is not None:
                flash(_limit_message(reached), 'error')
                return redirect(url_for('vibedash.pricing'))
            upload_directory = Path(current_app.config['UPLOAD_FOLDER'])
            upload_directory.mkdir(parents=True, exist_ok=True)
            stored_filename = f"vibedash-{uuid.uuid4().hex}.csv"
            upload_path = upload_directory / stored_filename
            table_assembly = None
            data_sources = []

            if demo_dataset:
                if demo_dataset != DEMO_DATASET_ID:
                    flash('Unknown demonstration dataset.', 'error')
                    return redirect(url_for('vibedash.index'))
                filename = DEMO_FILENAME
                df = create_saas_growth_demo()
                df.to_csv(upload_path, index=False)
                current_app.logger.info(
                    "Built-in demonstration dataset generated",
                    extra={"event": "vibedash_demo_generated"},
                )
            else:
                uploads, upload_error = _data_uploads()
                if upload_error is not None:
                    current_app.logger.warning(
                        "VibeDash preview rejected: file missing",
                        extra={"event": "vibedash_preview_rejected"},
                    )
                    if upload_error == 'missing':
                        flash('No file selected!', 'error')
                    else:
                        flash(UNSUPPORTED_UPLOAD_MESSAGE, 'error')
                    return redirect(url_for('vibedash.index'))
                filename = ' + '.join(name for name, _stream in uploads)
                data_sources = verified_sources(uploads, request.form.getlist('source_receipt'))
                if len(uploads) > 1:
                    try:
                        combined, table_assembly = _combined_upload(uploads, question=prompt,
                                                                    grain=request.form.get('table_grain'), submitting=True)
                    except TableRelationError as error:
                        flash(relation_error_message(error), 'error')
                        return redirect(url_for('vibedash.index'))
                    upload_path.write_bytes(combined)
                else:
                    uploads[0][1].save(upload_path)
            current_app.logger.info(
                "VibeDash dataset loaded",
                extra={"event": "vibedash_dataset_loaded"},
            )

            analysis_result = _build_dashboard_session({
                'stored_filename': stored_filename,
                'filename': filename,
                'prompt': prompt,
                'demo_dataset': demo_dataset,
                'semantic_contract': (
                    None
                    if demo_dataset
                    else parse_semantic_contract_json(
                        request.form.get('semantic_contract')
                    )
                ),
                'table_assembly': table_assembly,
                'data_sources': data_sources,
            }, scope_id=request_scope)
            if analysis_result['truncated']:
                max_rows = current_app.config['MAX_ROWS_PREVIEW']
                selection = analysis_result['session_data']['dashboard_data']['input_report']['row_selection']
                chosen = (
                    f"the most recent rows by “{selection['time_column']}”"
                    if selection['method'] == 'latest_rows_by_time'
                    else 'a fixed random sample of rows'
                )
                flash(f'Data limited to {max_rows:,} rows for preview: {chosen}.', 'info')
                current_app.logger.info(
                    "VibeDash dataset truncated to preview limit",
                    extra={"event": "vibedash_dataset_truncated"},
                )

            # Проверяем размер файла
            file_size_mb = os.path.getsize(upload_path) / (1024 * 1024)
            if file_size_mb > 100:  # Больше 100MB
                flash(f'Large file detected ({file_size_mb:.1f}MB). Processing may take longer...', 'warning')
                current_app.logger.warning(
                    "VibeDash large dataset detected",
                    extra={"event": "vibedash_large_dataset"},
                )

            # Рендерим предварительный просмотр
            current_app.logger.info(
                "VibeDash preview completed",
                extra={"event": "vibedash_preview_completed"},
            )
            return render_template('vibedash_evidence.html',
                                 session_id=analysis_result['session_id'],
                                 viz_spec=analysis_result['viz_spec'],
                                 dashboard_data=analysis_result['session_data']['dashboard_data'],
                                 filename=filename,
                                 prompt=prompt,
                                 audit_manifest=analysis_result['manifest'],
                                 manifest_url=None)
        
        except DatasetReadinessBlocked as error:
            if upload_path is not None:
                upload_path.unlink(missing_ok=True)
            current_app.logger.info(
                "VibeDash preview blocked by dataset readiness",
                extra={"event": "vibedash_readiness_blocked"},
            )
            flash(error.report['summary'], 'error')
            return redirect(url_for('vibedash.index'))
        except SemanticContractError as error:
            if upload_path is not None:
                upload_path.unlink(missing_ok=True)
            flash(str(error), 'error')
            return redirect(url_for('vibedash.index'))
        except Exception:
            if upload_path is not None:
                upload_path.unlink(missing_ok=True)
            current_app.logger.exception(
                "VibeDash preview failed",
                extra={"event": "vibedash_preview_failed"},
            )
            flash(
                'Could not create the dashboard. Check the CSV and analysis request.',
                'error',
            )
            return redirect(url_for('vibedash.index'))


    @vibedash_bp.post('/jobs')
    def create_analysis_job():
        """Queue one bounded VibeDash analysis and return its status URL."""
        try:
            mode, task_routing = resolve_analysis_task(request.form)
        except TaskAdmissionError as error:
            return jsonify({'error': str(error), 'task_intake': error.assessment}), (422 if 'task_type' in request.form else 400)
        if mode == 'forecast' and not _valid_decision_csrf_token(request.form.get('csrf_token')):
            return jsonify({'error': 'Refresh the page before starting a forecast.'}), 400
        if any(field in request.form for field in TASK_BRIEF_FORM_FIELDS) and not _valid_decision_csrf_token(request.form.get('csrf_token')):
            return jsonify({'error': 'Refresh the page before submitting a confirmed task brief.'}), 400
        pilot_opt_in = request.form.get('pilot_metrics') == 'yes'
        if pilot_opt_in and not _valid_decision_csrf_token(request.form.get('csrf_token')):
            return jsonify({'error': 'Refresh the page before opting into pilot measurement.'}), 400
        prompt = request.form.get('prompt', '').strip()
        if not prompt:
            return jsonify({'error': 'Analysis description is required.'}), 400
        if len(prompt) > 4000:
            return jsonify({'error': 'Analysis description is too long.'}), 400
        try:
            brief_draft = prepare_task_brief(request.form, task_type=task_routing['task_type'], question=prompt)
        except TaskBriefError as error:
            return jsonify({'error': str(error), 'task_brief': error.assessment}), 422
        # Capture ownership before creating the temporary input.  If account
        # deletion commits while validation runs, the later durable insert
        # must hit that scope's fence rather than silently becoming guest
        # work after the account cookie is invalidated.
        model_choices = request.form.getlist('forecast_model_retention_days')
        keep_days = None
        if len(model_choices) > 1:
            return jsonify(error='Choose at most one model retention period.'), 422
        if model_choices and model_choices[0] != '':
            choice = model_choices[0]
            if mode != 'forecast' or re.fullmatch(r'[1-9]|[12][0-9]|30', choice) is None:
                return jsonify(error='Model saving requires a forecast and an explicit 1–30 day retention period.'), 422
            account = _current_account()
            if account is None:
                return jsonify(error='Sign in to save a model, or choose not to save it.'), 401
            if storage_settings(current_app.config) is None:
                return jsonify(error='Model saving is unavailable. Choose not to save and evaluate the forecast again.'), 503
            keep_days = int(choice)
            request_scope = account_scope_id(account['id'], current_app.secret_key)
        else:
            request_scope = _analysis_scope_id()

        demo_dataset = request.form.get('demo_dataset', '').strip()
        reached = _limit_reached(request_scope, demo_dataset)
        if reached is not None:
            return jsonify({'error': _limit_message(reached), 'allowance': reached,
                            'pricing_url': url_for('vibedash.pricing')}), 402
        upload_directory = Path(current_app.config['UPLOAD_FOLDER'])
        upload_directory.mkdir(parents=True, exist_ok=True)
        stored_filename = f"vibedash-{uuid.uuid4().hex}.csv"
        upload_path = upload_directory / stored_filename
        table_assembly = None
        data_sources = []

        if demo_dataset:
            if demo_dataset != DEMO_DATASET_ID:
                return jsonify({'error': 'Unknown demonstration dataset.'}), 400
            filename = DEMO_FILENAME
            try:
                create_saas_growth_demo().to_csv(upload_path, index=False)
            except Exception:
                upload_path.unlink(missing_ok=True)
                current_app.logger.exception(
                    "VibeDash job input could not be prepared",
                    extra={"event": "vibedash_job_input_failed"},
                )
                return jsonify({'error': 'The analysis input could not be prepared.'}), 500
        else:
            uploads, upload_error = _data_uploads()
            if upload_error == 'missing':
                return jsonify({'error': 'A data file is required.'}), 400
            if upload_error is not None:
                return jsonify({'error': UNSUPPORTED_UPLOAD_MESSAGE}), 400
            filename = ' + '.join(name for name, _stream in uploads)
            data_sources = verified_sources(uploads, request.form.getlist('source_receipt'))
            try:
                if len(uploads) > 1:
                    combined, table_assembly = _combined_upload(uploads, question=prompt,
                                                                grain=request.form.get('table_grain'), submitting=True)
                    upload_path.write_bytes(combined)
                else:
                    uploads[0][1].save(upload_path)
            except TableRelationError as error:
                upload_path.unlink(missing_ok=True)
                return jsonify({'error': relation_error_message(error)}), 422
            except Exception:
                upload_path.unlink(missing_ok=True)
                current_app.logger.exception(
                    "VibeDash job upload could not be stored",
                    extra={"event": "vibedash_job_input_failed"},
                )
                return jsonify({'error': 'The uploaded file could not be stored.'}), 500

        try:
            dataframe = _load_vibedash_table(upload_path)
            readiness = DatasetReadinessEngine(dataframe).assess()
        except Exception:
            upload_path.unlink(missing_ok=True)
            return jsonify({
                'error': UNREADABLE_UPLOAD_MESSAGE
            }), 422
        if not readiness['analysis_allowed']:
            upload_path.unlink(missing_ok=True)
            current_app.logger.info(
                "VibeDash job blocked by dataset readiness",
                extra={"event": "vibedash_readiness_blocked"},
            )
            return jsonify({
                'error': readiness['summary'],
                'readiness': readiness,
            }), 422

        try:
            semantic_contract = (
                infer_semantic_contract(dataframe, confirmed=True)
                if demo_dataset
                else validate_semantic_contract(
                    dataframe,
                    parse_semantic_contract_json(
                        request.form.get('semantic_contract')
                    ),
                )
            )
            if mode == 'forecast' and demo_dataset:
                raise ForecastTaskError('Upload your own confirmed daily series for forecasting; the fixed evidence demo is unchanged.')
            task_form = request.form.copy()
            task_form['analysis_mode'] = mode
            forecast_task = forecast_task_from_form(dataframe, semantic_contract, task_form)
            if (mode == 'forecast' and task_routing['intent_source'] == 'explicit_task_type'
                    and forecast_task.get('decision_policy') is None):
                raise ForecastTaskError('An explicit daily forecast task requires reviewed and confirmed decision criteria.')
            if forecast_task and len(dataframe) > current_app.config['MAX_ROWS_PREVIEW']:
                raise ForecastTaskError('Forecast history cannot be truncated to the dashboard preview limit.')
            if keep_days is not None and forecast_task['target_unit'] not in ('number', 'count'):
                raise ForecastTaskError('Model saving supports only number and count targets. Choose not to save this forecast.')
            task_brief = bind_task_brief(brief_draft, semantic_contract['sha256']) if brief_draft is not None else None
        except (SemanticContractError, ForecastTaskError, TaskBriefError) as error:
            upload_path.unlink(missing_ok=True)
            return jsonify({
                'error': str(error),
                'readiness': readiness,
                'semantic_contract_error': True,
            }), 422

        try:
            store = _analysis_job_store()
            job_payload = {
                'stored_filename': stored_filename, 'filename': filename,
                'prompt': prompt, 'demo_dataset': demo_dataset, 'semantic_contract': semantic_contract,
                'task_routing': task_routing,
            }
            if forecast_task:
                job_payload.update(analysis_kind='daily_forecast', forecast_task=forecast_task)
            if keep_days is not None:
                job_payload['forecast_model_retention'] = {'contract': RETENTION_CONTRACT, 'days': keep_days}
            if task_brief is not None:
                job_payload['task_brief'] = task_brief
            if table_assembly is not None:
                job_payload['table_assembly'] = table_assembly
            if data_sources:
                job_payload['data_sources'] = data_sources
            job = store.create(
                request_scope,
                job_payload,
                max_active_per_scope=current_app.config[
                    'VIBEDASH_MAX_ACTIVE_JOBS_PER_SCOPE'
                ],
                max_active_total=current_app.config[
                    'VIBEDASH_MAX_ACTIVE_JOBS'
                ],
                pilot_scope_token=(
                    scope_token(request_scope, current_app.secret_key)
                    if pilot_opt_in else None
                ),
            )
        except AnalysisJobCapacityError:
            upload_path.unlink(missing_ok=True)
            return jsonify({
                'error': 'The analysis queue is busy. Please wait and try again.'
            }), 429
        except ScopeClosedError:
            upload_path.unlink(missing_ok=True)
            return jsonify({
                'error': 'This analysis scope is no longer available.'
            }), 409
        except Exception:
            upload_path.unlink(missing_ok=True)
            current_app.logger.exception(
                "VibeDash analysis job could not be created",
                extra={"event": "vibedash_job_creation_failed"},
            )
            return jsonify({'error': 'The analysis job could not be created.'}), 500

        try:
            submitted = analysis_job_dispatcher.submit(
                current_app._get_current_object(),
                job['id'],
                _process_analysis_job,
            )
            if not submitted:
                raise RuntimeError('The analysis job was not scheduled.')
        except Exception:
            # A durable queued row with no worker would block account
            # deletion forever because it remains an active job.  Transition
            # it to a bounded terminal failure and remove its input before
            # returning a generic route error.
            current_app.logger.exception(
                "VibeDash analysis dispatcher submission failed",
                extra={"event": "vibedash_job_dispatch_failed"},
            )
            _analysis_job_store().fail(job['id'], 'dispatch_failed')
            upload_path.unlink(missing_ok=True)
            return jsonify({'error': 'The analysis job could not be queued.'}), 500
        current_app.logger.info(
            "VibeDash analysis job queued",
            extra={"event": "vibedash_job_queued"},
        )
        return jsonify({
            'job_id': job['id'],
            'status': job['status'],
            'readiness': readiness,
            'status_url': url_for(
                'vibedash.analysis_job_status',
                job_id=job['id'],
            ),
        }), 202


    @vibedash_bp.post('/comparisons/readiness')
    def comparison_readiness():
        """Read two request streams without creating retained working copies."""
        if not _valid_decision_csrf_token(request.form.get('csrf_token')):
            return jsonify({'error': 'Invalid form token.'}), 400
        if request.content_length is not None and request.content_length > COMPARISON_MAX_REQUEST_BYTES:
            return jsonify({'error': 'The comparison request exceeds the upload limit.'}), 413
        uploads = [request.files.get(name) for name in ('baseline_file', 'current_file')]
        if any(upload is None or not upload.filename for upload in uploads):
            return jsonify({'error': 'Two data files are required.'}), 400
        if any(not is_supported_upload(_safe_upload_name(upload.filename)) for upload in uploads):
            return jsonify({'error': UNSUPPORTED_UPLOAD_MESSAGE}), 400
        try:
            before_df, after_df = _load_comparison_frames(uploads[0].stream, uploads[1].stream)
            readiness = {
                'baseline': DatasetReadinessEngine(before_df).assess(),
                'current': DatasetReadinessEngine(after_df).assess(),
            }
            allowed = all(item['analysis_allowed'] for item in readiness.values())
            before = infer_semantic_contract(before_df) if allowed else None
            after = infer_semantic_contract(after_df) if allowed else None
            return jsonify({
                'analysis_allowed': allowed,
                'readiness': readiness,
                'semantic_contracts': {'baseline': before, 'current': after},
                'conflicts': semantic_conflicts(before, after) if allowed else [],
            })
        except (SemanticContractError, PeriodComparisonError) as error:
            return jsonify({'error': str(error)}), 422
        except (pd.errors.ParserError, UnicodeDecodeError, ValueError):
            return jsonify({'error': UNREADABLE_UPLOAD_MESSAGE}), 422


    @vibedash_bp.post('/comparisons/jobs')
    def create_period_comparison_job():
        """Queue one bounded comparison between two uploaded CSV periods."""
        if not _valid_decision_csrf_token(request.form.get('csrf_token')):
            return jsonify({'error': 'Invalid form token.'}), 400
        if (
            request.content_length is not None
            and request.content_length > COMPARISON_MAX_REQUEST_BYTES
        ):
            return jsonify({'error': 'The comparison request exceeds the upload limit.'}), 413
        # Keep the owner stable across upload parsing and job insertion.  A
        # stale copied account cookie must not fall back to a new guest scope
        # after account deletion has fenced the original scope.
        request_scope = _analysis_scope_id()
        reached = _limit_reached(request_scope)
        if reached is not None:
            return jsonify({'error': _limit_message(reached), 'allowance': reached,
                            'pricing_url': url_for('vibedash.pricing')}), 402
        baseline_upload = request.files.get('baseline_file')
        current_upload = request.files.get('current_file')
        if (
            baseline_upload is None
            or not baseline_upload.filename
            or current_upload is None
            or not current_upload.filename
        ):
            return jsonify({'error': 'Two data files are required.'}), 400

        try:
            baseline_label = _comparison_label(
                request.form.get('baseline_label', ''), 'baseline_label'
            )
            current_label = _comparison_label(
                request.form.get('current_label', ''), 'current_label'
            )
            if baseline_label.casefold() == current_label.casefold():
                raise ValueError('The comparison labels must be distinct.')
        except ValueError:
            return jsonify({'error': 'Comparison labels must be distinct, non-empty, and at most 80 characters.'}), 400

        filenames = [
            _safe_upload_name(baseline_upload.filename),
            _safe_upload_name(current_upload.filename),
        ]
        if any(
            not name
            or len(name) > 255
            or not is_supported_upload(name)
            for name in filenames
        ):
            return jsonify({'error': UNSUPPORTED_UPLOAD_MESSAGE}), 400

        upload_directory = Path(current_app.config['UPLOAD_FOLDER'])
        upload_directory.mkdir(parents=True, exist_ok=True)
        stored_filenames = [
            f'vibedash-{uuid.uuid4().hex}.csv',
            f'vibedash-{uuid.uuid4().hex}.csv',
        ]
        paths = [upload_directory / name for name in stored_filenames]
        keep_uploads = False
        try:
            # Save sequentially so a failure in the second stream can still
            # remove the first file deterministically.
            _save_comparison_upload(baseline_upload, paths[0])
            _save_comparison_upload(current_upload, paths[1])
            if sum(path.stat().st_size for path in paths) > COMPARISON_MAX_REQUEST_BYTES:
                return jsonify({'error': 'The comparison inputs exceed the upload limit.'}), 413
            baseline_df, current_df = _load_comparison_frames(paths[0], paths[1])
            baseline_readiness = DatasetReadinessEngine(baseline_df).assess()
            current_readiness = DatasetReadinessEngine(current_df).assess()
            readiness = {
                'baseline': baseline_readiness,
                'current': current_readiness,
            }
            if not baseline_readiness['analysis_allowed'] or not current_readiness['analysis_allowed']:
                return jsonify({
                    'error': 'One or both comparison inputs are not ready for analysis.',
                    'readiness': readiness,
                }), 422

            if request.form.get('comparison_semantics_confirmed') != 'yes':
                raise SemanticContractError('Review both files and confirm matching row units, metric definitions, and currency before comparison.')
            before, after = validate_comparison_semantics(
                baseline_df, current_df,
                parse_semantic_contract_json(request.form.get('baseline_semantic_contract')),
                parse_semantic_contract_json(request.form.get('current_semantic_contract')),
            )

            store = _analysis_job_store()
            job = store.create(
                request_scope,
                {
                    'analysis_kind': 'period_comparison',
                    'baseline': {
                        'stored_filename': stored_filenames[0],
                        'filename': filenames[0],
                        'label': baseline_label,
                        'semantic_contract': before,
                    },
                    'current': {
                        'stored_filename': stored_filenames[1],
                        'filename': filenames[1],
                        'label': current_label,
                        'semantic_contract': after,
                    },
                },
                max_active_per_scope=current_app.config[
                    'VIBEDASH_MAX_ACTIVE_JOBS_PER_SCOPE'
                ],
                max_active_total=current_app.config['VIBEDASH_MAX_ACTIVE_JOBS'],
            )
            keep_uploads = True
        except AnalysisJobCapacityError:
            return jsonify({
                'error': 'The analysis queue is busy. Please wait and try again.'
            }), 429
        except ScopeClosedError:
            return jsonify({
                'error': 'This analysis scope is no longer available.'
            }), 409
        except SemanticContractError as error:
            return jsonify({'error': str(error), 'semantic_contract_error': True}), 422
        except PeriodComparisonError as error:
            return jsonify({'error': str(error)}), 422
        except (pd.errors.ParserError, UnicodeDecodeError, ValueError):
            current_app.logger.info(
                'VibeDash comparison input rejected',
                extra={'event': 'vibedash_comparison_input_rejected'},
            )
            return jsonify({
                'error': UNREADABLE_UPLOAD_MESSAGE
            }), 422
        except Exception:
            current_app.logger.exception(
                'VibeDash comparison job could not be created',
                extra={'event': 'vibedash_comparison_job_creation_failed'},
            )
            return jsonify({'error': 'The comparison job could not be created.'}), 500
        finally:
            if not keep_uploads:
                _cleanup_comparison_inputs(paths)

        try:
            submitted = analysis_job_dispatcher.submit(
                current_app._get_current_object(), job['id'], _process_analysis_job
            )
            if not submitted:
                raise RuntimeError('The analysis job was not scheduled.')
        except Exception:
            # A submission exception is a route-side failure: fail the durable
            # record and remove both temporary inputs before responding.
            current_app.logger.exception(
                'VibeDash comparison dispatcher submission failed',
                extra={'event': 'vibedash_comparison_dispatch_failed'},
            )
            _cleanup_comparison_inputs(paths)
            _analysis_job_store().fail(job['id'], 'dispatch_failed')
            return jsonify({'error': 'The comparison job could not be queued.'}), 500
        return jsonify({
            'job_id': job['id'],
            'status': job['status'],
            'readiness': readiness,
            'status_url': url_for('vibedash.analysis_job_status', job_id=job['id']),
        }), 202


    @vibedash_bp.get('/jobs/<job_id>')
    def analysis_job_status(job_id):
        """Return a scoped, non-sensitive representation of one job."""
        if not JOB_ID_PATTERN.fullmatch(job_id):
            return jsonify({'error': 'Analysis job not found.'}), 404
        job = _analysis_job_store().get(job_id, _analysis_scope_id())
        if job is None:
            return jsonify({'error': 'Analysis job not found.'}), 404

        response = {
            'job_id': job['id'],
            'status': job['status'],
            'created_at': job['created_at'],
            'updated_at': job['updated_at'],
        }
        if job['status'] == 'completed':
            response['result_url'] = url_for(
                'vibedash.analysis_job_result',
                job_id=job['id'],
            )
            if job.get('manifest'):
                response['manifest_url'] = url_for(
                    'vibedash.analysis_job_manifest',
                    job_id=job['id'],
                )
            payload = job.get('payload')
            if (
                job.get('session_id')
                and isinstance(payload, Mapping)
                and payload.get('analysis_kind') == 'period_comparison'
            ):
                response['comparison_report_url'] = url_for(
                    'vibedash.analysis_job_comparison_report',
                    job_id=job['id'],
                )
        elif job['status'] == 'failed':
            response['error'] = (
                'The analysis was interrupted. Please submit it again.'
                if job['error_code'] == 'worker_interrupted'
                else 'The analysis could not be completed.'
            )
        return jsonify(response)


    @vibedash_bp.get('/jobs/<job_id>/result')
    def analysis_job_result(job_id):
        """Render a completed job only for its signed VibeDash scope."""
        if not JOB_ID_PATTERN.fullmatch(job_id):
            return jsonify({'error': 'Analysis job not found.'}), 404
        job = _analysis_job_store().get(job_id, _analysis_scope_id())
        if job is None:
            return jsonify({'error': 'Analysis job not found.'}), 404
        if job['status'] != 'completed' or not job['session_id']:
            return jsonify({'error': 'Analysis result is not ready.'}), 409

        session_data = _load_owned_session_data(
            job['session_id'], job.get('scope_id')
        )
        if not session_data:
            return jsonify({'error': 'Analysis result is no longer available.'}), 410
        if not isinstance(session_data, Mapping):
            return jsonify({'error': 'Analysis result is unavailable for this analysis.'}), 409
        if session_data.get('analysis_kind') == 'period_comparison':
            report = session_data.get('report') or session_data.get('comparison')
            if not isinstance(report, Mapping):
                return jsonify({'error': 'Comparison report is unavailable for this analysis.'}), 409
            return render_template(
                'vibedash_comparison.html',
                report=report,
                filenames={
                    'baseline': session_data.get('baseline_filename'),
                    'current': session_data.get('current_filename'),
                },
                labels={
                    'baseline': session_data.get('baseline_label'),
                    'current': session_data.get('current_label'),
                },
                baseline_filename=session_data.get('baseline_filename'),
                current_filename=session_data.get('current_filename'),
                baseline_label=session_data.get('baseline_label'),
                current_label=session_data.get('current_label'),
                audit_manifest=session_data.get('audit_manifest'),
                manifest_url=(
                    url_for('vibedash.analysis_job_manifest', job_id=job['id'])
                    if job.get('manifest') else None
                ),
                analysis_job_id=job['id'],
                comparison_export_url=url_for(
                    'vibedash.analysis_job_comparison_report',
                    job_id=job['id'],
                ),
                decision_guidance=build_comparison_decision_guidance(report),
            )
        if (
            not isinstance(session_data.get('viz_spec'), Mapping)
            or not isinstance(session_data.get('dashboard_data'), Mapping)
            or not isinstance(session_data.get('filename'), str)
            or not isinstance(session_data.get('prompt'), str)
        ):
            return jsonify({'error': 'Analysis result is unavailable for this analysis.'}), 409
        model_retention_requested = 'forecast_model_retention' in job['payload']
        saved_model = None
        if model_retention_requested:
            settings = storage_settings(current_app.config)
            account = _current_account()
            if settings is not None and account is not None:
                scope = account_scope_id(account['id'], current_app.secret_key)
                if scope == job['scope_id']:
                    try:
                        saved_model = ForecastModelStore(**settings).get_summary(scope, job_id)
                    except Exception:
                        pass  # The report remains available if the model store cannot be read.
        return render_template(
            'vibedash_evidence.html',
            session_id=job['session_id'],
            viz_spec=session_data['viz_spec'],
            dashboard_data=session_data['dashboard_data'],
            filename=session_data['filename'],
            prompt=session_data['prompt'],
            audit_manifest=session_data.get('audit_manifest'),
            manifest_url=(
                url_for('vibedash.analysis_job_manifest', job_id=job['id'])
                if job.get('manifest') else None
            ),
            analysis_job_id=job['id'],
            model_retention_requested=model_retention_requested,
            saved_model=saved_model,
            decision_csrf_token=_decision_csrf_token(),
            pilot_feedback_available=feedback_available(
                current_app.config['VIBEDASH_JOB_STORE_PATH'], job['id'],
            ),
        )


    @vibedash_bp.post('/jobs/<job_id>/feedback')
    def pilot_feedback(job_id):
        if not JOB_ID_PATTERN.fullmatch(job_id):
            return jsonify({'error': 'Analysis job not found.'}), 404
        if not _valid_decision_csrf_token(request.form.get('csrf_token')):
            return jsonify({'error': 'Invalid form token.'}), 400
        job = _analysis_job_store().get(job_id, _analysis_scope_id())
        if job is None:
            return jsonify({'error': 'Analysis job not found.'}), 404
        if job['status'] != 'completed':
            return jsonify({'error': 'Analysis result is not ready.'}), 409
        try:
            saved = record_feedback(
                current_app.config['VIBEDASH_JOB_STORE_PATH'], job_id,
                request.form.get('usefulness'), request.form.get('blocker'),
                request.form.get('perceived_time_saved'),
                request.form.get('next_cycle_intent'),
            )
            message = (
                'Thank you. Your feedback was saved.' if saved else
                'Feedback is unavailable for this run or its measurement has been removed.'
            )
            flash(message, 'info')
        except ValueError:
            flash('Please select one option in every feedback field.', 'error')
        return redirect(url_for('vibedash.analysis_job_result', job_id=job_id), code=303)


    @vibedash_bp.post('/pilot/forget')
    def forget_pilot_metrics():
        if not _valid_decision_csrf_token(request.form.get('csrf_token')):
            return jsonify({'error': 'Invalid form token.'}), 400
        forget_scope(
            current_app.config['VIBEDASH_JOB_STORE_PATH'],
            scope_token(_analysis_scope_id(), current_app.secret_key),
        )
        flash('Pilot measurement for this VibeDash scope was removed. Your analyses and decisions are still available.', 'info')
        return redirect(url_for('vibedash.index'), code=303)


    @vibedash_bp.post('/jobs/<job_id>/decisions')
    def create_decision_case(job_id):
        """Create one bounded, evidence-linked decision from a completed job."""
        if not JOB_ID_PATTERN.fullmatch(job_id):
            return jsonify({'error': 'Analysis job not found.'}), 404
        if not _valid_decision_csrf_token(request.form.get('csrf_token')):
            return jsonify({'error': 'Invalid form token.'}), 400

        scope_id = _analysis_scope_id()
        job = _analysis_job_store().get(job_id, scope_id)
        if job is None:
            return jsonify({'error': 'Analysis job not found.'}), 404
        if job['status'] != 'completed' or not job.get('session_id'):
            return jsonify({'error': 'Analysis result is not ready.'}), 409
        session_data = _load_owned_session_data(
            job['session_id'], job.get('scope_id')
        )
        if not session_data:
            return jsonify({'error': 'Analysis result is no longer available.'}), 410
        if (
            not isinstance(session_data, Mapping)
            or not isinstance(session_data.get('dashboard_data'), Mapping)
        ):
            return jsonify({'error': 'Analysis result is unavailable for this analysis.'}), 409

        try:
            priority = int(request.form.get('priority', ''))
            snapshot = _decision_evidence_snapshot(job, session_data, priority)
            decision_case = _decision_case_store().create(
                scope_id,
                job_id,
                priority=priority,
                owner=request.form.get('owner', ''),
                decision=request.form.get('decision', ''),
                success_metric=request.form.get('success_metric', ''),
                target_outcome=request.form.get('target_outcome', ''),
                review_date=request.form.get('review_date', ''),
                evidence_snapshot=snapshot,
                max_cases_per_scope=current_app.config[
                    'VIBEDASH_MAX_DECISION_CASES_PER_SCOPE'
                ],
            )
        except ScopeClosedError:
            return jsonify({'error': 'This analysis scope is no longer available.'}), 409
        except DecisionCaseConflictError:
            existing = _decision_case_store().find_for_job_priority(
                scope_id,
                job_id,
                priority,
            )
            if existing:
                flash('This analysis priority is already being tracked.', 'info')
                return redirect(
                    url_for(
                        'vibedash.decision_case_detail',
                        case_id=existing['id'],
                    ),
                    code=303,
                )
            return jsonify({'error': 'The decision case already exists.'}), 409
        except DecisionCaseCapacityError:
            return jsonify({
                'error': 'The decision-case limit for this VibeDash scope has been reached.'
            }), 429
        except (TypeError, ValueError) as error:
            return jsonify({'error': str(error)}), 400

        current_app.logger.info(
            "Evidence-linked decision case created",
            extra={"event": "vibedash_decision_created"},
        )
        flash('Decision case created. Track the outcome after the review date.', 'info')
        return redirect(
            url_for(
                'vibedash.decision_case_detail',
                case_id=decision_case['id'],
            ),
            code=303,
        )


    @vibedash_bp.post('/decisions/<case_id>/outcome')
    def update_decision_case_outcome(case_id):
        """Record the observed result of an owned decision case."""
        if not DECISION_CASE_ID_PATTERN.fullmatch(case_id):
            return jsonify({'error': 'Decision case not found.'}), 404
        if not _valid_decision_csrf_token(request.form.get('csrf_token')):
            return jsonify({'error': 'Invalid form token.'}), 400
        try:
            decision_case = _decision_case_store().update_outcome(
                case_id,
                _analysis_scope_id(),
                status=request.form.get('status', ''),
                actual_outcome=request.form.get('actual_outcome', ''),
                baseline_value=request.form.get('baseline_value', ''),
                observed_value=request.form.get('observed_value', ''),
                outcome_unit=request.form.get('outcome_unit', ''),
                observation_start=request.form.get('observation_start', ''),
                observation_end=request.form.get('observation_end', ''),
            )
        except ScopeClosedError:
            return jsonify({'error': 'This analysis scope is no longer available.'}), 409
        except ValueError as error:
            return jsonify({'error': str(error)}), 400
        if decision_case is None:
            return jsonify({'error': 'Decision case not found.'}), 404

        current_app.logger.info(
            "Decision case outcome updated",
            extra={"event": "vibedash_decision_outcome_updated"},
        )
        flash('Decision outcome updated.', 'info')
        return redirect(
            url_for('vibedash.decision_case_detail', case_id=case_id),
            code=303,
        )


    @vibedash_bp.get('/jobs/<job_id>/manifest')
    def analysis_job_manifest(job_id):
        """Download the bounded audit manifest for a completed owned job."""
        if not JOB_ID_PATTERN.fullmatch(job_id):
            return jsonify({'error': 'Analysis job not found.'}), 404
        job = _analysis_job_store().get(job_id, _analysis_scope_id())
        if job is None:
            return jsonify({'error': 'Analysis job not found.'}), 404
        if job['status'] != 'completed' or not job.get('manifest'):
            return jsonify({'error': 'Analysis manifest is not ready.'}), 409
        response = jsonify(job['manifest'])
        response.headers['Content-Disposition'] = (
            f'attachment; filename="data-prism-manifest-{job_id[:12]}.json"'
        )
        return response


    @vibedash_bp.get('/jobs/<job_id>/comparison-report.html')
    def analysis_job_comparison_report(job_id):
        """Download an owned, in-memory standalone period-comparison report."""
        if not JOB_ID_PATTERN.fullmatch(job_id):
            return jsonify({'error': 'Analysis job not found.'}), 404
        job = _analysis_job_store().get(job_id, _analysis_scope_id())
        if job is None:
            return jsonify({'error': 'Analysis job not found.'}), 404
        if job['status'] != 'completed' or not job.get('session_id'):
            return jsonify({'error': 'Comparison report is not ready.'}), 409
        payload = job.get('payload')
        if not isinstance(payload, Mapping) or payload.get('analysis_kind') != 'period_comparison':
            return jsonify({'error': 'Comparison report is unavailable for this analysis.'}), 409

        session_data = _load_owned_session_data(
            job['session_id'], job.get('scope_id')
        )
        if not session_data:
            return jsonify({'error': 'Analysis result is no longer available.'}), 410
        if not isinstance(session_data, Mapping):
            return jsonify({'error': 'Comparison report is unavailable for this analysis.'}), 409
        if session_data.get('analysis_kind') != 'period_comparison':
            return jsonify({'error': 'Comparison report is unavailable for this analysis.'}), 409
        report = session_data.get('report') or session_data.get('comparison')
        if not isinstance(report, Mapping):
            return jsonify({'error': 'Comparison report is unavailable for this analysis.'}), 409

        css_path = Path(current_app.static_folder or '') / 'vibedash_comparison.css'
        try:
            comparison_css = css_path.read_text(encoding='utf-8')
        except (OSError, UnicodeError):
            current_app.logger.exception(
                'VibeDash comparison report stylesheet could not be read',
                extra={'event': 'vibedash_comparison_export_css_failed'},
            )
            return jsonify({'error': 'The comparison report could not be exported.'}), 500

        # CSS is trusted application code, but an accidental or compromised
        # stylesheet containing ``</style`` would terminate the raw-text
        # element and invalidate the standalone document. Escape the closing
        # tag boundary while preserving the stylesheet's rendered behavior.
        comparison_css = re.sub(
            r'</style', '<\\/style', comparison_css, flags=re.IGNORECASE
        )
        html = render_template(
            'vibedash_comparison.html',
            report=report,
            baseline_filename=session_data.get('baseline_filename'),
            current_filename=session_data.get('current_filename'),
            baseline_label=session_data.get('baseline_label'),
            current_label=session_data.get('current_label'),
            audit_manifest=None,
            manifest_url=None,
            analysis_job_id=None,
            comparison_export_url=None,
            decision_guidance=build_comparison_decision_guidance(report),
            comparison_css=comparison_css,
            export_mode=True,
        )
        response = make_response(html)
        response.headers['Content-Type'] = 'text/html; charset=utf-8'
        response.headers['Content-Disposition'] = (
            f'attachment; filename="data-prism-comparison-{job_id[:12]}.html"'
        )
        response.headers['Cache-Control'] = 'private, no-store'
        response.headers['Referrer-Policy'] = 'no-referrer'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['X-Frame-Options'] = 'DENY'
        response.headers['Content-Security-Policy'] = (
            "default-src 'none'; script-src 'none'; style-src 'unsafe-inline'; "
            "style-src-attr 'none'; img-src data:; font-src 'none'; "
            "base-uri 'none'; form-action 'none'; "
            "object-src 'none'; frame-ancestors 'none';"
        )
        return response


    @vibedash_bp.route('/export/<session_id>')
    def export(session_id):
        """Экспорт дашборда в single-file HTML"""
        try:
            # Capture the request's scope before loading the retained result.
            # The same scope is then fenced while the export file is written,
            # so account deletion cannot commit between authorization and the
            # write.
            owner_scope = _session_persist_scope()
            # Загружаем данные сессии
            session_data = _load_owned_session_data(session_id, owner_scope)
            if not session_data:
                flash('Session not found!', 'error')
                return redirect(url_for('vibedash.index'))
            
            # Рендерим HTML дашборда
            html_content = render_template('vibedash_evidence.html',
                                         session_id=session_id,
                                         viz_spec=session_data['viz_spec'],
                                         dashboard_data=session_data['dashboard_data'],
                                         filename=session_data['filename'],
                                         prompt=session_data['prompt'],
                                         audit_manifest=session_data.get('audit_manifest'),
                                         manifest_url=None,
                                         export_mode=True)
            
            # Создаем single-file HTML
            single_file_html = make_single_file_html(
                html_content,
                css_paths=[str(Path(current_app.static_folder) / 'vibedash_preview.css')],
                js_paths=[str(Path(current_app.static_folder) / asset)
                          for asset in ('vibedash_charts.js', 'vibedash_scenarios.js')],
            )
            
            # Сохраняем файл
            filepath = _analysis_job_store().run_if_scope_open(
                owner_scope,
                lambda _connection: save_export(single_file_html, session_id),
            )
            
            _audit('result_exported', {'session': session_id, 'format': 'html'}, scope_id=owner_scope)
            # Отправляем файл пользователю
            return send_file(filepath, as_attachment=True, 
                            download_name=f"vibedash_export_{session_id}.html")
        
        except Exception:
            current_app.logger.error(
                'VibeDash export failed',
                extra={'event': 'vibedash_export_failed'},
            )
            flash('Export is unavailable for this session.', 'error')
            return redirect(url_for('vibedash.index'))


    @vibedash_bp.get('/report/<session_id>.pdf')
    def audit_report(session_id):
        """Download one owned analysis as a client-facing Data Audit PDF.

        ``prepared_for`` and ``prepared_by`` are optional cover labels; they
        are bounded and escaped, and no source rows enter the document.
        ``?format=html`` returns the same document as HTML for preview.
        """
        session_data = _load_owned_session_data(session_id)
        if not session_data:
            return jsonify({'error': 'Analysis not found.'}), 404
        try:
            report = build_audit_report_context(
                session_data,
                prepared_for=request.args.get('prepared_for', ''),
                prepared_by=request.args.get('prepared_by', ''),
            )
        except ValueError:
            return jsonify({'error': 'This analysis cannot be exported as a report.'}), 409

        css_path = Path(current_app.static_folder or '') / 'vibedash_audit_report.css'
        try:
            report_css = css_path.read_text(encoding='utf-8')
        except (OSError, UnicodeError):
            current_app.logger.exception(
                'Audit report stylesheet could not be read',
                extra={'event': 'vibedash_audit_report_css_failed'},
            )
            return jsonify({'error': 'The report could not be generated.'}), 500
        report_css = re.sub(r'</style', '<\\/style', report_css, flags=re.IGNORECASE)
        allowance = _allowance(_analysis_scope_id())
        plan_note = ('Prepared with Data Prism Free. Paid plans remove this line.'
                     if allowance and allowance['branded_reports'] else '')
        html = render_template('vibedash_audit_report.html', report=report, report_css=report_css,
                               plan_note=plan_note)

        if request.args.get('format') == 'html':
            response = make_response(html)
            response.headers['Content-Type'] = 'text/html; charset=utf-8'
        else:
            if not PDF_RENDER_SLOTS.acquire(timeout=PDF_RENDER_WAIT_SECONDS):
                current_app.logger.warning(
                    'Audit report PDF rendering is at capacity',
                    extra={'event': 'vibedash_audit_report_busy'},
                )
                busy = jsonify({'error': 'Report generation is busy. Try again in a few seconds.'})
                busy.status_code = 503
                busy.headers['Retry-After'] = '5'
                return busy
            try:
                from weasyprint import HTML

                def _deny_fetch(url, *args, **kwargs):
                    raise ValueError('Audit reports never load external resources.')

                # The document is self-contained; refusing every fetch keeps
                # WeasyPrint away from the network and the local filesystem.
                pdf_bytes = HTML(string=html, url_fetcher=_deny_fetch).write_pdf()
            except Exception:
                current_app.logger.exception(
                    'Audit report PDF rendering failed',
                    extra={'event': 'vibedash_audit_report_pdf_failed'},
                )
                return jsonify({'error': 'The report could not be generated.'}), 500
            finally:
                PDF_RENDER_SLOTS.release()
            response = make_response(pdf_bytes)
            response.headers['Content-Type'] = 'application/pdf'
            response.headers['Content-Disposition'] = (
                f'attachment; filename="data-audit-report-{session_id[:8]}.pdf"'
            )
        _audit('report_downloaded', {
            'session': session_id, 'format': 'html' if request.args.get('format') == 'html' else 'pdf',
        }, scope_id=_analysis_scope_id())
        response.headers['Cache-Control'] = 'private, no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Referrer-Policy'] = 'no-referrer'
        response.headers['X-Frame-Options'] = 'DENY'
        response.headers['Content-Security-Policy'] = (
            "default-src 'none'; script-src 'none'; style-src 'unsafe-inline'; "
            "style-src-attr 'none'; img-src data:; font-src 'none'; base-uri 'none'; "
            "form-action 'none'; object-src 'none'; frame-ancestors 'none';"
        )
        return response


    @vibedash_bp.get('/assets/plotly.min.js')
    def plotly_asset():
        """The chart library from the installed plotly package, for servers without internet access."""
        from plotly.offline import get_plotlyjs

        response = make_response(get_plotlyjs())
        response.headers['Content-Type'] = 'application/javascript; charset=utf-8'
        response.headers['Cache-Control'] = 'public, max-age=86400'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        return response


    @vibedash_bp.route('/api/ollama-status')
    def ollama_status():
        """API для проверки статуса Ollama"""
        return jsonify({
            'available': is_ollama_available(),
            'use_ollama': os.getenv('USE_OLLAMA', 'false').lower() == 'true'
        })


    @vibedash_bp.route('/chat')
    def chat():
        """AI Data Science Chat"""
        session_id = request.args.get('session_id', '')
        return render_template('vibedash_chat.html', session_id=session_id)


    @vibedash_bp.route('/api/analyze', methods=['POST'])
    def analyze_data():
        """API для анализа данных через AI"""
        try:
            data = request.get_json()
            question = data.get('question', '').strip()
            session_id = data.get('session_id', '')
            
            if not question:
                return jsonify({'error': 'Question is required'}), 400
            
            # Загружаем данные сессии
            session_data = _load_owned_session_data(session_id)
            if not session_data:
                return jsonify({'error': 'Session not found'}), 404
            
            # Загружаем данные из файла
            stored_filename = session_data.get('stored_filename', '')
            if not isinstance(stored_filename, str) or not re.fullmatch(
                r'vibedash-[0-9a-f]{32}\.csv',
                stored_filename,
            ):
                return jsonify({'error': 'No data file found'}), 400

            file_path = Path(current_app.config['UPLOAD_FOLDER']) / stored_filename
            if not file_path.is_file():
                return jsonify({'error': 'Data file not found'}), 400
            
            df = _load_vibedash_table(file_path)
            
            if df.empty:
                return jsonify({'error': 'No data available'}), 400
            
            # Инициализируем AI анализатор
            from .ai_analyzer import DataScienceAI
            ai_analyzer = DataScienceAI(df)
            
            # Анализируем вопрос
            analysis = ai_analyzer.analyze_question(question)
            
            return jsonify({
                'success': True,
                'analysis': analysis
            })
            
        except Exception:
            current_app.logger.error(
                'VibeDash chat analysis failed',
                extra={'event': 'vibedash_chat_analysis_failed'},
            )
            return jsonify({'error': 'Analysis is unavailable.'}), 500


if vibedash_bp:
    # The billing screen; imported last because it uses the identity helpers above.
    from .billing_routes import (  # noqa: E402
        _account_billing_view,
        _allowance,
        _billing_store,
        _limit_message,
        _limit_reached,
        _subscription_active,
    )
    # Product analytics: counts which page answered how, after the routes above (no route code changes).
    from . import product_tracking  # noqa: E402,F401
    # The language switch (English / Russian).
    from . import language_routes  # noqa: E402,F401
    # Tables from PostgreSQL and Google Sheets, sent back to the page as files.
    from . import source_routes  # noqa: E402,F401
