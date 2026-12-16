import os
import re
import secrets
import sqlite3
import uuid
from datetime import timedelta
from pathlib import Path

from flask import (
    Flask,
    g,
    got_request_exception,
    jsonify,
    make_response,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)
from werkzeug.utils import secure_filename

from src.data_loader import SUPPORTED_DATA_EXTENSIONS, is_supported_data_file, load_data
from src.data_analyzer import (
    analyze_data,
    analyze_missing_values,
    plot_correlation_heatmap,
    detect_categorical_columns,
    analyze_categorical_column,
    describe_column_types,
    generate_description_for_column,
    detect_time_columns,
    convert_time_columns,
    analyze_data_quality
)
from src.visualizer import plot_histogram_interactive, plot_time_trend
from src.report_generator import generate_report
from src.pdf_exporter import export_report_to_pdf
from src.data_drift import (
    compare_to_baseline,
    create_baseline_profile,
    load_baseline_profile,
    save_baseline_profile,
)
from src.drift_store import DriftStore
from src.observability import configure_observability
from src.operations import Alerter, AlertSettings, Operations, OperationsLogHandler
from src.runtime_storage import evaluate_runtime_storage_contract
from src.core import audit_log
from src.core import privacy as data_privacy
from vibedash.billing import BillingSettings
from vibedash.product_tracking import settings_from_environment as product_analytics_settings
from markupsafe import Markup
import markdown as md

# 📁 Пути
def resolve_runtime_paths(base_dir, state_dir=None):
    """Resolve runtime storage paths for local or mounted-state deployments."""
    base_path = Path(base_dir).expanduser().resolve()
    if state_dir:
        state_path = Path(state_dir).expanduser().resolve()
        return {
            'state': str(state_path),
            'uploads': str(state_path / 'uploads'),
            'reports': str(state_path / 'reports'),
            'baselines': str(state_path / 'baselines'),
            'drift_store': str(state_path / 'drift' / 'drift_history.sqlite3'),
            'analysis_jobs': str(state_path / 'jobs' / 'analysis_jobs.sqlite3'),
            'account_store': str(state_path / 'accounts' / 'accounts.sqlite3'),
            'privacy': str(state_path / 'privacy'),
            'audit_log': str(state_path / 'audit' / 'audit-log.jsonl'),
            'billing_store': str(state_path / 'billing' / 'billing.sqlite3'),
            'product_analytics': str(state_path / 'analytics' / 'product.sqlite3'),
        }
    return {
        'state': str(base_path),
        'uploads': str(base_path / 'data' / 'uploads'),
        'reports': str(base_path / 'reports'),
        'baselines': str(base_path / 'data' / 'baselines'),
        'drift_store': str(base_path / 'data' / 'drift' / 'drift_history.sqlite3'),
        'analysis_jobs': str(base_path / 'data' / 'jobs' / 'analysis_jobs.sqlite3'),
        'account_store': str(base_path / 'data' / 'accounts' / 'accounts.sqlite3'),
        'privacy': str(base_path / 'data' / 'privacy'),
        'audit_log': str(base_path / 'data' / 'audit' / 'audit-log.jsonl'),
        'billing_store': str(base_path / 'data' / 'billing' / 'billing.sqlite3'),
        'product_analytics': str(base_path / 'data' / 'analytics' / 'product.sqlite3'),
    }


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
runtime_paths = resolve_runtime_paths(
    BASE_DIR,
    os.getenv('DATA_PRISM_STATE_DIR'),
)
STATE_DIR = runtime_paths['state']
UPLOAD_FOLDER = runtime_paths['uploads']
REPORT_FOLDER = runtime_paths['reports']
BASELINE_FOLDER = runtime_paths['baselines']
DRIFT_STORE_PATH = runtime_paths['drift_store']
ANALYSIS_JOB_STORE_PATH = runtime_paths['analysis_jobs']
ACCOUNT_STORE_PATH = runtime_paths['account_store']
PRIVACY_DIR = runtime_paths['privacy']
AUDIT_LOG_PATH = runtime_paths['audit_log']
BILLING_STORE_PATH = runtime_paths['billing_store']
PRODUCT_ANALYTICS_PATH = runtime_paths['product_analytics']
IMAGE_FOLDER = 'images'

# ✅ Создаём папки, если их нет
for runtime_directory in (
    UPLOAD_FOLDER,
    REPORT_FOLDER,
    BASELINE_FOLDER,
    os.path.dirname(DRIFT_STORE_PATH),
    os.path.dirname(ANALYSIS_JOB_STORE_PATH),
    os.path.dirname(ACCOUNT_STORE_PATH),
    PRIVACY_DIR,
    os.path.dirname(AUDIT_LOG_PATH),
):
    os.makedirs(runtime_directory, exist_ok=True)


def positive_int_env(name, default, *, minimum=1, maximum=100000):
    """Read a bounded positive integer from the environment."""
    raw_value = os.getenv(name, str(default))
    try:
        value = int(raw_value)
    except ValueError as error:
        raise RuntimeError(f'{name} must be an integer.') from error
    if not minimum <= value <= maximum:
        raise RuntimeError(f'{name} must be between {minimum} and {maximum}.')
    return value


def safe_bool_env(name, default=False):
    """Read an opt-in boolean without treating arbitrary text as true."""
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {'1', 'true', 'yes', 'on'}


app = Flask(__name__)
configured_session_key = os.getenv('FLASK_SECRET_KEY')
app.config['SECRET_KEY'] = configured_session_key or secrets.token_hex(32)
app.config['SESSION_KEY_PERSISTENT'] = bool(configured_session_key)
app.config['SESSION_COOKIE_HTTPONLY'] = True
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'
app.config['SESSION_COOKIE_SECURE'] = safe_bool_env('SESSION_COOKIE_SECURE', False)
app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(days=14)
app.config['SESSION_REFRESH_EACH_REQUEST'] = False
app.config['DATA_PRISM_DEPLOYMENT_PROFILE'] = os.getenv(
    'DATA_PRISM_DEPLOYMENT_PROFILE',
    'development',
)
app.config['DATA_PRISM_STATE_DURABILITY'] = os.getenv(
    'DATA_PRISM_STATE_DURABILITY',
    'ephemeral',
)
app.config['DATA_PRISM_STATE_DIRECTORY_CONFIGURED'] = bool(
    os.getenv('DATA_PRISM_STATE_DIR', '').strip()
)
app.config['DATA_PRISM_STATE_DIR'] = STATE_DIR
app.config['DATA_PRISM_EXPECTED_STATE_ID'] = os.getenv(
    'DATA_PRISM_EXPECTED_STATE_ID',
    '',
)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['REPORT_FOLDER'] = REPORT_FOLDER
app.config['BASELINE_FOLDER'] = BASELINE_FOLDER
app.config['DRIFT_STORE_PATH'] = DRIFT_STORE_PATH
app.config['VIBEDASH_JOB_STORE_PATH'] = ANALYSIS_JOB_STORE_PATH
app.config['VIBEDASH_ACCOUNT_STORE_PATH'] = ACCOUNT_STORE_PATH
app.config['VIBEDASH_MODEL_STORAGE_ENABLED'] = safe_bool_env(
    'VIBEDASH_MODEL_STORAGE_ENABLED', False,
)
app.config['DRIFT_HISTORY_RETENTION'] = positive_int_env(
    'DRIFT_HISTORY_RETENTION',
    100,
    maximum=10000,
)
app.config['VIBEDASH_RETENTION_HOURS'] = positive_int_env(
    'VIBEDASH_RETENTION_HOURS',
    24,
    maximum=720,
)
app.config['VIBEDASH_JOB_TIMEOUT_SECONDS'] = positive_int_env(
    'VIBEDASH_JOB_TIMEOUT_SECONDS',
    600,
    maximum=3600,
)
app.config['VIBEDASH_MAX_ACTIVE_JOBS_PER_SCOPE'] = positive_int_env(
    'VIBEDASH_MAX_ACTIVE_JOBS_PER_SCOPE',
    2,
    maximum=10,
)
app.config['VIBEDASH_MAX_ACTIVE_JOBS'] = positive_int_env(
    'VIBEDASH_MAX_ACTIVE_JOBS',
    25,
    maximum=1000,
)
app.config['VIBEDASH_DECISION_RETENTION_DAYS'] = positive_int_env(
    'VIBEDASH_DECISION_RETENTION_DAYS',
    90,
    maximum=730,
)
app.config['VIBEDASH_MAX_DECISION_CASES_PER_SCOPE'] = positive_int_env(
    'VIBEDASH_MAX_DECISION_CASES_PER_SCOPE',
    50,
    maximum=500,
)
app.config['MAX_ROWS_PREVIEW'] = positive_int_env(
    'MAX_ROWS_PREVIEW',
    100000,
    maximum=1000000,
)
app.config['DATA_PRISM_API_KEY'] = os.getenv('DATA_PRISM_API_KEY')
# Personal data: masked when a table is read (``report`` only says where it is); a wrong value stops start-up.
app.config['DATA_PRISM_PII_POLICY'] = data_privacy.policy()
app.config['DATA_PRISM_PSEUDONYM_KEY_SOURCE'] = (
    'environment' if os.getenv('DATA_PRISM_PSEUDONYM_KEY', '').strip() else 'state directory'
)
app.config['DATA_PRISM_PSEUDONYM_KEY_BYTES'] = data_privacy.pseudonym_key(PRIVACY_DIR)
# Nothing leaves the server for an outside language model unless the operator turns it on.
app.config['DATA_PRISM_EXTERNAL_AI'] = safe_bool_env('DATA_PRISM_EXTERNAL_AI', False)
# Pages load their chart library from this server instead of a CDN (a network without internet).
app.config['DATA_PRISM_OFFLINE_ASSETS'] = safe_bool_env('DATA_PRISM_OFFLINE_ASSETS', False)
# Tables from PostgreSQL and Google Sheets (vibedash/source_routes.py). Private addresses only on a
# server inside the company network: a hosted server must not reach its own network for a visitor.
app.config['DATA_PRISM_DATA_SOURCES'] = os.getenv('DATA_PRISM_DATA_SOURCES', 'on')
app.config['DATA_PRISM_SOURCE_PRIVATE_HOSTS'] = os.getenv('DATA_PRISM_SOURCE_PRIVATE_HOSTS', 'deny')
app.config['DATA_PRISM_SOURCE_MAX_ROWS'] = positive_int_env('DATA_PRISM_SOURCE_MAX_ROWS', 200_000, maximum=2_000_000)
app.config['DATA_PRISM_AUDIT_LOG_PATH'] = AUDIT_LOG_PATH
app.config['DATA_PRISM_AUDIT_REQUIRED'] = safe_bool_env('DATA_PRISM_AUDIT_REQUIRED', False)
audit_log.configure(AUDIT_LOG_PATH, required=app.config['DATA_PRISM_AUDIT_REQUIRED'])
# Paid plans (Lemon Squeezy). Without these settings nothing is limited; half-set settings stop start-up.
app.config['DATA_PRISM_BILLING'] = BillingSettings.from_environment()
app.config['DATA_PRISM_BILLING_STORE_PATH'] = BILLING_STORE_PATH
# Product analytics (steps of the funnel under a pseudonym, no data values); off with DATA_PRISM_PRODUCT_ANALYTICS=off.
app.config['DATA_PRISM_PRODUCT_ANALYTICS'] = product_analytics_settings()
app.config['DATA_PRISM_PRODUCT_ANALYTICS_PATH'] = PRODUCT_ANALYTICS_PATH
app.config['DATA_PRISM_OPERATOR_NAME'] = os.getenv('DATA_PRISM_OPERATOR_NAME', '').strip()
app.config['DATA_PRISM_CONTACT_EMAIL'] = os.getenv('DATA_PRISM_CONTACT_EMAIL', '').strip()
app.config['MAX_CONTENT_LENGTH'] = (
    positive_int_env('MAX_UPLOAD_MB', 100, maximum=10240) * 1024 * 1024
)
configure_observability(app)

# Metrics, the availability objective and alerts, all fed by the structured log records above.
operations = Operations(Alerter(AlertSettings.from_environment(), logger=app.logger))
app.extensions['data_prism_operations'] = operations
app.logger.addHandler(OperationsLogHandler(operations))


def _record_unhandled_error(sender, exception, **_extra):
    """One structured event per unhandled error: the type and route, never the message (it can hold data)."""
    sender.logger.error('Unhandled error', extra={
        'event': 'unhandled_error',
        'http_route': request.url_rule.rule if request.url_rule else 'unmatched',
        'request_id': g.get('request_id', ''),
        'service_version': sender.config.get('SERVICE_VERSION', ''),
        'errors': type(exception).__name__,
    })


got_request_exception.connect(_record_unhandled_error, app)

# Регистрируем VibeDash Blueprint
from vibedash import vibedash_bp
from src.monitoring_api import monitoring_api_bp
app.register_blueprint(vibedash_bp)
app.register_blueprint(monitoring_api_bp)


@app.template_filter("markdown")
def markdown_filter(text):
    return Markup(md.markdown(text))


def save_uploaded_dataset(uploaded_file):
    """Безопасно сохраняет исходник и нормализованную CSV-копию датасета."""
    original_filename = secure_filename(uploaded_file.filename or '')
    if not original_filename:
        raise ValueError('Invalid file name.')
    if not is_supported_data_file(original_filename):
        supported = ', '.join(sorted(SUPPORTED_DATA_EXTENSIONS))
        raise ValueError(f'Unsupported file format. Supported extensions: {supported}.')

    dataset_id = uuid.uuid4().hex
    source_filename = f'{dataset_id}_{original_filename}'
    source_path = os.path.join(app.config['UPLOAD_FOLDER'], source_filename)
    uploaded_file.save(source_path)

    data, truncated = load_data(source_path)
    if data is None:
        os.remove(source_path)
        raise ValueError('Could not read the file. Check its format and contents.')

    dataset_filename = f'{dataset_id}.csv'
    dataset_path = os.path.join(app.config['UPLOAD_FOLDER'], dataset_filename)
    temporary_path = f'{dataset_path}.tmp'
    try:
        data.to_csv(temporary_path, index=False)
        os.replace(temporary_path, dataset_path)
    except Exception:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        if os.path.exists(source_path):
            os.remove(source_path)
        raise

    return data, truncated, dataset_id, dataset_filename


def baseline_profile_path(filename):
    """Resolve only server-generated baseline profile names."""
    if not isinstance(filename, str) or not re.fullmatch(r'[0-9a-f]{32}\.json', filename):
        raise ValueError('Invalid baseline profile reference.')
    return os.path.join(app.config['BASELINE_FOLDER'], filename)


def monitoring_scope_id():
    """Return an isolated server-signed monitoring scope for this session."""
    scope_id = session.get('monitoring_scope_id')
    if not isinstance(scope_id, str) or not re.fullmatch(r'[0-9a-f]{32}', scope_id):
        scope_id = uuid.uuid4().hex
        session['monitoring_scope_id'] = scope_id
    return scope_id


def get_drift_store():
    return DriftStore(
        app.config['DRIFT_STORE_PATH'],
        monitoring_scope_id(),
        retention=app.config['DRIFT_HISTORY_RETENTION'],
    )


@app.errorhandler(413)
def upload_too_large(_error):
    max_upload_mb = app.config['MAX_CONTENT_LENGTH'] // (1024 * 1024)
    return f'The file is too large. Maximum size: {max_upload_mb} MB.', 413


@app.get('/healthz')
def healthcheck():
    """Process liveness endpoint for containers and orchestrators."""
    return jsonify({
        'status': 'ok',
        'service': 'data-prism',
        'version': app.config['SERVICE_VERSION'],
    }), 200


@app.get('/readyz')
def readinesscheck():
    """Report whether persistent runtime configuration is ready for production traffic."""
    issues = []
    storage_contract = evaluate_runtime_storage_contract(
        deployment_profile=app.config.get('DATA_PRISM_DEPLOYMENT_PROFILE'),
        state_durability=app.config.get('DATA_PRISM_STATE_DURABILITY'),
        state_directory_configured=app.config.get(
            'DATA_PRISM_STATE_DIRECTORY_CONFIGURED',
            False,
        ),
        state_directory=app.config.get('DATA_PRISM_STATE_DIR'),
        expected_state_id=app.config.get('DATA_PRISM_EXPECTED_STATE_ID'),
    )
    issues.extend(storage_contract['issues'])
    if not app.config.get('SESSION_KEY_PERSISTENT'):
        issues.append('FLASK_SECRET_KEY is not configured.')

    directories = {
        'uploads': Path(app.config['UPLOAD_FOLDER']),
        'reports': Path(app.config['REPORT_FOLDER']),
        'baselines': Path(app.config['BASELINE_FOLDER']),
        'drift_history': Path(app.config['DRIFT_STORE_PATH']).parent,
        'analysis_jobs': Path(app.config['VIBEDASH_JOB_STORE_PATH']).parent,
        'account_store': Path(app.config['VIBEDASH_ACCOUNT_STORE_PATH']).parent,
        'audit_log': Path(app.config['DATA_PRISM_AUDIT_LOG_PATH']).parent,
    }
    for label, directory in directories.items():
        if not directory.is_dir() or not os.access(directory, os.W_OK | os.X_OK):
            issues.append(f'{label} directory is not writable.')

    # Account storage is deliberately lazy during ordinary requests, but an
    # existing database must still be schema-checked by readiness. Otherwise
    # a partial/corrupt v1 file would make the deployment report ready while
    # every account operation fails closed.
    account_path = Path(app.config['VIBEDASH_ACCOUNT_STORE_PATH'])
    if account_path.exists() and not any(issue.startswith('account_store ') for issue in issues):
        try:
            from vibedash.accounts import validate_account_database

            validate_account_database(account_path)
        except Exception:
            issues.append('account store is unavailable.')

    forecast_model_storage = 'disabled'
    if app.config.get('VIBEDASH_MODEL_STORAGE_ENABLED') is True:
        from vibedash.forecast_models import storage_settings

        forecast_model_storage = 'configured' if storage_settings(app.config) is not None else 'unavailable'

    status = 'ready' if not issues else 'not_ready'
    return jsonify({
        'status': status,
        'issues': issues,
        'warnings': storage_contract['warnings'],
        'runtime_storage': {
            key: value
            for key, value in storage_contract.items()
            if key not in {'issues', 'warnings'}
        },
        'forecast_model_storage': forecast_model_storage,
        'billing': (
            'lemon squeezy' if app.config.get('DATA_PRISM_BILLING') and app.config['DATA_PRISM_BILLING'].enabled
            else 'off'
        ),
        'privacy': {
            'personal_data_policy': app.config.get('DATA_PRISM_PII_POLICY', 'mask'),
            'pseudonym_key': app.config.get('DATA_PRISM_PSEUDONYM_KEY_SOURCE'),
            'external_ai': 'on' if app.config.get('DATA_PRISM_EXTERNAL_AI') else 'off',
            'audit_log': {**audit_log.head(),
                          'required': bool(app.config.get('DATA_PRISM_AUDIT_REQUIRED'))},
        },
        'operations': {'alerts': operations.alerter.settings.channels or 'off'},
        'product_analytics': {
            'recording': 'on' if app.config['DATA_PRISM_PRODUCT_ANALYTICS'].get('enabled') else 'off',
            'experiments': list(app.config['DATA_PRISM_PRODUCT_ANALYTICS'].get('experiments') or ()),
        },
        'version': app.config['SERVICE_VERSION'],
    }), 200 if not issues else 503


@app.get('/metrics')
def metrics():
    """Prometheus metrics for the operator; needs the monitoring key (DATA_PRISM_API_KEY) as a bearer token."""
    import secrets as _secrets

    expected = app.config.get('DATA_PRISM_API_KEY')
    if not isinstance(expected, str) or len(expected) < 32:
        return jsonify({'error': 'Metrics are disabled until DATA_PRISM_API_KEY (32+ characters) is set.'}), 503
    header = request.headers.get('Authorization', '')
    provided = header[7:].strip() if header.lower().startswith('bearer ') else request.headers.get('X-API-Key', '')
    if not provided or not _secrets.compare_digest(provided, expected):
        return jsonify({'error': 'A valid monitoring key is required.'}), 401
    gauges = {}
    try:
        from vibedash.analysis_jobs import AnalysisJobStore

        counts = AnalysisJobStore(app.config['VIBEDASH_JOB_STORE_PATH']).status_counts()
        gauges['data_prism_analysis_jobs'] = ('Analysis jobs kept in the job store, by status.',
                                              [({'status': status}, count) for status, count in counts.items()])
    except Exception:
        app.logger.warning('Job counts unavailable for metrics', extra={'event': 'metrics_jobs_unavailable'})
    objective = operations.monitor.status()
    gauges['data_prism_slo_objective'] = ('Availability objective: share of user requests without a server error.',
                                          [({}, objective['objective'])])
    gauges['data_prism_slo_burn_rate'] = (
        'How many times faster than allowed the error budget is spent (empty when the window has too few requests).',
        [({'window': window}, objective[key]) for window, key in (('1h', 'burn_rate_1h'), ('5m', 'burn_rate_5m'))
         if objective[key] is not None])
    gauges['data_prism_build_info'] = ('The running version.', [({'version': app.config['SERVICE_VERSION']}, 1)])
    response = make_response(operations.telemetry.render(gauges))
    response.headers['Content-Type'] = 'text/plain; version=0.0.4; charset=utf-8'
    response.headers['Cache-Control'] = 'no-store'
    return response


@app.route('/', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        if 'datafile' not in request.files:
            return 'No file was submitted.', 400
        file = request.files['datafile']
        if file.filename == '':
            return 'Select a file to upload.', 400
        if file:
            try:
                data, truncated, dataset_id, dataset_filename = save_uploaded_dataset(file)
            except ValueError as error:
                return str(error), 400
            except Exception:
                app.logger.exception('Could not save the uploaded dataset')
                return 'Could not save the file.', 500

            report_filename = f'{dataset_id}.html'
            report_path = os.path.join(app.config['REPORT_FOLDER'], report_filename)
            session['dataset_filename'] = dataset_filename
            session['dataset_name'] = secure_filename(file.filename or dataset_filename)
            session['report_filename'] = report_filename
            session['dataset_truncated'] = truncated

            # ⏱️ Временные колонки
            data, detected_time_cols = convert_time_columns(data.copy())
            if detected_time_cols:
                print(f"🕒 Detected time columns: {', '.join(detected_time_cols)}")

            # 📊 Анализ
            stats, numeric_cols = analyze_data(data)
            missing_data = analyze_missing_values(data)
            data_quality = analyze_data_quality(data)
            column_overview = describe_column_types(data)
            corr_chart = plot_correlation_heatmap(data) if len(numeric_cols) >= 2 else None

            interactive_charts = {}
            column_descriptions = {}
            for col in numeric_cols:
                interactive_charts[col] = plot_histogram_interactive(data, col)
                column_descriptions[col] = generate_description_for_column(data, col)

            categorical_summaries = {}
            for col in detect_categorical_columns(data):
                table_data, chart_html = analyze_categorical_column(data, col)
                categorical_summaries[col] = {
                    'table': table_data,
                    'chart': chart_html
                }

            time_trends = {}
            for col in detect_time_columns(data):
                trend_chart = plot_time_trend(data, col)
                if trend_chart:
                    time_trends[col] = trend_chart

            # 📝 Генерация HTML отчета
            generate_report(
                stats=stats,
                interactive_charts=interactive_charts,
                missing_data=missing_data,
                corr_chart=corr_chart,
                categorical_data=categorical_summaries,
                column_overview=column_overview,
                column_descriptions=column_descriptions,
                time_trends=time_trends,
                data_quality=data_quality,
                output_file=report_path
            )

            return redirect(url_for('show_report', filename=report_filename))

    # 🌐 Интерфейс загрузки
    max_upload_mb = app.config['MAX_CONTENT_LENGTH'] // (1024 * 1024)
    return f'''
    <!doctype html>
    <html lang="en">
    <head><meta charset="UTF-8"><title>Upload a data file</title></head>
    <body>
        <h1>Upload a data file</h1>
        <form method="post" enctype="multipart/form-data">
            <input type="file" name="datafile" accept=".csv,.tsv,.xlsx,.xls,.json,.parquet" required>
            <p>Supports CSV, TSV, Excel, JSON, and Parquet files up to {max_upload_mb} MB.</p>
            <input type="submit" value="Upload">
        </form>
    </body>
    </html>
    '''


@app.route('/reports/<filename>')
def show_report(filename):
    return send_from_directory(app.config['REPORT_FOLDER'], filename)


# ✅ Маршрут: генерация PDF вручную
@app.route('/download-pdf')
def download_pdf():
    report_filename = session.get('report_filename')
    if not report_filename:
        return 'Upload a dataset and generate an HTML report first.', 400

    html_report = os.path.join(app.config['REPORT_FOLDER'], report_filename)
    pdf_filename = f'{os.path.splitext(report_filename)[0]}.pdf'
    pdf_report = os.path.join(app.config['REPORT_FOLDER'], pdf_filename)
    if not os.path.exists(html_report):
        return 'HTML report unavailable. Upload the dataset again.', 404

    try:
        export_report_to_pdf(html_report, pdf_report)
        print("✅ PDF report created.")
        return send_from_directory(app.config['REPORT_FOLDER'], pdf_filename, as_attachment=True)
    except Exception:
        app.logger.exception('Could not create the PDF report')
        return 'Could not create the PDF report.', 500


# ✅ Маршрут: BI-дэшборд
@app.route('/dashboard', methods=['GET', 'POST'])
def show_dashboard():
    from src.data_loader import load_data
    from src.dashboard_generator import generate_dashboard_data

    dataset_filename = session.get('dataset_filename')
    if not dataset_filename:
        return '<h2>Upload a dataset on the home page first.</h2>', 400

    # Загружаем датасет только из текущей пользовательской сессии
    dataset_path = os.path.join(app.config['UPLOAD_FOLDER'], dataset_filename)
    df, _ = load_data(dataset_path)
    if df is None:
        return "<h2>Could not load the dataset</h2>", 404

    drift_store = None
    drift_store_error = None
    try:
        drift_store = get_drift_store()
    except (OSError, sqlite3.Error, ValueError):
        app.logger.exception('Could not open the drift history')
        drift_store_error = 'Drift history is temporarily unavailable.'

    if request.method == 'POST' and request.form.get('dashboard_action') == 'acknowledge_drift_alert':
        if drift_store is None:
            return 'Drift history is unavailable.', 503
        try:
            alert_id = int(request.form.get('alert_id', ''))
            if not drift_store.acknowledge_alert(alert_id):
                return 'The alert is unavailable or has already been acknowledged.', 404
        except (TypeError, ValueError):
            return 'Invalid alert ID.', 400
        except sqlite3.Error:
            app.logger.exception('Could not acknowledge the drift alert')
            return 'Drift history is unavailable.', 503
        return redirect(url_for('show_dashboard'))

    # Явно фиксируем текущий датасет как эталон.
    # Последующие загрузки его не перезаписывают.
    if request.method == 'POST' and request.form.get('dashboard_action') == 'set_drift_baseline':
        baseline_filename = session.get('baseline_profile_filename')
        if not baseline_filename:
            baseline_filename = f'{uuid.uuid4().hex}.json'
        try:
            baseline_profile = create_baseline_profile(
                df,
                dataset_name=session.get('dataset_name', dataset_filename),
            )
            save_baseline_profile(
                baseline_profile,
                baseline_profile_path(baseline_filename),
            )
            session['baseline_profile_filename'] = baseline_filename
        except (OSError, ValueError):
            app.logger.exception('Could not save the baseline profile')
            return (
                'Could not save the current dataset as the baseline.',
                400,
            )
        return redirect(url_for('show_dashboard'))

    drift_report = None
    drift_error = None
    drift_history = []
    drift_alerts = []
    baseline_filename = session.get('baseline_profile_filename')
    if baseline_filename:
        try:
            baseline_profile = load_baseline_profile(baseline_profile_path(baseline_filename))
            drift_report = compare_to_baseline(df, baseline_profile)
        except (OSError, ValueError):
            app.logger.exception(
                'Could not compare the dataset with the baseline profile'
            )
            drift_error = (
                'The baseline profile is unavailable or corrupted. '
                'Save a new baseline.'
            )

    if drift_report is not None and drift_store is not None:
        try:
            drift_store.record_run(
                drift_report,
                batch_id=dataset_filename,
                dataset_name=session.get('dataset_name', dataset_filename),
            )
        except (sqlite3.Error, TypeError, ValueError):
            app.logger.exception('Could not record the drift event')
            drift_store_error = (
                'Could not save the result to the '
                'drift history.'
            )

    if drift_store is not None:
        try:
            drift_history = drift_store.list_runs(limit=10)
            drift_alerts = drift_store.list_alerts(limit=10)
        except sqlite3.Error:
            app.logger.exception(
                'Could not read drift history'
            )
            drift_store_error = (
                'Drift history is temporarily unavailable.'
            )

    # Получаем список подходящих колонок для целевой переменной
    selectable_columns = [col for col in df.columns if df[col].nunique() >= 2]

    # Обработка выбора пользователя
    selected_target = request.form.get('target_column')
    if not selected_target or selected_target not in df.columns:
        selected_target = selectable_columns[0] if selectable_columns else None

    try:
        # Генерация данных для дашборда
        kpis, top_charts, tables, summary, sparklines, ai_summary, ml_card = generate_dashboard_data(df, selected_target)

        return render_template(
            'dashboard.html',
            kpis=kpis,
            top_charts=top_charts,
            tables=tables,
            summary=summary,
            sparklines=sparklines,
            ai_summary=ai_summary,
            ml_card=ml_card,
            drift_report=drift_report,
            drift_error=drift_error,
            drift_store_error=drift_store_error,
            drift_history=drift_history,
            drift_alerts=drift_alerts,
            baseline_configured=bool(baseline_filename),
            selectable_columns=selectable_columns,
            selected_target=selected_target
        )
    except Exception:
        app.logger.exception('Could not build the BI dashboard')
        return "<h2>Could not build the dashboard.</h2>", 500



if __name__ == '__main__':
    debug_mode = os.getenv('FLASK_DEBUG', 'false').lower() == 'true'
    app.run(debug=debug_mode, port=int(os.getenv('PORT', '5001')))
