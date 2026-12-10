# Data Prism architecture

This document describes the current system boundaries and the reasoning behind them. It reflects the implementation in the repository rather than a hypothetical future platform.

## Design goals

Data Prism is built around four goals:

1. Produce useful tabular-data analysis with minimal configuration.
2. Keep important findings auditable through metrics, sample sizes, baselines, and diagnostics.
3. Prevent common evaluation mistakes such as target leakage and preprocessing on holdout rows.
4. Support both interactive exploration and repeatable drift-monitoring jobs.

It is not currently designed for distributed training, real-time streaming, multi-tenant authorization, or automatic model deployment.

## Runtime contexts

```mermaid
flowchart TB
    subgraph Interactive[Interactive Flask application]
        U[Browser] --> W[web_app.py]
        W --> DG[Dashboard generator]
        W --> VD[VibeDash blueprint]
        VD --> JQ[Bounded job dispatcher]
        JQ --> JS[(Analysis job SQLite)]
        VD --> DC[(Decision case SQLite)]
        JQ --> AN
        DG --> AN[Analysis engines]
        VD --> AN
    end

    subgraph Monitoring[Repeatable monitoring]
        C[monitor_drift.py] --> DD[Drift engine]
        API[Monitoring API] --> DD
        DD --> DS[DriftStore]
    end

    AN --> R[HTML / PDF output]
    DS --> SQ[(SQLite)]
    DD --> BP[(Aggregate baseline JSON)]
```

The same drift algorithms and persistence layer are shared by the browser, API, and CLI. This reduces the chance that interactive and automated checks produce different answers.

VibeDash applies one evidence-chart theme after chart construction. The shared
theme owns business-readable axis labels, semantic number formatting, restrained
colour, responsive Plotly controls, and accessible contrast. Chart styling does
not generate findings or causal claims; those remain the responsibility of the
evidence and statistical engines.

Axis roles come from the confirmed column profiles (or the shared profiler
when no contract is supplied), not the storage dtype. Category/identifier codes
use discrete axes and unformatted hover labels, so numeric codes such as season
`1, 2, 3, 4` do not acquire intermediate ticks or SI prefixes. Values and trace
ordering are unchanged. Grouped bar `count`, `nunique`, and `size` results use a
numeric count axis rather than the source column's category or monetary unit.

Automatically generated VibeDash specifications pass through a conservative
semantic boundary before rendering. The boundary deduplicates and caps KPI
cards, infers currency and percentage display units from column semantics,
removes gauges that have no user-supplied target, and rejects date rankings and
unknown chart columns. Date-like and near-unique text fields are also excluded
from categorical `Top Values` audit tables. The fixed synthetic demo keeps its
explicit versioned specification and does not depend on these prompt heuristics.

For uploaded data, the same boundary first profiles values as well as column names.
Parseable date strings become temporal axes; sequential integer fields and
identifier names are excluded from measures; low-cardinality integer codes
become categories unless their names carry an explicit measurement meaning.
Exact column names mentioned in the request are prioritized for metrics,
trends, and grouped comparisons, while explicit English or Russian exclusions
are enforced again after optional LLM output. Before an uploaded single-dataset
VibeDash job is created, the browser presents that proposal as an editable
`confirmed-semantic-contract-v1`: role, numeric unit, optional target/time
selection, and predictive exclusion are explicit. Any edit removes confirmation.
The server then validates the submitted contract against the actual CSV and
fails closed on schema drift, incompatible dtype/role pairs, invalid units,
multiple target/time fields, or target/identifier leakage into predictors.

The deterministic analysis stack shares the initial data-aware role proposal
through `src/column_semantics.py`. Every profiled field receives exactly one role:
`measure`, `category`, `temporal`, or `identifier`. Dashboard specification,
evidence findings, statistical validation, anomaly/segment analysis,
two-period inference, drift profiling, and predictive feature preparation use
that assignment instead of treating every numeric dtype as a measured
quantity. This prevents row numbers and integer category codes from entering
correlations, mean comparisons, anomaly models, or regression features merely
because pandas stores them as numbers. True/False columns are categories. A
name such as `day`, `month` or `time` makes a column temporal only when its
values are calendar years (1800-2100) or parse as dates in that range;
weekday names, meal times, durations such as "15 min" and month numbers 1-12
are categories or measures. Integers with at most 20 values, or at most 50
values that cover under 2% of rows, are categories. When a table has both a
date and a year column, the semantic contract proposes the date as the time
axis. In the single-dataset VibeDash flow,
`src/semantic_contract.py` overlays the user-confirmed role and unit onto fresh
aggregate profiles before dashboard specification, evidence findings,
statistical validation, anomaly/segment analysis, charts, and audit tables.
Two-period VibeDash comparison validates a confirmed contract for each input,
requires matching roles and units on shared fields, and supplies these profiles
to both Welch inference and the in-memory drift calculation. Standalone drift
interfaces and the standalone predictive API still consume the heuristic shared
profile and are follow-up integrations.

## Component map

| Component | Responsibility | Does not own |
| --- | --- | --- |
| `web_app.py` | Flask configuration, upload/session workflow, dashboard route, health endpoints | Statistical or ML algorithms |
| `src/observability.py` | Request correlation, structured application logs, deployment version, response safety headers | External log storage or tracing backend |
| `src/data_loader.py` | Format validation, bounded loading, normalization | Business interpretation |
| `src/column_semantics.py` | Shared data-aware analytical roles used by supported deterministic engines | Confirmed domain meaning or user-authored schema overrides |
| `src/semantic_contract.py` | Bounded proposal, validation, fingerprinting, and confirmed profile overrides | Domain truth, ontology management, or standalone drift/direct ML confirmation |
| `vibedash/comparison_semantics.py` | Matching roles and units across two confirmed schemas and schema-only audit metadata | Scale conversion, currency conversion, or proof that row/population definitions match |
| `src/statistical_primitives.py` | Validated Pearson intervals, Welch inference, Hedges' g, Benjamini–Hochberg FDR, PSI, and total-variation calculations shared across engines | Eligibility rules, semantic interpretation, or causal claims |
| `src/repeated_entities.py` | Finds the column whose values repeat the same player, patient, store or customer, preferring a coarser nesting level when it has enough entities | Proof of the sampling design; two-way clustering |
| `src/cluster_inference.py` | Least squares with CR2 cluster-robust errors, Bell-McCaffrey degrees of freedom for one contrast and a moment-matched F test for several | Random-effects or mixed models |
| `src/demo_data.py` | Deterministic synthetic SaaS data for the product demo | User data or production fixtures |
| `src/data_analyzer.py` | Descriptive profiling and data-quality checks | Predictive modelling |
| `vibedash/insight_engine.py` | Deterministic evidence-backed findings | Causal claims |
| `vibedash/readiness_engine.py` | Pre-analysis quality, schema, privacy, and coverage contracts | Domain approval or source-data correction |
| `vibedash/decision_brief.py` | Deterministic ranking of evidence, decision risk, and next actions | Autonomous business decisions |
| `vibedash/decision_cases.py` | Session-scoped evidence snapshots, decision commitments, outcomes, and bounded retention | Identity, collaboration, or causal attribution |
| `vibedash/account_export.py` | In-memory, bounded serialization of account-owned job and decision-case metadata | Raw datasets, prompts, filenames, schema/session data, global pilot metrics, or durable export artifacts |
| `vibedash/billing_routes.py` | The billing screen moved out of `routes.py`: monthly limits, pricing, checkout, the signed payment webhook, terms and privacy policy | Identity (taken from `routes.py`) or payment processing (left to the merchant of record) |
| `vibedash/accounts.py` | Pilot credentials, login throttling, one-time recovery-code hashes, schema migration, and password-derived session revocation | Email delivery, identity verification, enterprise SSO, or support-side account recovery |
| `vibedash/pilot_metrics.py` | Opt-in lifecycle measurement, bounded retention, feedback, and read-only aggregate reports | Customer identity, source rows, or proof of demand |
| `src/runtime_backup.py` and `runtime_backup.py` | Offline bounded snapshots, integrity verification, and fail-closed restore into a new directory | Hosting persistence, encryption, authenticity, scheduling, or account recovery |
| `src/runtime_state.py` and `runtime_state.py` | Stable state-directory identity, secret-free readiness status, and wrong-mount detection | Physical durability, backup freshness, recovery success, or distributed consistency |
| `vibedash/statistical_engine.py` | Hypothesis tests, confidence intervals, effect sizes, FDR | Experiment design |
| `vibedash/anomaly_segmentation_engine.py` | Fixed-budget anomaly review ranking, gap-statistic clusterability gating, and subsample-tested exploratory segmentation | Estimated anomaly prevalence, confirmed incidents, or a production clustering service |
| `vibedash/analysis_jobs.py` | Atomic job states, scoped lifecycle persistence, queue capacity, bounded background dispatch | Distributed task execution |
| `vibedash/audit_manifest.py` | Versioned dataset, schema, request, specification, and evidence fingerprints | Raw-row persistence or identity management |
| `src/quality_evaluation.py` | Known-signal and null-signal regression scenarios across evidence, statistics, anomaly/segmentation, and prediction | Domain certification or causal validation |
| `src/ml_predictor.py` | Train-only preprocessing, exact target-proxy checks, cross-validated model selection, untouched-holdout metrics, baseline/permutation support, and explainability | Temporal leakage proof, model serving, or retraining |
| `src/forecasting.py` | Daily single-series tasks, explicit issue date with available-history-only input or compatible retrospective mode, fixed release delay, isolated temporal selection/holdout and separate future refit | Variable delays, revised target vintages, exogenous feature availability, calibrated intervals, serving or monitoring |
| `src/forecast_policy.py` | Validate predeclared decision criteria, calculate asymmetric error penalties and evaluate conjunctive holdout requirements | Inferred business intent, realized financial value or deployment approval |
| `src/forecast_artifact.py`, `predict_forecast.py` | Explicit local JSON model/reference snapshots, bound training prefix, frozen inference from newly released history without fitting | Hosted ownership/storage, authenticating imported snapshots, live quality monitoring, promotion or automatic retraining |
| `src/forecast_ledger.py`, `forecast_ledger.py` | Opt-in private local SQLite issuance/outcome journal, frozen paired references, fixed-delay matching, partial coverage, explicit revisions and logical deletion | Hosted ownership or durability, verified prospective issuance/release timestamps, alerts, drift inference, promotion or retraining |
| `vibedash/forecast_models.py` | Scope-bound model and outcome tables, runtime-identity/persistence gate, frozen inference and shared account-deletion fence | Physical durability, idle-time cleanup, activation or retraining |
| `vibedash/forecast_prediction.py` and account prediction route | Bounded transient history CSV, private forecasts and explicit forecast retention under the existing owner and expiry gate | Verified historical issuance or automatic fit |
| `vibedash/forecast_outcomes.py`, `vibedash/forecast_series.py` and account forecast view | Bounded actuals CSV, delay-aware matching, explicit account-owned series binding, versioned facts and paired errors per forecast | Verified business series identity or release times, alerts or promotion |
| `src/forecast_backtest.py`, `src/forecast_scoring.py` | Three fixed past issue dates on the uploaded series, available-prefix isolation, independent outer scoring and references, retained failures and aggregate audit view | Independent unseen acceptance, final future reselection, model serving or live quality monitoring |
| `vibedash/forecast_tasks.py` | Bind opt-in daily forecasting to confirmed target/time/units/fixed availability delay, preflight and worker revalidation, count-domain warning and aggregate audit metadata | Inferred task intent, independently verified release times, variable delays or production model approval |
| `vibedash/task_capabilities.py` | Industry-independent catalogue of confirmed VibeDash workflows, explicit task admission, no silent substitution and worker routing checks | Free-text intent understanding, dataset eligibility, legacy Python feature certification or professional equivalence |
| `vibedash/task_brief.py` | Bounded explicit question/row-unit/deliverable review, field-specific clarification, semantic fingerprint binding and worker revalidation; aggregate audit omits free text | Truth of business definitions, natural-language intent inference, task eligibility or permission for operational use |
| `src/model_reliability.py` | Split stability and supported subgroup diagnostics | Fairness certification |
| `src/data_drift.py` | Aggregate profiles and baseline-to-current comparisons | Persistent storage |
| `src/drift_store.py` | SQLite run history, retention, deduplication, alerts | Drift calculation |
| `src/monitoring_api.py` | Authentication, validation, HTTP representation | Interactive user sessions |
| `monitor_drift.py` | Job configuration, stable JSON output, automation exit codes | Scheduling infrastructure |

## Interactive analysis flow

```mermaid
sequenceDiagram
    participant User
    participant Flask
    participant Readiness
    participant Loader
    participant Engines
    participant Report

    User->>Flask: Upload supported tabular file
    Flask->>Readiness: In-memory dataset preflight
    alt Blocking issue detected
        Readiness-->>User: Evidence and remediation; no job created
    else Analysis allowed
        Readiness-->>Flask: Score, warnings, and contract
    end
    Flask->>Loader: Validate and load bounded dataset
    Loader-->>Flask: DataFrame + truncation status
    Flask->>Engines: Profile, validate, model, diagnose
    Engines-->>Flask: Structured evidence and visualizations
    Flask->>Report: Render dashboard / HTML / PDF
    Report-->>User: Interactive and downloadable result
```

Uploaded source files receive server-generated identifiers. The main workflow stores a normalized CSV working copy for the session; these runtime files are excluded from version control.

The VibeDash landing page also exposes a one-click demonstration path. For user uploads, a JavaScript client first calls the readiness endpoint, which reads the request stream and returns aggregate checks plus a schema-only semantic proposal. No Data Prism preflight working copy is retained. If analysis is allowed, the user must confirm the semantic contract before the client can create a session-scoped job. The job route rereads the CSV, revalidates the contract, and only then persists the job payload. The browser polls its non-sensitive status representation and opens the stored result after the job reaches `completed`. The bounded dispatcher atomically claims queued work so duplicate polls cannot execute one job twice. Direct synchronous upload clients are held to the same semantic confirmation boundary; the fixed synthetic demo receives a deterministic server-confirmed contract.

The demo generates a fixed synthetic dataset and uses a versioned dashboard specification, bypassing optional prompt interpretation so it remains reproducible across machines. Both synchronous and background entry points call the same analysis-and-session pipeline.

On completion, that shared pipeline creates a deterministic decision brief with at most three priorities, each tied to calculated evidence, an explicit decision risk, and a verification action. It then stores a bounded audit manifest with the dashboard session. The background lifecycle also stores the manifest in the job record. The history route queries recent jobs by the signed guest-browser or pilot-account scope; status, result, history, and manifest endpoints never authorize by a job identifier alone. Version 4 manifests include the analysis contract and deployment version, SHA-256 fingerprints, schema metadata, the confirmed schema-only semantic contract and its fingerprint, coverage and truncation fields, readiness and brief summaries, and evidence counts. They do not include source row values.

Manifest v4 distinguishes `anomaly_candidate_total_count` (the validated detector's flagged count, or null when unknown/inconsistent) from `anomaly_candidate_displayed_count` (the retained top-N list length). The historical v3 `anomaly_candidate_count` described the displayed list, not the total. Account exports preserve those older fields without reinterpreting them; this metadata revision does not change the `vibedash-evidence-v3` analytical contract.

The owned dashboard HTML export embeds trusted local CSS, the resize controller, and exactly one Plotly runtime from the installed Python package. It preserves the rendered document rather than nesting it in another HTML document. Export mode omits remote fonts, CDN scripts, relative asset links, forms, and session navigation. Missing assets fail the export instead of silently producing a partial report. An embedded CSP denies network access while permitting inline chart code and styles; this packaging validation is not a sanitizer for arbitrary third-party HTML. The file includes the report's source preview and chart data, unlike the schema-only manifest: downloaded copies must be treated as data-bearing and remain outside server retention/deletion controls. Export creation still uses the existing scoped authorization, write fence, runtime storage, and retention policy.

A completed background result can create a decision case from one Decision Brief priority. The case stores an immutable, bounded evidence snapshot plus the user-defined owner, decision, success metric, target, and review date. Outcome updates move it between `tracking`, `validated`, `invalidated`, and `cancelled`; terminal states require an observed-result note, while validated and invalidated states additionally require a complete numeric baseline, observed value, shared unit, and observation period. A pure validator canonicalizes bounded finite decimals, checks the period ordering, and recomputes absolute and relative change. The additive SQLite JSON column defaults to an empty object for legacy cases, so older narrative outcomes remain readable without being represented as structured measurements. Both reads and writes require the same signed guest-browser or pilot-account scope, and form writes require a session-bound CSRF token. The case intentionally outlives the shorter analysis-artifact window, so the snapshot remains useful after the source result expires.

An owned active decision case can also download an in-memory RFC 5545 `.ics` all-day review reminder. Its UID is derived from the case identifier, its timestamp from the immutable case creation time, and its content from already bounded case fields. Calendar text is escaped and UTF-8 lines are folded before the response is returned with private, no-store and nosniff headers. There is no server-side calendar connection or reminder scheduler.

The decision workspace derives a review queue from the already scoped case list without adding another persistence layer. Tracking cases are classified as overdue, due today, due within seven days, or scheduled later and ordered by review date; non-tracking cases are classified as closed and ordered by their last update. Counts and filters are calculated only after the store has applied the current guest-browser or pilot-account scope.

`GET /vibedash/decisions/<case_id>/report.html` produces an owned, in-memory standalone decision report. A strict view builder copies only approved bounded fields from the stored case and evidence snapshot and revalidates any structured outcome measurement; source rows, unrecognized snapshot fields, and untrusted derived values are excluded. The document contains inline trusted CSS but no scripts, forms, external assets, or private route links, and the response applies private/no-store, nosniff, frame denial, no-referrer, and restrictive CSP headers. The exported copy is not persisted by Data Prism and is outside subsequent retention or deletion controls.

The decision workspace derives a bounded outcome summary from the already scope-filtered retained cases. A separate read-only query uses the HMAC-derived token for that same scope to summarize only its complete fixed-choice pilot value responses. The browser receives no scope token, job identifier, raw feedback row, global cohort total, or data from another scope; missing responses remain missing rather than being interpreted as negative outcomes.

The workspace can also produce `pilot-evidence-receipt-v1`, an in-memory JSON receipt for the current signed scope. Generation runs behind the analysis store's open-scope fence and reuses the locked SQLite connection for decision and pilot-metric reads, so account deletion cannot interleave a partial receipt. The builder copies only allowlisted aggregate counters, fixed-choice value distributions, retention windows, and the bounded service version. It excludes every scope, account, job, and case identifier as well as user-entered text and dataset metadata. The response is CSRF-protected, private/no-store, download-only, and capped at 64 KiB. It is a portability mechanism for an ephemeral pilot, not an identity attestation or causal/business-value claim.

### Account export boundary

An authenticated pilot account can submit `POST /vibedash/account/export.json`
from the account settings page with the account-authentication CSRF token. The
route resolves the account first, derives its deterministic account scope, and
reads only that scope from the job and decision-case stores. It requests one
bounded page from each store: the newest 50 jobs and newest 100 decision cases;
the serialized document carries explicit truncation flags when older records
exist. No account, scope, job, or case identifier is accepted from the HTTP
request.

The export is an in-memory JSON download named from the first 12 characters of
the account id. It can include a revalidated structured outcome measurement,
but intentionally excludes raw datasets, prompts, filenames, schema/session
data, and global pilot metrics. Builder or serialization failures return a
generic response and never log account-owned content. The route does not create
a file or extend artifact retention.

### Account deletion boundary

The account settings page also submits `POST /vibedash/account/delete` with the
account-authentication CSRF token, current password, and an exact `DELETE`
confirmation. The route resolves the authenticated account and its deterministic
analysis scope; it does not accept an account id or scope id from the request.
Deletion is refused while that scope has queued or running jobs, so the user
must retry after active work completes. Once idle, the local implementation
fences the scope and purges the account record, account-owned jobs and decision
cases, opt-in pilot measurements, and server artifacts whose ownership can be
identified safely from persisted scope metadata.

The account SQLite store, analysis-job SQLite store, and filesystem artifact
cleanup are separate boundaries and therefore do not provide a cross-store
atomic deletion guarantee. A cleanup failure is retryable; an artifact whose
ownership cannot be established is deliberately left for normal retention
cleanup rather than guessed. Classic analysis and monitoring state is not
account-owned by this flow. Local copies/downloads and historical offline
backups are outside the server's control and are not erased. Free-host
ephemerality may remove any of this state earlier after a restart or redeploy.

### Two-period comparison boundary

The VibeDash landing page's **Compare two periods** form accepts two CSV snapshots: a baseline and a current period. CSRF-protected preflight reads both streams through the same bounded loader used by the queue and worker, normalizes column-name whitespace, checks readiness, and returns schema-only role/unit proposals. No application working copy is retained by preflight. The browser discards proposals and confirmation when either file changes and ignores late preflight responses. The user confirms matching row units, definitions, scales, and currency. The job route validates both contracts against the actual uploaded frames and rejects role/unit conflicts on shared columns. The worker repeats this validation and produces `period-comparison-v2`, with a comparison manifest v2 containing both semantic fingerprints. Historical v1 reports and account exports remain readable; older queued jobs without confirmation fail closed and clean up their inputs rather than silently adopting inferred definitions.

The result combines schema changes and distribution drift with numeric current-minus-baseline mean deltas. Both drift profiles and candidate selection use the confirmed roles; missing/new columns still produce schema diagnostics. Shared measures that have sufficient finite observations are tested with Welch's independent-samples t-test; each tested metric includes a 95% confidence interval and Hedges' g, and raw p-values are adjusted with Benjamini–Hochberg FDR. Numeric values are not rescaled. Ratio/percent means display as percentages, deltas/intervals as percentage points, and relative changes remain separate. Currency remains in the user's confirmed common currency with no inferred symbol. The comparison is observational and non-causal: seasonality, population-mix changes, confounding, or row dependence can account for observed changes. Agreement on metadata does not prove matching business definitions.

The comparison resource contract is bounded in both request and process memory: each file is limited to 100,000 rows and 100 columns; the pair is limited to 100,000 combined rows and 100 combined columns, 100 MiB of uploaded bytes, and 256 MiB of combined in-memory frames. Inferential work is capped at 32 candidate metrics, with up to 8 displayed and a minimum of 8 finite observations in each period for a test. These limits apply to the comparison as a whole where stated, so two individually valid files cannot exceed the combined budget.

`POST /vibedash/comparisons/jobs` creates the job. The browser polls `/vibedash/jobs/<job_id>`, then follows `/result`; `/manifest` exposes the aggregate-only reproducibility manifest, `/comparison-report.html` downloads a completed comparison as a server-named standalone HTML document, and `/history` lists recent jobs for the same signed guest-browser or pilot-account scope. The report endpoint loads only the job's scoped retained session, renders in memory with trusted CSS inlined, and does not persist an export artifact or extend retention. The two source CSVs are removed after worker processing (including failure cleanup). The aggregate result, session record, manifest, and report availability follow `VIBEDASH_RETENTION_HOURS` (24 hours by default); browser Print/Save as PDF is supported by print CSS, without server-side PDF generation. This flow does not provide durable storage or paid/production guarantees.

## Model-evaluation boundary

The predictive block is an evaluation pipeline rather than an AutoML deployment service.

1. A target is selected explicitly or inferred from suitable columns. An explicitly missing target fails instead of silently falling back. Dated data requires a forecast task or an explicit independent-row sampling-design assertion before the legacy random split is allowed.
2. Identifier-like, constant, unsupported, and high-cardinality leakage risks are removed. Exact target copies, exact reversible low-cardinality encodings, and explicitly named exact affine target derivatives are also excluded.
3. Data is split before preprocessing.
4. Imputation, scaling, and one-hot encoding are fitted only on training rows.
5. Candidate model families are compared with cross-validation inside the training partition.
6. The selected pipeline is evaluated once on the reserved holdout partition.
7. A fixed-holdout target-permutation test asks whether the observed improvement over the naive baseline is stronger than chance under the documented threshold.
8. Results include the structured support decision, model diagnostics, holdout permutation importance, and reliability notes.

This design supports honest exploratory evaluation. A positive support decision requires both improvement over the naive baseline and a holdout permutation p-value at or below 0.05. It does not establish feature availability at prediction time, causal validity, fairness, robustness under drift, or production readiness; those still require domain and temporal validation.

Forecasting many series at once (stores, products, meters) is benchmarked separately in [PANEL_FORECAST.md](PANEL_FORECAST.md): one gradient-boosted model for all series against naive, seasonal naive, Naive2 and Theta, scored with the M4 measures and called better only when bootstrap intervals over series agree for the typical and the average error.

Every engine's conclusion is also summarised in one shared format, a *finding* with a verdict from a closed list, an evidence level, the effect with its interval, checks and limitations, and every engine is described by a passport in an engine catalog; see [RESULT_CONTRACT.md](RESULT_CONTRACT.md). The dashboard data carries these findings under `findings`, and a report in two levels built from them under `two_level_report`: the answer in plain words, checked so that it adds no number, cause or certainty the findings do not contain, and the expert detail of the same findings; see [TWO_LEVEL_REPORT.md](TWO_LEVEL_REPORT.md). A domain pack, a configuration file per field, reads the columns as the field's metrics, runs the field's checks and suggests questions; the dashboard data carries this reading under `domain`; see [DOMAIN_PACKS.md](DOMAIN_PACKS.md). Before any of this, personal data in the table is replaced with keyed codes when the table is read, and analyses, downloads and deletions are written to a hash-chained audit log; see [PRIVACY.md](PRIVACY.md) and, for a server without internet, [ON_PREM.md](ON_PREM.md). On a hosted server, paid plans set how many analyses an account runs a month; payment, tax and invoices are left to a merchant of record, and the server learns the plan only from signed webhooks; see [BILLING.md](BILLING.md).

Before any engine runs, the data profiler names what kind of data the table is (table, time series, panel, experiment or before/after) from its time axis, repeating units, test split and dated change, and which catalog tasks fit; see [DATA_PROFILE.md](DATA_PROFILE.md). The dashboard data carries it under `data_profile`.

The task router then picks one catalog task for the user's question, from an explicit choice or cue rules in English and Russian, and checks it against the profile: it routes, asks back, or says what the data cannot answer and what it can; see [TASK_ROUTER.md](TASK_ROUTER.md). The dashboard data carries it under `task_route`. When the route is a forecast of many series, the dashboard runs that forecast (`vibedash/panel_forecast_task.py`) with conformal prediction intervals and adds it under `panel_forecast`; when the route is a prediction per row, it runs `vibedash/prediction_task.py` (validation split by the data, a model ladder, calibration and a cost threshold; see [MODEL_SELECTION.md](MODEL_SELECTION.md)) and adds it under `prediction`. These two run because the router chose them; the other engines still run on every upload.

Daily forecasting is a separate bounded protocol, described in [FORECAST_EVALUATION.md](FORECAST_EVALUATION.md). It accepts explicit target/time/horizon settings, uses only available past target history (lags for learned methods; prefix summaries for constant baselines), selects methods and baselines on three expanding-prefix validation horizons, and reserves a final complete horizon for descriptive evaluation. The default candidate suite v2 adds historical mean/median to last-value and seasonal-naive references; explicit suite v1 remains available for reproducibility. Suite and baseline identities are included in new aggregate audits. It does not reuse the IID permutation-support gate or random-split reliability audit. A later future refit is labelled separately. Python and `evaluate_forecast.py` expose this engine. The opt-in VibeDash job adapter validates and binds the full history to confirmed semantics, settings and availability before queueing, then rechecks that binding in the worker. Ordinary evidence tasks do not implicitly train forecasts. Forecast audit metadata excludes per-day observations and predictions; the result/session remains data-bearing and subject to existing scoped ownership and temporary retention.

## Statistical-evidence boundary

### Question-aware evidence selection

Single-dataset VibeDash passes the original question into a schema-only
`analysis-focus-v1` context. Exact column names and conservative name aliases
(case, camel-case spaces and underscores) are shared with specification parsing.
Explicitly mentioned measures take priority; otherwise explicitly mentioned
categories or a confirmed target provide focus. Without these signals, the
engine retains its general exploratory scan. It does not infer business intent
from an LLM-generated specification. Existing explicit column-exclusion rules
also apply to descriptive and statistical discovery, not only to charts.

Strongest-correlation discovery requires a requested column in the pair;
trend and IQR discovery use requested measures, and concentration uses requested
categories. A weak or unsupported focused relationship is not replaced with an
unrelated stronger pair. Overview/readiness checks still cover the whole dataset.
Statistical candidates prioritize requested columns before the existing scan
caps; FDR is computed over the entire eligible bounded candidate family before
display ranking. Relevance sorting does not recalculate or improve p-values.
Changing which fields enter a capped scan can change the candidate family and
its correction; the reported candidate counts and existing scan notes remain.

The decision brief uses structured column provenance, not words in titles, to
select matching findings. It deduplicates a selected statistical relationship
and the same descriptive pair. Global sampling/readiness warnings remain visible;
dataset-wide anomaly review is labelled as such and follows focused findings.
This is exact-reference relevance, not general natural-language task understanding,
proof of domain usefulness, or detection of derived/part-whole relationships.
The standalone chat and legacy dashboard are not integrated with this context.

The statistical engine separates discovery from presentation:

- group differences use Welch-style comparisons where appropriate;
- reported results include effect sizes and confidence intervals;
- multiple hypotheses use Benjamini–Hochberg false-discovery-rate correction;
- correlation results are explicitly observational;
- small or unsupported samples are withheld rather than presented with false confidence.

The inferential engine, two-period comparison, and drift engine use the same
validated mathematical primitives rather than maintaining independent copies
of the formulas. Frozen reference examples cover Pearson/Fisher intervals,
Welch statistics and degrees of freedom, Hedges' g, Benjamini–Hochberg adjusted
p-values, PSI, and total variation distance. Seeded simulations additionally
guard against inflated null rejection rates, materially incorrect confidence
interval coverage, direction errors, and non-monotonic drift distances. These
checks validate implementation behaviour; they do not certify a dataset's
sampling process, independence assumptions, business semantics, or causality.

LLM summaries are optional and supplementary. They do not calculate the core metrics and are not required for deterministic analysis.

### Temporal inference eligibility

For single-dataset dashboards and statistical chat, the presence of a temporal
column (using the current semantic profiles, including confirmed overrides)
withholds ordinary IID Pearson/Welch inference before tests are executed.
The report uses `status=inference_withheld`, `inference_status=withheld`, no
p-values or confidence intervals, and `significant_test_count=null` (not zero
significant results). A date is a conservative risk indicator, not proof of
autocorrelation. No automatic lag-1 test or row shuffle can bypass this rule.
KPIs, tables, charts and descriptive relationships/time changes remain available;
relationship/trend support is labelled exploratory. The decision brief promotes
sampling-design review, not a validated statistical signal. Both report templates
and standalone HTML exports display the withholding reason.

Two designs are exceptions: data that follow several entities over time
(players by match, stores by day, patients by visit; see "Entities followed
over time") and one dated series with a long enough history (see "One dated
series"). A series too short for the window design stays withheld with
`series_too_short=true`. This does not establish independence for datasets
without dates, or change the separate two-period/drift/predictive engines. Those inference designs need their own review. Methodological basis:
[NIST consequences of non-randomness](https://itl.nist.gov/div898/handbook/eda/section2/eda251.htm)
and [SciPy Pearson assumptions](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.pearsonr.html).

### Repeated entities

Rows of one player, patient or store share whatever makes that entity
different, so they are not independent observations. Before any test, the
engine looks for a column that repeats entities (identifier role, an entity
name such as player/patient/store/customer, or a text column with more
repeating labels than the segment limit, or, next to a time column, a
category with at least 8 values that holds exactly one row per value and time
point, such as countries in a yearly panel). Columns named after the calendar
are never entities. A candidate with fewer than 8 values gives way to one with
enough (a two-league column does not hide the team column). Players nested in
clubs are clustered by club when there are enough clubs. The report carries
`design.entity_column`, the entity count and why the column was chosen;
`analysis_context["entity_column"]` overrides the choice.

With an entity column every test is clustered by it:

- group differences fit cell means by least squares with CR2 cluster-robust
  errors (Bell and McCaffrey 2002); one contrast uses Bell-McCaffrey
  Satterthwaite degrees of freedom, which shrink when only a few entities sit
  in one group (Imbens and Kolesar 2016); three or more groups use a Wald F
  test whose denominator degrees of freedom match the moments of the CR2
  covariance to a Wishart distribution (after Pustejovsky and Tipton 2018).
  When a rare group sits in a few clusters, that test can have under 4
  degrees of freedom (or none) and miss a clear difference between common
  groups; the overall p-value is then Bonferroni over the pairwise contrasts.
  The switch depends only on the design, so it keeps the error rate. Groups
  seen in fewer than 3 clusters are left out and listed, and an adjusted mean
  outside the observed values is shown at the boundary and flagged;
- two-level outcomes use the same model on 0/1 values; when both the outcome
  and the segment are fixed per entity, the exact or chi-square table test runs
  on one row per entity;
- correlations test the slope between standardised measures and also report
  the within-entity and between-entity correlations, flagging opposite signs;
- a group needs at least 3 entities and a file at least 8, otherwise inference
  is withheld with `reason=too_few_entities`.

The repeated-entity gate in `vibedash/group_quality.py` measures false alarms
on players, patients and unbalanced stores (about 4-6% at 1,000 seeds, against
28-73% when rows are treated as independent) and detection of a real team gap
and a within-store promotion lift (75-79%). Dependence through a second
repeating column (for example opponent as well as player) is not modelled.

### Entities followed over time

When dated rows also repeat an entity with at least 8 values, the statistical
engine tests them instead of withholding inference:

- every test is clustered by entity, which allows any dependence between one
  entity's rows over time (serial correlation, entity level, entity trend);
- one fixed effect per period is absorbed by demeaning within periods, so a
  trend, a season or a match day shared by every entity cannot create a
  relationship. `src/repeated_entities.panel_periods` picks the finest period
  (exact date, day, week, month, quarter, year) in which at least 90% of dated
  rows sit beside two or more other entities; if none exists, inference stays
  withheld;
- with absorbed periods the CR2 adjustment is `A_g = M_g^(-1/2) L_g^(-1/2)`
  with `L_g = I - H_D,gg`, which keeps the estimator unbiased under the working
  model and is checked against a dense computation with explicit period dummies;
- correlations report the within-period r (the tested quantity) next to the
  pooled r; group means and rates are period-adjusted;
- a column that is set for a whole coarser group at once (home/away for every
  player of a team on a date) is not tested when that group has fewer than 8
  values, because its members share whatever else happened to the group;
- the segments-over-time engine then compares only the entities themselves;
  segments made of several entities are left to the clustered tests.

`group_quality.evaluate_entities_over_time` checks false alarms on players by
match, stores by day and patients on irregular visit dates, and detection of a
team gap and a within-store promotion lift. Shocks shared by a whole team on
one date (beyond the date effect) are not modelled.

### One dated series

Most business files are one series: daily revenue, visitors and promotion
days, weekly sign-ups, monthly sales. Neighbouring rows depend on each other
and trends, the yearly season and the weekday rhythm move many columns
together, so row-level tests flag two unrelated growing series as strongly
related. When dated rows repeat no entity, `src/serial_windows.py` prepares a
window design and the statistical engine tests within it:

- the time axis is cut into contiguous windows. The window is the longest of
  week, month, quarter and year (day for timestamped records) that still gives
  at least 12 windows with four or more time points, and at least 8 are
  required; shorter histories are withheld, and the report says whether the
  history is short (`series_shortfall="short"`) or the time points are a year
  or longer apart (`"coarse"`), which no amount of history fixes;
- one fixed effect per window is absorbed, and a cubic trend, the yearly
  season (month-of-year terms for monthly data, three yearly harmonics
  otherwise) and day-of-week terms enter as nuisance columns, reduced to full
  rank after window demeaning. Comparisons therefore hold between rows of the
  same window that are comparable on these patterns;
- errors are CR2 clustered by window with Bell-McCaffrey degrees of freedom.
  With a fixed number of long contiguous windows this is valid for weakly
  dependent series (Bester, Conley and Hansen 2011); the nuisance columns sit
  in the regression, so leverage and degrees of freedom account for them;
- correlations report the within-window partial r (the tested quantity) and
  the pooled r in a limitation; group means and rates are adjusted, and effect
  sizes use adjusted values so a season that coincides with a segment does not
  inflate them;
- a category that rarely changes inside a window cannot be separated from time
  and is not tested (a methodology note says so); groups that appear side by
  side on the same dates (several plans per day) are left to the
  segments-over-time engine, which differences them date by date, and that
  engine skips the pairs listed in `design.tested_pairs`, so no pair is
  reported twice.

`group_quality.evaluate_single_series` checks false alarms on daily series
with AR 0.8 noise, independent random walks, promotions placed on weekends or
in high-season campaigns, weekly and monthly series, daily stock-out rates and
seasonal weather kinds with rare snow and fog spells, and detection of a
visitor-to-revenue link, a promotion lift and a rain effect next to those rare
kinds.
Hour-of-day patterns in timestamped records and dependence lasting longer
than a window are not modelled.

### Did a change work?

"Did the promotion from 1 May work in stores North and South?", "Сработала
ли акция с 01.05.2025?", "Did the 1989 law reduce sales in state 3?" ask for
the effect of a dated change, not for a pattern. `vibedash/change_effect_engine.py`
answers them; the estimators live in `src/change_effect.py`.

- **What changed and when.** The date is read from the question (ISO,
  `dd.mm.yyyy`, slash dates read day-first in Russian text, "1 March 2025",
  "March 1, 2025", "May 2024", or a bare year after since/after/in/с/после/в)
  together with a change word. Units named in the question become the changed
  units: text labels match as whole words, and a number counts only after the
  column name ("state 3"), so a year or an amount is never read as a unit.
  Without a date, a two-level on/off column (yes/no, 0/1, before/after, …)
  that switches on once per unit and stays on gives each unit its own start
  (staggered adoption); units on from their first row have no "before" and
  are left out, and a column that toggles back and forth is not a change. An
  on/off column is only used when the question is about a change or names
  the column.
- **Periods.** Rows are aggregated to day, week, month or year (at most 400
  periods; integer years 1800-2100 become yearly dates), summing counts and
  amounts and averaging other measures. Partly observed edge periods are
  dropped (not when rows are already a period apart, such as yearly records), and
  a period containing the change date is left out of both sides.
- **With comparison units** (at least two units without the change): the
  imputation estimator of Borusyak, Jaravel and Spiess (2024). Unit and period
  effects are fitted only on cells without the change, the untreated outcome
  of each changed cell is imputed from them, and the effect is the mean gap
  over at most 56 days / 26 weeks / 12 months / 12 years after each start.
  Already-treated units are never used as controls, so staggered starts with
  effects that grow over time are not biased the way the two-way fixed-effects
  regression is. The p-value is randomization inference: the start schedule is
  reassigned across units (all assignments when there are at most 5,000,
  otherwise 999 random ones), ranking the effect divided by the changed
  units' pre-period residual spread (large panels get fewer random
  reassignments, never fewer than 199, so one test refits at most about
  20 million unit-period cells). The smallest attainable p is reported; when
  it exceeds alpha (for example one changed unit among 10) the verdict is
  `too_few_units` instead of a non-significant result that could never have
  been significant. The interval is the effect ± the 95th percentile of the
  placebo effects.
- **Parallel trends.** The same test is run with the change moved 14 days /
  4 weeks / 3 months / 3 years earlier, using only data before the real
  change. A significant pseudo-effect (p ≤ 0.05) at least a quarter of the
  estimated effect gives `pretrend_violation`: no effect is claimed, and the
  person is told to pick comparison units that moved alike before.
- **Without comparison units** (everything changed together): the level of
  the series over `w` periods after the change is compared with the `w`
  before (`w` from 28 days / 8 weeks / 6 months / 3 years down to 7 / 4 / 3 / 2
  until there are enough reference dates). The same jump measured at every
  other date gives the usual drift and spread; with a year of history before
  the change, the same period a year earlier is subtracted first, removing the
  yearly season. The p-value uses a t reference with
  `placebo dates // w - 1` degrees of freedom, because overlapping placebo
  windows are not independent. The report says plainly that anything else
  that happened on the same date is mixed into this estimate.
- **Several measures** (up to three, the question's focus first) are corrected
  with Benjamini-Hochberg. The decision brief always puts the answer first,
  whatever it is: an effect, no detectable effect with its interval and the
  smallest effect the data could detect, or why it cannot be told.

`vibedash/change_effect_quality.py` (`evaluate_change_effect`) runs the whole
engine on tables with known truth. At 200 seeds: false alarms 3% (5 of 20
stores named, shared market trend), 6% (on/off column, five start dates),
2.5% (one of 39 states, yearly) and 4% (one daily series with trend, seasons
and AR noise); detection 99% (+5% in five stores), 92% (−20% in one state)
and 98.5% (+13% jump in one series); stores already pulling ahead before the
change are never reported as an effect; with three start dates and an effect
that grows each day the mean estimate is within 3% of the truth. The naive
alternatives score 26% / 14% / 58% / 38% false alarms (t-test after vs before),
100% on drifting stores (no parallel-trends check) and 31% bias (two-way fixed
effects).

On the California tobacco law (Proposition 99, 1989; 38 other states,
1970-2000) the engine estimates −27.4 packs per person per year over
1989-2000 (−31%), the same order as the synthetic-control gap of Abadie,
Diamond and Hainmueller (2010), with p = 0.10: with one changed
state, randomization inference needs it to be the most extreme of about 20
states to reach 0.05, and California is the 4th. Synthetic-control weighting,
which reaches p ≈ 0.03 on this case, is not implemented; nor are covariates,
anticipation periods or effects that switch off again.

### Which variant won? (A/B tests)

A randomized experiment answers "did it work?" far more reliably than any
before/after comparison, but only when it is read correctly.
`vibedash/ab_test_engine.py` reads one; the statistics live in `src/ab_test.py`.

- **Finding the experiment.** The split is a column with 2-6 groups, each with
  at least 1% of rows (one row per group is enough in a small summary table).
  It is used when the question is about an experiment (A/B, split test,
  variant, сплит, эксперимент, ...) or when it is unmistakable: a variant-like
  name (group, variant, arm, bucket, version, ...) *and* a label that says
  control, treatment, test or variant (bare A/B or old/new also name ordinary
  groups, so they need the question). A yes/no outcome is never taken for the
  split. The control is the level called control (or A, old, baseline, ...);
  otherwise the first label in order, and the report says so. When the table
  is dated and a variant ran mostly outside the control's dates, the engine
  refuses: that is a before/after comparison, not a randomized test.
- **The user is the unit.** When an identifier repeats (orders, sessions),
  every metric is rolled up per user first: yes/no metrics as "at least once",
  amounts and counts summed, other numbers averaged, plus rows per user. Users
  seen in more than one variant are excluded and counted. Testing event rows
  as independent is the most common way to "find" a winner in noise (42% false
  wins in the gate below). Whole-number codes unique per row (`userid`) are
  identifiers, never metrics.
- **The split check comes first.** A chi-square test of users per variant
  against the planned split (equal, or the shares written in the question,
  such as "90/10") flags a sample-ratio mismatch below p = 0.001. Then no
  winner is named: lost or moved users make the groups differ in more than the
  variant.
- **Effects.** Each variant is compared with the control by a Welch test on
  per-user values (yes/no metrics become rates). The relative lift has a
  Fieller interval, which excludes zero exactly when the test is significant
  and keeps 95% coverage on skewed revenue where the symmetric delta interval
  dropped to 88% (300 users per group). Summary tables (visitors and purchases
  per variant, or per variant and day) are compared as two proportions after
  summing; ratio metrics per user use the delta method. Every result carries
  the effect the test would detect 80% of the time, so "no difference" is never
  read as "no effect".
- **CUPED.** When a metric has a value from before the test (same name with
  before, pre, baseline, prev, ...), the pooled regression slope removes what
  that value predicts (Deng et al. 2013). It is skipped when the pre-test value
  differs between variants (p < 0.001: probably measured after the start) or
  explains under 1% of the variance.
- **Decision.** The first metric decides: the question's focus, else a
  conversion-like yes/no column, else the first yes/no, currency, then other
  metric. Variants are compared on it with a Holm correction. The other
  metrics (at most five in total) are checks, corrected with Benjamini-Hochberg;
  names such as churn, refund, cancel, bounce or error mean lower is better.
  The recommendation is ship, trade-off (a winner that is reliably worse on a
  check), keep the control (no variant better and one is worse), no winner (with
  the detectable effect), too small (fewer than 100 users or 5 conversions per
  group), or fix the split. A second column that should match the split but
  sometimes does not (`landing_page` vs `group`) is reported; those users stay
  in their assigned group (intention to treat). A test shorter than a week gets
  a note.

`vibedash/ab_test_quality.py` (`evaluate_ab_tests`) runs the engine on
experiments with known truth. At 300 seeds: false wins 4.7% (A/A with four
metrics; naive "any metric" 15%), 5.0% (skewed revenue), 4.7% (orders of repeat
customers; naive row-level test 42%), 3.3% (three variants; uncorrected 7.7%)
and 0.0% (daily summary table, now read as checked every day; 5.0% when
read once); a +10% conversion lift at 40,000 users per
group is shipped in 84% of runs; a +4% spend lift with pre-test spend in 81%
(33% without CUPED); a 5% loss of treatment users stops the readout in 95%.

On public experiments the engine agrees with published analyses: Cookie Cats
(90,189 players, gate at level 30 vs 40) keeps level 30 because 7-day retention
falls from 19.0% to 18.2% (adjusted p = 0.005) while 1-day retention does not
differ reliably (p = 0.07); the Udacity landing-page test (294,478 rows) finds
no winner (conversion 12.1% vs 12.0%, p = 0.23) after excluding 1,895 users seen
in both groups and noting 1,998 rows where the page did not match the group.
#### Results checked every day (peeking)

A t-test p-value is valid only for one look at a sample size fixed in advance.
Teams open the dashboard every day and stop when it turns green; in
simulation, an A/A test checked every evening for 28 days and stopped at the
first p < 0.05 "wins" 27-29% of the time, not 5%. Lowering alpha by the number
of looks is not a fix: it still gave 8.9% false wins.

- **Always-valid p-values.** When the table is dated, the engine rebuilds what
  every daily check would have shown (cumulative users by their first
  timestamp; weekly when the test ran more than 120 days) and runs a
  mixture sequential probability ratio test (mSPRT, normal mixture,
  Johari et al. 2017). The p-value is the running minimum of 1/likelihood
  ratio and the confidence sequence is the intersection of the intervals at
  every look, so both stay valid however often and whenever the test was
  looked at or stopped. The mixture variance is the last look's variance times
  -2 log alpha + log(-2 log alpha + 1) (Howard et al. 2021). CUPED-adjusted
  values are used when the adjustment applies; Holm and Benjamini-Hochberg
  are applied to the sequential p-values as before.
- **Which reading applies.** Dated tables with at least three daily checks are
  read sequentially unless the question says the stop was planned in advance
  ("fixed horizon", "planned for 4 weeks", "заранее", ...); then, and for
  undated tables, the fixed-horizon test is used and the report says so.
- **Too early to call.** When the fixed test is significant and the always-valid
  test is not, the verdict is "too early to call" and the decision is "keep
  running": about max(ceil((f - 1) x days), 7 - days) more days, where f is the
  smallest sample factor at which the current difference would become
  conclusive. The estimate assumes the difference stays as large as it looks
  now; early differences usually shrink, so it is a lower bound.
- **Novelty.** For the primary metric of a test running at least six days,
  the relative lift of users who joined in the first half (by median first
  day) is compared with that of later users; a z-test on the gap flags a
  warning when p <= alpha and the early lift is larger. It is a warning, not a
  verdict: the decision still rests on the whole test.

Quality gate (300 seeds, 2,000 users a day for 28 days, 5% base conversion):
the stopped-when-green A/A test is shipped in 0.7% of runs (the naive last
p-value: 29%); a +15% lift run to the end is shipped in 86% (fixed test 97%:
the price of being allowed to look); a +25% lift only for the first two weeks
raises the novelty warning in 89%; an A/A test raises it in 4.7%. At a +10%
lift with 28,000 users per group, the always-valid test finds it 43% of the
time against 78% for a single planned look: if the stop date is fixed in
advance, say so in the question and the stronger test is used. On the Udacity
test the engine reads 23 daily checks, sequential p = 0.84, no novelty warning.

#### For whom did it work? (segments)

After "did it work?" comes "for whom?", and it is where most false findings in
experiments come from: split an A/A test by device, country and new/returning
(13 segments) and 45% of the time at least one segment "wins" at p < 0.05
(gate below). Calling a lift "only on mobile" because mobile is significant and
desktop is not is the same mistake: with the same +10% on every device, that
reading appears in 86% of runs.

- **Which columns may split users.** Only attributes fixed before the test:
  names such as device, platform, country, region, channel, source, segment,
  cohort, tier, age, gender, new/returning (yes/no columns only with names
  such as mobile, new, returning, guest), pre-test numbers split into quarters,
  and any column the question names. Other label columns are considered only
  when the question asks about segments. Outcome-like names (conversion,
  purchase, churn, ...) never split users. Two checks remove columns the variant
  may have changed: a chi-square test of segment by variant (p < 0.001: the
  shares differ, so the variant probably moved users between segments, such as
  a plan chosen after seeing the page), and, for event rows, a segment must not
  change between a user's rows in more than 5% of users.
- **One test per split.** The primary metric's effect is estimated in every
  segment (log of the ratio of means with a delta-method standard error, so
  "+10% everywhere" is one effect even when baselines differ; the difference
  of means when a mean is not positive). Cochran's Q then asks one question per
  split, "does the effect differ between these segments?", and the Q p-values
  are Holm-corrected across splits and variants. Segments with fewer than 200
  users per arm (or 5 conversions) are merged into "other"; at most ten
  segments and eight splits are read.
- **Shrinkage.** Each segment's effect is also shown shrunk toward the common
  effect by its noise (DerSimonian-Laird random effects), because the largest
  of many noisy estimates is usually too large (winner's curse).
- **Verdicts.** A segment is called reliably better or worse only when its
  split differs and its own effect passes Holm across that split's segments.
  Segments refine the decision and never overturn it: a winner that is reliably
  worse for a segment ships with a warning to check that segment first; with no
  overall winner, a reliably better segment is reported as a hypothesis for a
  new test aimed at it, not as a reason to ship there.

Quality gate (300 seeds): an A/A test split 13 ways shows a "differs" in 3.7%
of runs (naive "some segment wins": 45%); the same +10% on every device with
baselines of 2%, 8% and 5% in 4.0% (naive "works on one device, not another":
86%); a +20% lift on mobile only (120,000 users) is found and mobile named in
86%; a device where the variant hurts (-40% on tablet, +15% elsewhere) is named
in 100%; a plan chosen after seeing the variant is kept out of the splits in
100%. On public data: the Udacity landing-page test joined with each user's
country shows no difference by country (UK +1.1%, US -1.6%, CA -6.2%; Q
p = 0.26), in line with the course's interaction model; in the Kaggle
ad-vs-PSA marketing test (588,101 users) "most ads day" is rejected as a split
because its shares differ between arms (Thursday 14.0% vs 16.6%, p ~ 1e-48): it
is the result of ad serving, not a property of the user.

Not implemented: clustered randomization (by store or city), which needs the
cluster as the unit; outcomes are taken as finally observed, not as they stood
on each day, so late conversions of early users count at every look. Segments
are read once at the end of the test (not with the always-valid test), only on
the primary metric, and only for user- and event-level tables; models of the
effect over many attributes at once (causal forests, uplift models) are not
implemented.

## Drift-monitoring flow

```mermaid
sequenceDiagram
    participant Producer as Dataset producer
    participant Entry as UI / API / CLI
    participant Drift as Drift engine
    participant Store as DriftStore

    Producer->>Entry: Reference dataset
    Entry->>Drift: Create aggregate baseline
    Drift-->>Entry: Baseline JSON without raw rows
    Producer->>Entry: Current dataset + batch identity
    Entry->>Drift: Compare with baseline
    Drift->>Store: Persist deduplicated run and alert
    Store-->>Entry: Status, history, alert state
```

Monitoring compares numeric distributions with PSI and categorical distributions with frequency-based drift measures. It also detects missingness and schema changes. Batch identities or content hashes prevent duplicate events from producing duplicate runs.

New standalone monitoring API/CLI baselines require a reviewed semantic contract.
The authenticated `POST /api/v1/drift/semantics` and CLI `propose-semantics` return
unconfirmed schema-only proposals. Creation validates the contract against the
loaded data, then persists profile v3 with normalized definitions and their
SHA-256 fingerprint. Confirmed baselines reject more than 100 columns rather than
silently truncating definitions. Loading verifies the retained fingerprint and
consistency between role/unit metadata and feature statistics; this detects
inconsistency, not malicious edits with a recomputed fingerprint or false human
confirmation. Atomic writes use unique temporary files, including concurrent
writers.

Checks pin shared roles to those retained definitions: measures use PSI,
categories total-variation distance, identifiers missingness/uniqueness without
raw identifiers, and temporal fields parseability/missingness rather than ordinary
passage of time. A distribution/cardinality change cannot silently change a
confirmed role. Non-numeric measures and fractional count batches are rejected;
fully missing fields remain reportable as missingness drift. Missing/new columns
remain schema diagnostics. Optional current-batch confirmation is validated
against the actual frame and must agree on shared roles/units. Reports distinguish
`confirmed_for_batch` from `inherited_from_baseline`; inherited units do not prove
unchanged business definitions, scale, or currency. No conversion is performed,
and the generic currency unit carries no currency code.

Profile v1 remains readable with its original dtype-based interpretation. Inferred
v2 profiles remain readable, and classic web monitoring still creates v2; neither
is relabeled as confirmed. In-memory VibeDash comparisons also retain their v2
drift profile with caller-provided, separately confirmed column profiles. Adopting
v3 requires a new reviewed baseline, not an automatic migration. Standalone
predictive and classic web semantics are outside this integration.

API automatic deduplication includes baseline ID, file content, and semantic
context; CLI automatic deduplication includes file content, the loaded baseline
revision, and semantic context within the job scope. Explicit idempotency keys
remain operator-controlled and must change for a changed intended check. Contract
failures occur before drift history/alerts are written. API preflight, creation,
and checks remove transient uploads on success or failure. CLI proposal creation
refuses existing output files, and baseline/history outputs cannot overwrite
their semantic input. Aggregated category labels are still retained by baselines;
the privacy claim excludes raw rows, not all potentially sensitive metadata.

## Persistence

| Data | Current storage | Lifecycle |
| --- | --- | --- |
| Interactive uploads | Local runtime directory | Session working data; ignored by Git |
| Reports and exports | Local runtime directory for legacy exports | Legacy generated artifacts are retention-limited; comparison HTML downloads are streamed and not persisted |
| Analysis job lifecycle and audit manifest | SQLite | Session-scoped terminal records follow VibeDash retention |
| Daily model registry | Optional analysis-job SQLite table; authenticated opt-in web flow, off by default | Explicit 1–30-day expiry, request-triggered purge and shared account erasure; no idle scheduler |
| Opt-in pilot measurement | Analysis-job SQLite | 30 days from acceptance; 10,000-row cap; guest-browser or pilot-account-scope withdrawal |
| Decision cases and measured outcomes | SQLite | Guest-browser or pilot-account scoped; closed cases follow decision retention, active cases remain |
| Drift baselines | JSON aggregate profiles | Persistent until removed by operator |
| Drift history and alerts | SQLite | Retention-limited per monitoring scope |
| Pilot accounts, login throttling, recovery-code hashes | Dedicated SQLite | Optional account records; retained until the runtime store is removed |
| Secrets | Environment variables | Never committed to the repository |

### Optional VibeDash pilot accounts

VibeDash supports a deliberately small first-party pilot account boundary. A
dedicated SQLite store lives below the configured `DATA_PRISM_STATE_DIR` and is
opened lazily, cached in the Flask application extensions, and never closed by
a per-request teardown. Registration and login use session-bound CSRF tokens,
bounded password hashing/throttling, and generic failure responses. A valid
logged-in account derives a deterministic 32-hex scope from its account id and
the Flask secret key; guests continue to receive random browser scopes. The
signed-cookie VibeDash identity contains the account id and an opaque
credential token derived from the current password hash. Every authenticated
request validates that pair atomically with `account_for_credential`; cookies
without a valid token fail closed. Logout and authentication transitions rotate
VibeDash identity, scope, and CSRF keys while preserving unrelated classic
upload/report and monitoring state. Password change rotates those keys, keeps
the changing browser signed in with a fresh token, and invalidates copied old
cookies because their token was derived from the previous hash. Ordinary
client-side cookie rotation cannot revoke a separately copied cookie, so
deployments requiring immediate revocation before a password change need a
server-side session/revocation store. The Flask secret is also part of the
deterministic account-scope derivation, so a secret-key rotation requires users
to sign in again and makes prior account-owned job history unavailable under
the new scope.

Account settings remain intentionally narrow: password changes, bounded export,
scoped deletion, replacement one-time recovery-code generation after password
re-authentication, and a bounded account-security timeline. The account store
retains at most 100 allowlisted events per account and shows the newest 20. It
records account creation, successful sign-in, password change, recovery-code
replacement, and successful recovery in the same SQLite transaction as the
security-sensitive mutation. It stores no network address, device/browser
detail, email address, session token, recovery code, or free-form metadata.
The bounded account export includes the retained event type and timestamp only.
Raw recovery codes are displayed once; only
domain-separated hashes are stored. Recovery atomically consumes the complete
set and rotates the password-derived session credential. There is no email
verification, email recovery, support bypass, or team access in this pilot.
Free-host storage is ephemeral and account records, security activity, jobs,
uploads, and history may disappear when the host restarts.

This is an optional free-host pilot boundary, not enterprise identity,
managed recovery, team access, or a durability guarantee. Guest analyses are not
claimed or migrated after registration. Account records, jobs, uploads, and
history may disappear when an ephemeral host restarts.

The storage interfaces are local by design for this stage. Object storage and PostgreSQL adapters are natural extension points for a hosted multi-instance deployment.

Offline runtime backup is operator-controlled local tooling, not a persistence
service. It requires all writers to be stopped, keeps signing/API secrets
outside the snapshot, and provides no managed, off-host, encrypted, or scheduled
backup. A real durable-state and recovery gate therefore remains separate from
the presence of this CLI.

## Security controls

- Supported file extensions and server-side filenames are validated.
- Upload and preview sizes are bounded.
- Active analysis jobs are bounded per signed guest-browser or pilot-account scope and per service instance.
- Decision writes require a session-bound CSRF token and cases are bounded per guest-browser or pilot-account scope.
- Monitoring endpoints remain disabled until a sufficiently long API key is configured.
- API keys are compared with constant-time comparison.
- Storage scopes are derived from hashes rather than raw secret values.
- Baseline identifiers, run identifiers, and filesystem paths are validated.
- VibeDash filter expressions use constrained parsing rather than unrestricted `eval`.
- Containers run as a non-root user.

These controls reduce common portfolio-app risks but do not replace a full production threat model, centralized identity provider, malware scanning, network isolation, or secret-management service.

## Deployment shape

The provided container runs Gunicorn and exposes liveness and readiness endpoints. Runtime state can be redirected with `DATA_PRISM_STATE_DIR`. The current supported topology is one application instance with writable local storage and one bounded in-process VibeDash analysis worker.

The production readiness path uses two distinct signals. The
`runtime-storage-v1` declaration records the operator-selected deployment and
durability classes. The `runtime-state-identity-v1` marker binds that declaration
to one initialized state directory: the expected random ID is retained outside
the disk and compared in constant time, while readiness returns only a short
fingerprint. Backup and restore include the marker under `identity/`. This is a
continuity check, not evidence that the provider actually persists the mount or
that a recovery rehearsal has succeeded. It is not a cryptographic attestation:
an actor able to alter the state can read and copy the marker.

Job records survive page refreshes, while a process interruption converts stale `running` work to a safe failed state. This avoids pretending that an in-process executor provides distributed delivery guarantees. Multiple web processes or instances require an external transactional queue and independently managed workers.

Every response receives a bounded `X-Request-ID`. Production JSON access events record the normalized Flask route, status, latency, and deployment version without including raw URLs, query strings, request bodies, client addresses, or session identifiers. Render supplies the deployment commit through `RENDER_GIT_COMMIT`; the health endpoints expose its shortened value for verification.

Scaling to multiple instances requires:

- shared object storage for uploads, exports, and baselines;
- PostgreSQL or another shared transactional store for monitoring history;
- an external queue and independently scalable workers for long-running analysis;
- centralized sessions or stateless authentication;
- structured logs, metrics, traces, and external alert delivery.

## Analytical quality boundary

### Columns that move in lockstep

Two columns whose correlation is 0.995 or more are almost never two different
measurements: one is a copy, a unit conversion, a fixed share or a total built
from the other. The correlation is still computed for audit, but it carries
`structural_dependency.kind="near_identical"`, its interpretation says so, and
the decision brief does not promote it.

### Real-data check

`tests/test_real_data_fixes.py` rebuilds, as small synthetic tables, each
problem found by running the full upload path on 23 public tables (seaborn,
plotly and UCI samples): bool columns, calendar words that are not dates, a
file without a header row, year and month in separate columns (read as one
`Date`, reported as `derived_date`), a league column chosen as the entity,
scores read as categories, yearly data reported as a short history, rare
weather kinds hiding a clear difference, and near-identical columns reported
as a finding. The table reader treats a first row of numbers only (other than
increasing years) as data and names the columns Column 1, Column 2, ...

### Observed arithmetic provenance

The evidence and statistical engines share a bounded deterministic check for
`total = component A + component B`. It verifies exact addition on **every**
analyzed row, never a sampled-only fit. The first guardrail deliberately covers
only complete, finite, nonconstant integer measures (at least three distinct
values per column), with absolute operands at most `2**52`, so addition stays
exact in float64. It requires 30–100,000 rows, scans at most 20 measure columns
(task-focus columns first), and retains at most 20 identities. Explicitly
excluded columns and conflicting unit labels are not used. Fractional,
incomplete, oversized and other formula relationships are left unassessed;
finding no identity is **not** evidence of independence or absence of leakage.

A match is reported as an observed arithmetic relationship, with equation and
full-row coverage, not as a validated business definition or a future identity.
Its total/component correlations are not promoted as independent discoveries
in evidence cards or the decision brief. Conditional Pearson calculations and
the entire eligible FDR family remain unchanged for audit; matched tests carry
an explicit structural annotation and interpretation. Temporal inference
withholding still takes precedence. The bridge computes this shared scan once
on the filtered dataframe. No records or predictors are removed, no model is
trained, and KPI expressions are unchanged. Business definitions, actual units
and availability at prediction time still require confirmation before deciding
whether a component is an admissible model input.
Correlation and statistical chat responses use the same structural rule. Their
numeric matrices remain available for audit; total/component pairs are labelled
separately rather than listed as independent strong-correlation findings.

The repository distinguishes function correctness from analytical behaviour.
Unit tests exercise algorithms and defensive paths, while
`evaluate_quality.py` assembles the evidence, statistical, anomaly, and
segmentation engines against seeded synthetic scenarios with known properties.

The versioned threshold configuration checks signal recovery, false-discovery
guardrails, incident ranking, segment quality, deterministic repetition, and
that independent noise is not promoted as a defensible segment structure.
Results include observed and expected values for every check and are retained
as CI artifacts. Thresholds are behavioural tolerances rather than exact
floating-point snapshots, so supported runtime versions can differ in
irrelevant numerical details without hiding material regressions.

Anomaly output is explicitly a fixed review budget, not an estimate of anomaly
prevalence. Segmentation first applies the gap statistic and reports no
multi-segment result when its one-standard-error rule selects one cluster. For
accepted solutions, stability is the mean adjusted Rand index after refitting
on deterministic 80% row subsamples, not repeated initialization on unchanged
data. These are still exploratory diagnostics and require domain validation.

Passing this gate demonstrates that the implemented analytical contracts still
hold. It does not establish causal validity, production model readiness, or
fitness for an unreviewed business domain.

## Verification

Pull requests execute compilation, dependency consistency checks, unit/integration tests, the analytical quality gate, and VibeDash smoke tests on Python 3.11 and 3.12. After those jobs pass, CI builds and starts the production container, verifies readiness and request correlation, and checks for structured runtime logs. Tests cover both successful workflows and defensive behaviour such as invalid uploads, unsafe expressions, missing credentials, idempotency, path validation, and insufficient statistical support.

Automatic VibeDash specifications use an aggregate-only dataframe profile to
separate numeric measures from categorical dimensions. Identifier, rank,
constant, and near-unique fields remain available in the audit preview but are
excluded from automatically selected KPI metrics, category charts, and empty
filter controls. The same profile sanitizes optional local-model output before
rendering, so an LLM cannot reintroduce row identifiers as business cohorts.
