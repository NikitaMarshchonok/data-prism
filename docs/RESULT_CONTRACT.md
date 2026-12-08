# One result format for every engine

Data Prism has many engines (data checks, tested relationships, trends,
drivers, segment gaps, change effects, A/B tests, anomalies, forecasts,
prediction). Each keeps its own detailed report. The result contract
(`src/core/contract.py`) adds one shared summary of each report, a *finding*,
so the decision brief, the plain-language text, the expert report and the
future task router can read every engine the same way.

Adapters build findings from existing reports and never recompute a
statistic: a finding cannot disagree with its engine. Tests check this by
running the engines and comparing.

## A finding

| Field | Meaning |
| --- | --- |
| `engine`, `task` | Which engine answered and which task it serves (from the catalog) |
| `status` | `answered`, `not_applicable`, `insufficient_data`, `withheld`, `blocked`, `error` |
| `verdict` | What it concluded, from a closed list (below) |
| `evidence` | `exact`, `strong`, `moderate`, `weak`, `none` |
| `headline` | One sentence with the numbers |
| `kind` | Engine-specific type, such as `trend`, `recommendation`, `metric`, `segment_gap` |
| `subject` | Columns the finding is about |
| `effect` | Estimate, interval, interval level, scale (`relative`, `absolute`, `correlation`, `ratio`, `score_difference`, `effect_size`), a label and, when the engine classified it, a size class (`magnitude`: `negligible`, `small`, `medium`, `large`) |
| `baseline` | What the result is compared with (control, simple method, no relationship) |
| `checks` | Per-run checks with `passed`, `warning` or `failed` |
| `limitations` | What the result does not say |
| `action` | Suggested next step, when the engine has one |
| `source` | Where the full report is, such as `ab_test.results[2]` |

### Verdicts

| Verdict | Used for |
| --- | --- |
| `better` / `worse` | Compared with a reference: a variant against control, a model against a simple method |
| `increase` / `decrease` | One measure changed: trend, latest period, level shift, dated change |
| `association` | A reliable relationship or group difference; not a cause |
| `detected` | Candidates found for review: anomalies, clusters, seasonality |
| `observed` | A computed fact or description; no inference |
| `mixed` | Evidence points both ways, or a gain comes with a harmed metric |
| `no_reliable_difference` | Checked; nothing beyond noise |
| `keep_collecting` | Not decided yet; more data needed |
| `invalid_design` | The comparison is broken (sample ratio mismatch, pre-trend) |
| `passed` / `passed_with_warnings` | Data checks |
| `not_answered` | Only together with a status other than `answered` |

### Evidence levels

* **exact**: a computed fact with no sampling uncertainty (counts, data checks).
* **strong**: a design that supports the claim, with error control and an
  interval: an A/B test with Holm correction, difference-in-differences with
  comparison units, a many-series forecast whose bootstrap intervals agree.
* **moderate**: error-controlled but observational (tested relationships,
  trends after the false discovery correction), a before/after change without
  comparison units, one held-out evaluation with a permutation test.
* **weak**: exploratory or untested: anomaly candidates, a single held-out
  forecast comparison without a test, negligible effects.
* **none**: no reliable difference, or the engine did not answer.

### Rules (checked when a finding is created)

* A verdict that claims something (`better`, `worse`, `increase`,
  `decrease`, `association`, `detected`, `mixed`) has evidence.
* `no_reliable_difference` and unanswered findings have no evidence.
* `not_answered` goes with every status except `answered`, and only with them.
* Data-check verdicts are `exact`.
* An interval has both ends, low before high; estimates are finite numbers.
* An effect carries only an interval of its own estimate: a group test that
  reports the interval of the raw mean difference next to Hedges' g gives the
  effect no interval.

## Where findings appear

* `generate_dashboard_data` adds `findings`: a bundle with the contract name,
  provenance (rows, columns and a SHA-256 fingerprint of the analysed table),
  counts and the findings in catalog order. The upload route rebuilds it after
  it replaces the readiness report or adds a confirmed forecast, keeping the
  provenance.
* `src.core.adapters` turns reports of the engines outside the dashboard into
  findings: `predict_target` and `select_model` (prediction, with validation,
  calibration and threshold checks), `evaluate_panel` / `backtest_panel`
  and the dashboard forecast of every series (many-series forecast, with its
  interval coverage as checks) and the confirmed daily forecast.
* An adapter that fails produces an `error` finding instead of breaking the
  dashboard.

The two-level report ([TWO_LEVEL_REPORT.md](TWO_LEVEL_REPORT.md)) is the
first reader: the answer in plain words and the expert detail, both from the
same findings. The checks of a domain pack ([DOMAIN_PACKS.md](DOMAIN_PACKS.md))
come in as one finding of the `domain_checks` engine, task `data_readiness`, and so does the personal data check ([PRIVACY.md](PRIVACY.md)), engine `privacy`. `Finding.from_dict` reads a stored finding back and validates
it again. The decision brief and the older plain-language explanations still
read engine reports directly.

## Engine catalog

`src/core/catalog.py` describes every engine with a passport: task, accepted
data shapes, example questions, minimum data, reference, checks, entry point,
adapter, where it runs (`dashboard`, `workflow`, `python`) and its key in the
dashboard data. Tests check that every dashboard report has a passport and an
adapter and that every entry point and adapter can be imported.

Tasks: `data_readiness`, `describe`, `associations`, `trends`,
`change_drivers`, `group_gaps`, `change_effect`, `experiment`, `anomalies`,
`forecast_series`, `forecast_panel`, `predict`. Data shapes: `table`,
`time_series`, `panel`, `experiment`, `before_after`.

`vibedash/task_capabilities.py` is the older, static list of what a user may
request in a confirmed workflow. It is unchanged; the task router will replace
it with this catalog.

## Not yet

* The task router ([TASK_ROUTER.md](TASK_ROUTER.md)) runs only the forecast of many series and the prediction per row; every other
  dashboard engine still runs on every upload.
* Findings carry no code version or random seeds; the data fingerprint is the
  only provenance.
* A/B segment differences appear as limitations of the recommendation, not as
  findings of their own.
