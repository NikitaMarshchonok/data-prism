# Data Prism: industry-independent data-science service

## Product agreement

Data Prism's target is an industry-independent service: a company uploads
approved data, describes the work it needs, and receives a professionally
evaluated result addressing that request. Users should not need to choose
estimators, validation splits or statistical tests. Industry is business context,
not a product eligibility whitelist; forecasting orders, support volume and
equipment load can share a temporal protocol but have different definitions,
availability assumptions, error costs and acceptable uses.

Universality means a shared intake with specialized, verified task executors.
It does not mean one algorithm for every dataset, a guarantee to solve any
request from any file, or equal autonomy for high-impact and routine decisions.
The service must distinguish a supported task, a need for clarification or
additional data, and an unsupported task. It must follow the client's goal
without adjusting evidence to manufacture a desired answer.

Professional-level work is the acceptance target, not an achieved product claim.
It requires independent review on previously unseen tasks and data, explicit
limitations, and the ability to withhold an unsupported conclusion. Broad
industry access does not establish medical, credit or other high-impact
decision suitability, security certification or regulatory compliance.

## Shared workflow and release gates

1. Intake: understand the requested deliverable and decision; propose the task
   family and ask for essential missing context. Confirm the interpretation.
2. Data review: establish observation unit, definitions, units, entity/time
   structure, target and predictor availability, quality risks and allowed use.
3. Plan: choose a supported executor, baseline, metrics, evaluation design,
   acceptance criteria and compute budget before inspecting holdout outcomes.
4. Execute: prepare and analyze data or train candidates with task-appropriate
   isolation; record reproducibility metadata and failures.
5. Verify: inspect leakage, baseline comparisons, stability and relevant subgroup
   errors. Preserve negative results; do not claim causal effects from association.
6. Deliver: answer the confirmed question, explain support, limits and appropriate
   use, and provide the required output rather than only generic charts.
7. Follow up: retain approved definitions/artifacts, accept new data and actual
   outcomes, measure quality and review retraining before changing active models.

The initial `vibedash-task-intake-v1` capability boundary is deterministic and
uses an explicit task type. It is not yet natural-language business understanding.
The catalogue is scoped to confirmed VibeDash workflows, not every internal
Python experiment. Descriptive analysis, daily single-series forecasting and
two-period comparison have bounded workflows. Standalone classification,
independent-row regression, validated segmentation/anomaly detection and causal
analysis remain unavailable in this intake. Embedded exploratory findings are
not a substitute for these requested deliverables.

Acceptance: catalogue and routing are independent of industry; unknown or
conflicting explicit task types cannot silently fall back to descriptive
analysis; a supported type still requires dataset/semantic review; the worker
rechecks routing. Existing mode-only clients remain compatible but do not gain
an inferred-intent or professional-equivalence claim.

The catalogue, explicit submission rules and compatibility boundary are defined
in [TASK_INTAKE.md](TASK_INTAKE.md). A structured browser brief now asks for
the question, observation unit and expected supported result, and confirms
them with the reviewed column meanings. Missing fields produce clarification
questions; the worker rechecks the bound request before calculation. This is
explicit user context, not inferred business understanding. Conversational
clarification and substantive definition checks remain follow-up work.

## Current implementation and next milestones

The [cross-domain answer baseline](CROSS_DOMAIN_BASELINE.md) tracks 40 open
questions across support, logistics, manufacturing and subscriptions. The first
run returned correct figures for 12 of 32 answerable requests and handled all
eight clarification and refusal cases. Count recognition and aggregation
raised the numerical result to 16 of 32. Applying category, date and threshold
filters brought it to 22 of 32. Conditional counts, distinct values, percentiles
and shares now bring the local result to **32 of 32** with **8 of 8** controls
preserved. The report shows the selected population, the number of rows used
and, for shares, each numerator and denominator.

The first [business exam](BUSINESS_EXAM.md) on six new synthetic tables
returned 31 of 48 correct numerical answers and 12 of 12 correct controls.
Fifteen calculations were withheld. One answer substituted a different
measure and another returned an unrelated association. All twelve derived
and multi-step tasks were withheld.

Stage 6 resolves column names across the full schema before checking the
reviewed role. It asks for confirmation of qualified alternatives and keeps
distinct counts separate from comparisons. On the same questions the local
replay produced **34 of 48** correct calculations and **12 of 12** correct
controls, with 14 calculations withheld and no wrong or unverified answers.

Stage 7 adds [ordered business calculations](BUSINESS_CALCULATIONS.md).
The web report explains when rows are filtered, how values are combined,
which IDs are counted, and which totals form a rate. The local regression
replay now covers **48 of 48** calculations and **12 of 12** controls.
The product still recognizes a bounded set of expressions and phrasings.

Stage 8 ran [100 new questions across ten industries](BUSINESS_EXAM_V2.md)
against the unchanged product. It passed 30/80 calculations and all 20
controls. Direct requests scored 28/40 and natural questions 2/40. The
two incorrect results had unit mismatches. Both exam baselines are preserved.

Stage 9 improves [column roles, units and business metrics](BUSINESS_SEMANTICS.md).
The local replay of the same 100 questions passed **42/80 calculations**
and **20/20 controls**. All 40 direct requests passed. Only two of the 40
natural questions passed. The service asked for clarification on the other
38. This is regression coverage on known questions.

Stage 10 adds [natural business questions](NATURAL_BUSINESS_QUESTIONS.md).
On two fresh tables, 24 English and Russian paraphrases produced the same
plans as their 12 reference questions. On the known 100-question replay,
natural requests rose from **2/40 to 10/40**. All 40 direct requests and
20 controls still passed. The other 30 natural questions needed clarification.

Stage 11 adds [ordered analysis by entity](BUSINESS_CALCULATIONS.md#conditions-on-individual-entities).
The service selects the population, evaluates row conditions or tests
per-entity totals and pooled rates, then summarizes or ranks segments.
The answer shows intermediate values. Five question patterns matched
SQLite on 20 seeded tables. The known exam replay reached **52/80
calculations** (40 direct and 12 natural) and **20/20 controls**. The two
new passes cover project overruns and students passing multiple exams.
The remaining 28 natural questions still required clarification.

Stage 12 adds [guided clarification](NATURAL_BUSINESS_QUESTIONS.md#guided-clarification)
to single-table descriptive calculations. Each selection resolves one
ambiguity and triggers a new check. Users can revise a choice and see a
numerical preview before confirming the dashboard. Automated tests verify
the final report against the preview after multiple choices. The frozen
exam provides no replies, so it still measures first-turn performance.

Stage 13 adds a [second calculation from source rows](BUSINESS_CALCULATIONS.md#checking-answers-before-display)
for direct answers, including previews after clarification, monthly revenue
changes and initial scenarios. A disagreement or an unavailable check
withholds the answer. The two calculations share the interpretation of
the question, so agreement alone cannot establish that interpretation.

Stage 14 ran a [150-question exam across 15 new industries](BUSINESS_EXAM_V3.md).
The unchanged product passed 88/150, below the 135 target. It passed
58/60 explicit requests, 0/60 natural requests and 30/30 controls.
All 15 planned clarifications reached the correct report in a separate
probe. Two questions about drivers received unrelated seat statistics.
On 15 paired tasks, explicit wording passed 14 times and natural wording
never passed. This set now serves as a regression benchmark.

Stage 15 keeps count requests on the calculation path and checks the
evidence selected for the answer. On the same 150 questions, both unrelated
seat statistics became requests to clarify the driver count. The score
stayed at 88/150. All 62 unanswered numerical requests still count as
misses. The separately reworded driver questions returned 23 and 21.
See [how the report selects evidence](NATURAL_BUSINESS_QUESTIONS.md#how-the-report-selects-evidence).

Stage 16 separates the period and eligible population from the condition
on each event and the required event count per ID. The same 150 questions
now yield 94 correct first answers and 56 misses. All 88 previously correct
answers remain correct. Six of 60 natural questions pass, including both
original driver questions. Direct questions score 58/60 and controls 30/30.
The six gains cover coworking, recycling, transit, water and fundraising.
This replay measures progress on known questions.

Stage 17 separates a threshold on each event from a threshold on the
sum or mean for each ID. A frequency requirement and an average can
apply to the same subset of events. The [worked example](BUSINESS_CALCULATIONS.md#per-event-and-per-entity-thresholds)
shows why filtering out small orders first would inflate the average.
The same 150 questions yield 97 correct first answers and 53 misses.
All 94 previous successes hold. Natural questions reach 9/60, direct
questions 58/60 and controls 30/30. The three additional answers cover
harvest weight, training time and donations. These are known cases.

Stage 18 selects an [audience](BUSINESS_CALCULATIONS.md#audiences-and-follow-up-events)
by ID before testing follow-up events. The report gives both counts
for a share. The same two repeat customers represent 2/6 of all observed
customers and 2/4 of buyers in the test log. Separate checks cover
month-to-month conversions, active buyers and subsequent returns.
The existing 150-question replay remains at 97 correct and 53 misses,
including 9/60 correct natural questions. This benchmark does not establish
how well the new event questions generalize.

Next, freeze unfamiliar questions and expected populations before
changing the parser again. Include close pairs where only the denominator,
event order, time window or segment definition differs.
Track first-turn answers separately from answers after clarification.
Use unseen tasks for the next generalization claim.

The intended product accepts a company's supported task and data, evaluates
candidate methods honestly, delivers a usable result, and eventually checks
that result against newly observed outcomes. Passing CI is necessary software
evidence, not certification as a human data scientist or proof of market demand.

## 1. Explicit task and decision criteria — first implementation

Daily forecasting now binds reviewed target/time/units/availability and an
optional versioned decision policy to one queued evaluation. The browser asks
for the supported decision, error preferences and acceptance criteria before
training. The final holdout cannot select a method or erase a failed criterion.
Defaults are not discovered business requirements; users must review them.

Acceptance: independently calculated error oracles; a change of preferences
can change validation selection; final-target mutation cannot change selection;
missing confirmation or altered bound settings cannot train; a relative gain
cannot override an absolute limit; no monetary-value or deployment claim.

Remaining: adaptive collaborative task clarification, validated business definitions,
nonlinear decision costs and an explicit feedback/review workflow. The service
does not yet infer these safely from a free-text request.

## 2. Broader supported inputs — fixed target delay implemented first

The daily engine now accepts an explicitly confirmed constant target reporting
delay of 0–30 whole calendar days. Each origin gets an embargoed training
prefix and a recursive bridge, and final unreleased target outcomes cannot
influence validation selection or scoring. The report exposes origins and
available-target cutoffs. This is a declared simulation, not reconstructed
release timestamps or historical vintages.

An explicit end-of-day issue date now supports available-history-only input:
the file ends exactly at origin minus delay, and unavailable recent targets
need not be supplied or invented. Future/stale history is rejected before
training. Historical evaluation retains training and selection embargoes; the
forecast starts after the issue date, not after the last available fact. The
previous retrospective convention remains available when no date is supplied.
This is an evaluated forecast run, not persisted-model serving or live monitoring.

Remaining: variable delays, target revisions, external predictors with explicit
availability/as-of joins, entity keys and grouped temporal backtests. Do not
silently pool shops/products or use observed future weather.

Acceptance: fixed-delay prefix/selection isolation and explicit-origin cutoff
tests are implemented, including equivalence with censored retrospective data.
Future extensions still require tests covering as-of joins, unseen entities,
missing days and group boundaries, plus rejection of unavailable predictors.
Each new task type needs its own baselines and evaluation protocol; this is
not permission to treat classification or independent regression as forecasting.

## 3. Diverse, independently reviewed acceptance cases — incomplete

Freeze protocols before reviewing new cases. Include multiple series and
regimes, seasonal and non-seasonal signals, intermittent demand, trend changes,
noise and hard negative/leakage cases. Previously inspected public data is a
regression case, not a new untouched certification dataset.

Acceptance: retain failures and baseline wins; compare against simple methods
per series/window, not only pooled averages; reproduce error calculations with
an independent implementation. Compare bounded task outputs against an
independent specialist's review before claiming a professional capability level.

First software evidence: a separate versioned rolling-origin benchmark now
covers seven synthetic regimes, two stochastic seeds, three outer issue dates
and two fixed reporting delays. It independently scores future forecasts,
retains losses/failures and records source/data/protocol fingerprints. A completed
protocol is not predictive acceptance. Approved real cases and independent
specialist review remain outstanding; see [FORECAST_BENCHMARK.md](FORECAST_BENCHMARK.md).

The default forecast candidate suite now adds historical mean and median as
prefix-only simple baselines, selected by the same predeclared validation loss.
The original four-candidate suite remains explicit for reproducible v1 runs;
the extended suite is evaluated separately as benchmark v2 on the same inspected
synthetic cases. This is not unseen acceptance, and negative changes must remain
visible rather than changing generators or thresholds to manufacture a gain.

The web count-domain check also covers the final holdout method, its reference
baseline and the separate future horizon. Positive future values cannot rescue
negative historical forecasts. Incomplete/non-finite count outputs are rejected;
negative finite outputs remain as failed evidence without clipping or reselection.
An otherwise successful business-criteria status is blocked, not used to justify
an invalid count result. This necessary output check is not domain certification
and does not apply non-negativity to general numeric targets.

New web/CLI results also pass an independent evidence-consistency check before
delivery: source-bound holdout facts/dates, complete future dates, independently
recomputed errors and matching support/business flags. A cached success marker
cannot bypass rechecking. Inconsistent evidence is rejected, not silently
rewritten. This guard does not certify fit isolation, real-world predictive
value or the professional acceptance target; those remain separate work.

The v2 delivery guard now also reconciles all candidates' three validation
horizons against retained daily forecasts and source facts. It checks released
cutoffs, simple references, independent errors, fold means, failed candidate
slots and the validation-only ranking under the declared loss. A forged model
identity or an MAE-based choice conflicting with asymmetric preferences is
rejected. This adds no fitting or change to the candidate selection protocol;
it does not independently replay learned models or prove absence of leakage.

New uploaded-series web and CLI runs now also evaluate the service procedure
at three fixed historical issue dates, not just on one final holdout. Each call
receives only its released prefix; outer errors and simple references are scored
independently. Short history, failed windows, candidate failures, baseline wins
and count-domain failures remain explicit. These results do not reselect the
final future method or certify readiness. The last window overlaps the main
holdout and is not additional unseen evidence. This implements the multi-origin
evaluation workflow for the supported single-series task; approved real-client
cases and specialist acceptance are still missing. See
[FORECAST_BACKTEST.md](FORECAST_BACKTEST.md).

The web/CLI delivery boundary now independently checks historical-window
evidence as well: source-bound dates/facts, prefix-only simple references,
errors, comparisons, decision-criteria flags and summary/failure counts.
Inconsistent historical evidence rejects delivery without retries or model
reselection. A consistent report can still contain losses, failed windows or
insufficient history; this check is not professional or predictive acceptance.

New verified web/CLI evaluations also describe under/overprediction and errors
by forecast lead, comparing the selected method with its reference. They expose
actual sample counts, missing origins and asymmetric penalty contributions;
the final holdout is not double-counted in historical lead summaries. These
diagnostics are descriptive and do not change model selection, criteria,
predictions or operational approval. See [FORECAST_EVALUATION.md](FORECAST_EVALUATION.md).

The browser now offers a no-fit daily forecast review before job submission.
It shows source-history requirements and calendar cutoffs, including an explicit
warning when the main evaluation can run but the three historical origins lack
history. Changing the request clears this review; actual jobs revalidate inputs
independently. This improves task feasibility visibility, not forecast accuracy
or professional acceptance. Request limits and examples are documented in
[FORECAST_EVALUATION.md](FORECAST_EVALUATION.md).

## 4. Model and outcome lifecycle

The CLI can now explicitly save a private, versioned declarative JSON snapshot
of an evaluated daily model and its reference, then predict in a separate process
without fitting or method reselection. Appended released actuals update lag
context; scaler/coefficients/trees and mean/median constants remain frozen.
Round-trip tests cover all six current candidate encodings, process restart,
strict history binding and no-overwrite failure behaviour. This is local tooling,
not owner-scoped cloud persistence, a promoted model or measured live quality.
Web storage/retention and automatic saving are unchanged. See
[FORECAST_MODEL_ARTIFACT.md](FORECAST_MODEL_ARTIFACT.md).

A second explicitly local slice now records frozen forecast/reference runs in
a private SQLite journal and matches reported actuals under the fixed-delay
contract. It retains missing/partial coverage, paired same-date errors, baseline
wins and explicit fact revisions across process restarts. Overlapping origins
share facts only for the exact same model hash/date. Issuance dates and release
timestamps remain operator assertions, not verified prospective evidence. No
web persistence, ownership integration, alerting or automatic retraining was
added; see [FORECAST_OUTCOME_LEDGER.md](FORECAST_OUTCOME_LEDGER.md).

An internal server model-store slice now binds immutable declarative artifacts
to a required scope in the shared analysis SQLite database. It checks production
storage declarations and runtime identity, requires explicit 1–30-day retention,
denies expired/foreign reads and inference, and uses the existing account-deletion
fence. Offline restore tests preserve model predictions and the original expiry.
An authenticated, default-off web flow now binds explicit retention consent to
the forecast job, saves only on successful completion, and offers an owned JSON
download in account settings. Expiry cleanup runs on VibeDash requests. This is
implemented and tested but the current ephemeral deployment is not eligible.
Provisioning and verifying real persistent infrastructure remain operator work.
See [FORECAST_MODEL_STORE.md](FORECAST_MODEL_STORE.md).

Account settings now also supports web inference on explicitly
available new history using an owned, retained model. It checks the unchanged
training prefix, reporting cutoff and a later issue date, then compares frozen
model and reference predictions without refitting. The history upload is
transient. Never load arbitrary user-supplied serialized Python objects.

With separate consent on the inference form, the account can retain both sets
of predictions and later submit actuals for that forecast ID. Paired errors
and coverage are available even after the model expires. This web flow uses
the persistent-state gate. Reported actuals and declared historical issue dates
are user assertions. See [FORECAST_MODEL_STORE.md](FORECAST_MODEL_STORE.md).

Owners can explicitly correct a fact for a saved forecast. The account keeps
each previous value, reason and receipt time and shows its errors against the
same saved predictions. Corrections rescore both methods and require the
latest actual version.

New saved forecasts can be explicitly linked to an account-owned daily
series with a matching input contract. They share versioned actuals for
overlapping dates and score their own frozen predictions against those facts.

Local recovery coverage now restores that state into a new directory and
starts a fresh application process. It verifies the saved scores and correction
history under the owner account and applies a new shared correction.

Saved forecasts now distinguish same-day prospective records from retrospective
calculations using the first server save in UTC. Source availability remains
user-declared.

Linked forecasts show paired model and baseline MAE by lead for the exact
model and series, with coverage over due dates. This records measured errors
separately from data drift.

The account also shows when a lead exceeds the frozen model's confirmed MAE
limit. The check uses at least seven due dates and complete actuals for the
lead. Review the rule with real prospective results before enabling
notifications.

The owner can compare two saved model versions on common prospective issue
dates and leads, using the same actuals. Candidate review checks the selected
model's recorded weighted improvement target and optional MAE limit once a
lead has at least seven due dates and full forecast and actual coverage over
the comparison period. This gives the owner prospective evidence alongside
temporal backtests for a model replacement decision.

The owner can record a recommendation or keep the selected model for an
evaluated lead. The recorded decision retains the model versions, criteria,
coverage and scores used at the time. Later corrections can produce a new
review with its own evidence.

Next, rehearse recovery on provisioned infrastructure and evaluate
prospectively recorded forecasts with client data. Distinguish drift from
measured quality loss, then test an explicit alert policy and candidate
retraining with review, promotion and rollback.

## Pilot value decision

A working upload-to-result path is not sufficient evidence of usefulness.
Use supported, approved data and ask whether the result changes a real planning
decision, saves review time, or reduces an agreed error relative to the current
process. Record limitations and the cost of failures. Continue or narrow the
product based on those observations; do not report a fabricated readiness
percentage or claim that the universal product vision has already been achieved.
Pilot cases may be narrow to make quality measurable; that does not restrict
the platform to that industry. Expand by demonstrated task capabilities, not
by an accumulating list of industry-specific promises.
