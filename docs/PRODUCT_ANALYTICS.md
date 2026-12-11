# Product analytics and experiments on Data Prism itself

Data Prism tells its users which numbers to trust. This page is how it measures itself the same
way: where people stop between the first screen and a useful result, and whether a change to the
product helped. Code: `src/product_analytics.py` (store and funnel), `src/product_experiments.py`
(experiments), `vibedash/product_tracking.py` (web), `product_report.py` (operator report).

## What is counted

One row per browser, step and day. Each step comes from a closed list; anything else is refused.

| Step | When |
| --- | --- |
| `landing_viewed` | the first screen was shown |
| `data_checked` / `upload_rejected` | an uploaded table passed / failed the data check |
| `analysis_started` | an analysis was queued or a dashboard was built (label `demo` or `upload`) |
| `result_ready` | a dashboard with a result was shown |
| `analysis_failed` | the job status said the analysis failed |
| `result_used` | the PDF report was downloaded, the result exported or a decision recorded (label says which) |
| `limit_reached` | the monthly limit of the plan stopped an analysis |
| `account_created` | an account was created |
| `pricing_viewed`, `checkout_started`, `plan_started` | the paid funnel (label `pro` or `team`) |

Which response is which step is one table, `RULES` in `vibedash/product_tracking.py`: the page that
answered and its status code. The analysis routes are not changed.

**Never stored:** file names, column names, questions, values, e-mail or IP addresses. The browser
gets a random id in a cookie (`dp_visitor`, 90 days); the database holds only an HMAC of it with a
key derived for this purpose, so it cannot be joined with accounts, the audit log or the pilot
measurement. The id survives signing up, so the funnel does not break at registration.

**Not counted:** when `DATA_PRISM_PRODUCT_ANALYTICS=off`; when the browser opted out on the privacy
page (this also deletes what was counted for it); when it sends Global Privacy Control (`Sec-GPC: 1`)
or Do Not Track; when the user agent is a bot, a script or a monitor (so `release_check.py` and
uptime checks do not count). Deleting an account deletes the history of the browser it is deleted
from.

**Kept:** 90 days, then removed. At most 2,000,000 rows; past that, counting stops (never the product).
The database is `<state>/analytics/product.sqlite3` and is part of the runtime backup.

## The report

```bash
python product_report.py --state-dir /var/lib/data-prism          # on the server or a copy of its state
DATA_PRISM_API_KEY=... python product_report.py --url https://...  # from a running server
```

or `GET /vibedash/product-report?days=28` with `Authorization: Bearer <DATA_PRISM_API_KEY>`.

* **Funnel.** Visitors who arrived in the window, each followed for 7 days; each step counts only
  after the previous one. A visitor who came by a shared link enters at their first step.
* **Only mature visitors.** Someone who arrived 2 days ago has not had 7 days to get a result; counting
  them would make every recent week look worse. They are shown as "too recent to count".
* **Intervals.** Every rate has a 95% Wilson interval; rates from fewer than 20 visitors are marked
  "small sample" and are never named the biggest drop.
* **Demo or own data.** The same funnel split by the first analysis: is the demo a path to real use?
* **Cohorts.** Per week of the first visit: activation (a result within 7 days) and return (another
  analysis on a later day, within 14 days of the first result).
* **Paid funnel.** Pricing viewed -> checkout started -> paid plan active.

## Experiments

An experiment is declared in code (`EXPERIMENTS` in `src/product_experiments.py`) with its plan,
before it starts: the hypothesis, the two variants (the first is the control), the metric (a step),
the baseline rate, the smallest effect worth shipping, guardrail steps and their margin. It runs only
when `DATA_PRISM_EXPERIMENTS` names it.

* **Assignment**: sha256 of the experiment's salt and the visitor; the same variant every time, a
  different split for every experiment. Visitors who are not counted (opt-out, GPC, bots) always see
  the control and are not in the test.
* **Exposure**: recorded the first time the variant is actually shown. Only exposed visitors who
  have had the full 7 days are analysed.
* **Split check first.** Chi-square of the exposure counts against the planned shares; p < 0.001 means
  the groups are not comparable (a redirect, a cache or a bot hits one variant more): the verdict is
  `invalid_design` and no effect is read.
* **Always-valid test.** The mixture sequential probability ratio test (Johari, Pekelis and Walsh
  2017) with its mixing variance fixed by the plan, not by the data. The report can be read every day
  and the experiment stopped at the first significant day: the chance of a false win stays at alpha
  (the test suite checks this with A/A simulations read daily).
* **Guardrails.** A step that must not fall by more than the margin (for example `data_checked`:
  the demo must not replace trying one's own data). A win with a guardrail that is reliably worse is
  `mixed`, a trade-off for a person to decide.
* **Stopping rule.** `better` / `worse` as soon as the sequential test is conclusive; `no reliable
  difference` once the planned size is reached and the interval rules out the planned effect, or at
  twice the planned size; otherwise `keep collecting`.

The result is a Finding (`docs/RESULT_CONTRACT.md`), engine `product_experiment`.

### First experiment: `landing_demo_first` (off by default)

Hypothesis: making the demo the main button of the first screen gets more new visitors to a result
within 7 days than leading with the upload form, without fewer of them trying their own data.
Control `upload_first` (the current page), variant `demo_first`. Metric `result_ready`; guardrails
`data_checked` and `result_used` with a 3-point margin. Plan: baseline 30%, smallest effect worth
shipping +5 points, alpha 0.05, power 0.8: about **1,380 visitors per variant**, so about 2,760 new
visitors in total. Turn it on when traffic makes that reachable in a few weeks:
`DATA_PRISM_EXPERIMENTS=landing_demo_first`. With less traffic, the funnel report is the tool, not
an experiment.

## Limits

* A visitor is a browser: one person on a phone and a laptop counts twice; cleared cookies start a
  new visitor.
* A step is stored once per day per visitor, so the report counts people, not clicks.
* The cookie is first-party analytics. Several EU regulators exempt such measurement from consent
  when it is limited like this (own use, no sharing, short life, opt-out offered); this needs a legal
  review for the countries where the service is offered, with the rest of the privacy policy.
