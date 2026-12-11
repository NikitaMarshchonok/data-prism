# Running Data Prism in production

What tells you the service is broken before a customer does, and what to do
then. Code: `src/operations.py` (metrics, objective, alerts),
`src/observability.py` (structured logs, request ids), `release_check.py`
(read-only check of a deploy), `.github/workflows/deploy-check.yml`.

## What is watched

| Signal | Where | Who looks |
| --- | --- | --- |
| The new version is live and healthy after a merge | GitHub Actions *Deploy check*, job *New version is live and healthy* | GitHub e-mails you when it fails |
| The service answers and is ready, every 30 minutes | Same workflow, job *Service answers and is ready* | GitHub e-mail |
| Server errors spend the error budget too fast | Alert to Telegram or Slack (below) | You, on the phone |
| A request failed with an unhandled error | Alert | You |
| Analysis jobs keep failing (3+ failures and half of the last hour's jobs) | Alert | You |
| A signed payment webhook could not be applied | Alert | You: a customer paid and may not have the plan |
| A payment webhook with a wrong signature | Alert (ticket) | Look today: a wrong secret after a rotation, or someone probing |
| Requests, durations, jobs, payments, burn rate | `GET /metrics` (Prometheus text) | A dashboard, when you add one |

Both workflow jobs run only when the repository variable `DATA_PRISM_URL` is
set (GitHub → Settings → Secrets and variables → Actions → Variables, for
example `https://data-prism.onrender.com`). GitHub pauses scheduled
workflows in a repository with no activity for 60 days; an outside uptime
monitor (UptimeRobot or Better Stack, free tier, checking `/healthz` every
5 minutes) is a good second line.

## The objective

**Availability: 99.5% of user requests are answered without a server error
(status below 500), over 30 days.** Probes and scrapes (`/healthz`,
`/readyz`, `/metrics`, static files) do not count. The error budget is the
0.5% left: about 3.6 hours of full outage a month, or many more hours of
occasional errors.

Alerts follow the *burn rate*: the error share of a window divided by the
budget share. A burn rate of 1 spends the budget exactly in 30 days.

| Alert | Fires when | Severity | Means |
| --- | --- | --- | --- |
| `fast_burn` | burn rate above 14.4 over the last hour **and** the last 5 minutes | page | 2% of the month's budget gone in an hour; at this pace all of it in about two days |
| `slow_burn` | above 6 over 6 hours **and** 30 minutes | ticket | 5% gone in 6 hours; something is degraded |

The long window makes the alert significant; the short one makes it stop
soon after the fault is fixed. A window with fewer than 20 requests is not
judged, so one error on a quiet night does not wake you. Each alert is sent
at most once per hour (`DATA_PRISM_ALERT_COOLDOWN_MINUTES`).

Not yet measured as objectives: analysis duration (visible in
`data_prism_http_request_duration_seconds` and the job counts) and
correctness, which the quality gates in CI watch instead.

## Setting up alerts

Telegram (simplest on a phone):

1. Talk to `@BotFather` → `/newbot` → copy the token.
2. Send any message to the new bot, then open
   `https://api.telegram.org/bot<token>/getUpdates` and copy `chat.id`.
3. Set `DATA_PRISM_ALERT_TELEGRAM_TOKEN` and `DATA_PRISM_ALERT_TELEGRAM_CHAT`
   on the web service (secrets, not in git).

Slack, Mattermost, Rocket.Chat or Google Chat: create an incoming webhook
and set `DATA_PRISM_ALERT_WEBHOOK_URL` (https only). Both channels can be on
at once. `/readyz` shows `"operations": {"alerts": ["telegram"]}` when they
are configured. Half-set settings stop the app at start-up.

An alert holds the alert name, the route template (`/vibedash/jobs`, never
a real path with ids), counts, the request id and the version. It never
holds data values, file names or exception messages, which can contain
customer data. On a server that may not reach the internet (on-prem), leave
the alert settings empty: alerts are the only outbound call they add.

## Metrics

`GET /metrics` with `Authorization: Bearer <DATA_PRISM_API_KEY>` returns:

| Metric | Type |
| --- | --- |
| `data_prism_http_requests_total{route,method,status}` | counter, status as `2xx`/`4xx`/`5xx` |
| `data_prism_http_request_duration_seconds{route}` | histogram, 50 ms to 120 s |
| `data_prism_events_total{event}` | counter of every named log event: `vibedash_job_completed`, `vibedash_job_failed`, `vibedash_preview_completed`, `unhandled_error`, `billing_webhook_rejected`, ... |
| `data_prism_analysis_jobs{status}` | gauge, jobs in the store by status; a growing `queued` means the worker is stuck |
| `data_prism_slo_burn_rate{window}` | gauge, 1 h and 5 min (absent with too little traffic) |
| `data_prism_slo_objective`, `data_prism_build_info{version}`, `data_prism_process_start_time_seconds` | gauges |

Counters start at zero when the process starts (every deploy); Prometheus'
`rate()` handles that. They are per process: the hosted service runs one
worker (`WEB_CONCURRENCY=1`); with more workers (the on-prem file starts 2)
each scrape reaches one worker and sees its share, so set
`WEB_CONCURRENCY=1` where you scrape metrics. The objective and the alerts
judge ratios and still work per worker. Grafana Cloud's free tier can scrape
the endpoint with the key.

## When an alert fires

Start every incident by writing down the time and the alert; finish it with
a short note of what happened (template at the end).

**`fast_burn` / `slow_burn`**

1. Open the host's logs and filter `"http_status": 5` (JSON logs) or
   `event=unhandled_error`; the `request_id` ties a log line to the alert.
2. Did it start with a deploy? Compare the time with the last deploy and
   `data_prism_build_info`. If yes, **roll back first, debug later**: on
   Render, the service → Events → the previous deploy → *Rollback*.
3. `/readyz` not ready? Its `issues` name the cause (disk not writable,
   state identity mismatch, account store). A state identity mismatch means
   the wrong disk is mounted: do not change `DATA_PRISM_EXPECTED_STATE_ID`,
   restore from backup ([BACKUP_RECOVERY.md](BACKUP_RECOVERY.md)).
4. Disk full? Retention cleans uploads after `VIBEDASH_RETENTION_HOURS`;
   enlarge the disk on the host if results are legitimately kept.

**Unhandled error**

The alert names the route and the exception type. Reproduce with the same
kind of input on a local copy, add a test that fails, fix, and let CI and
the deploy check confirm. If many users are hit, roll back.

**Analysis jobs failing**

1. `data_prism_analysis_jobs{status="queued"}` growing? The worker may be
   stuck: restart the service (jobs left running are marked
   `worker_interrupted`; their users can start them again).
2. Same exception type in `vibedash_job_failed` log lines? Treat it as an
   unhandled error above.
3. Memory: large uploads on a small instance get killed; check the host's
   memory graph and `MAX_UPLOAD_MB`.

**Payment webhook could not be applied**

A customer may have paid without getting the plan. In Lemon Squeezy →
Settings → Webhooks, open the failed delivery and read the response body
(it says why: unknown variant, unsigned account reference, test mode). Fix
the setting, then *Resend*: the store applies each event once and keeps the
newest, so resending is safe. If the account cannot be matched, refund or
contact the customer from Lemon Squeezy. See [BILLING.md](BILLING.md).

**Wrong webhook signature**

After rotating the signing secret, update `LEMONSQUEEZY_SIGNING_SECRET`.
If you did not rotate it, someone is posting to the webhook: nothing is
applied without the secret; keep an eye on the count.

## Incident note template

```text
Date, start and end time (Asia/Jerusalem):
Alert and how it was noticed:
Who was affected and how (requests failed, analyses lost, payments):
Cause:
What fixed it:
What will stop it happening again (a test, a check, an alert):
```

Blameless and short: the goal is the last line.
