# What kind of data is this?

Before choosing a method, a data scientist first looks at how the rows are
organised: is there a time axis, do the same stores or patients repeat, is
there a split into control and treatment, did something switch on at a known
date? The data profiler (`vibedash/data_profile.py`) answers these questions
in one place and names the *data shape* and the tasks it allows. The task
router ([TASK_ROUTER.md](TASK_ROUTER.md)) chooses a task with this profile.

The profiler reuses the detectors the engines already use (column roles,
the repeated-entity detector, the A/B engine's split finder, the change-effect
switch finder), so it agrees with the engines by construction.

## What it finds

| Part | What it says |
| --- | --- |
| `roles` | Role of every column: `measure`, `category`, `temporal`, `identifier`; `roles_source` is `confirmed` when the user confirmed them in the semantic contract |
| `time` | The time column, whether it is a calendar date or a number (MJD, seconds), the step (`minute`, `hourly`, `daily`, `weekly`, `monthly`, `quarterly`, `yearly`, or `irregular`), number of periods, first and last, whether steps are regular, gaps, rows per period |
| `entity` | The column that repeats over time (store, player, sensor), the number of units, the median periods per unit, the share of units observed in every period, rows that repeat the same unit and period |
| `experiment` | The split column, its levels, the control, the confidence, and whether the groups ran at different times |
| `change` | A dated change: from the question ("the promotion launched on 2025-05-01") or from a yes/no column that switches on once in some units while other units never switch |
| `target` | The target the user confirmed, if any |
| `shapes` | Every shape that fits, each with a confidence (`high`, `medium`, `low`) and the reasons |
| `primary_shape` | The most confident shape; on a tie, the most specific one |
| `tasks` | Catalog tasks that the `high` and `medium` shapes allow; `predict` only with a confirmed target |
| `warnings` | Numeric time, uneven steps, gaps, repeated cells, no target |

## Shapes

| Shape | When |
| --- | --- |
| `experiment` | A split column whose levels are arms of a test. `high` when the A/B engine's own rule finds it (a variant-like name and control/treatment labels); `low` when it is found only with relaxed rules and the levels still look like arms (for example placebo/treatment). Groups of people such as `age_group` are not arms |
| `before_after` | A dated change (`high`); or variants that ran at different times (`medium`): then it is a before/after comparison, not a randomized test |
| `panel` | A time axis and a unit that repeats over at least three periods. `high` when the repeated-entity detector calls it a panel unit or at least half the units are observed in every period |
| `time_series` | A time axis without repeating units: `high` with at least 8 periods, `low` with fewer. A panel is also a `medium` time series (the units can be added up) |
| `table` | No time axis (`high`); rows close in time are not independent, so with a time axis it is only `medium` |

## Tested on many fields

`vibedash/data_profile_cases.py` holds 13 tables from retail, SaaS, product
A/B tests, medicine, banking, sport, education, physics, astronomy, industry
and a table with Russian column names, each with the shape and facts the
profiler must find. Every case passes on 15 random seeds; the tests run three
of them. The task router's evaluation set asks questions about these tables.

## Where it appears

`generate_dashboard_data` adds `data_profile` to the dashboard data, with the
confirmed roles when a semantic contract was used. A profiler failure gives a
profile with an error warning instead of a broken upload.

## Not yet

* Engines still find their own time axis, unit and split; the profile only
  reports them. The [task router](TASK_ROUTER.md) reads it to choose a task.
* A numeric time axis is reported, but trend and forecast engines use only
  calendar dates.
* Long tables (one row per unit, measure and period) and several tables at
  once are not recognised.
