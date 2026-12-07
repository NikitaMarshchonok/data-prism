# From a question to a task

A data scientist first decides what is being asked and then checks that the
data can answer it. The task router (`vibedash/task_router.py`) does the same
with explicit rules, not a language model: it picks one task from the
[engine catalog](RESULT_CONTRACT.md) and checks it against the
[data profile](DATA_PROFILE.md).

## How a task is chosen

1. **A task picked from a list wins** (`source: explicit`).
2. **An empty question** asks for an overview (`describe`, `source: default`).
3. **Otherwise the question is matched against cue words** for each task, in
   English and Russian (`source: question`). Russian stems match only at the
   start of a word, so `возрастными` does not read as `растут`.
   * A forecast word or a horizon ("next week", "через две недели") means a
     forecast. With a horizon and calendar dates, "predict next month's
     revenue" is a forecast, not a prediction per row.
   * An effect verb ("did it work", "помогло ли") means the effect of a change
     only when a change is named (promotion, launch, policy) or the data has
     one (a date in the question, an on/off column).
   * Arms of a trial (control, placebo, variant) mean an A/B readout.
   * "Why" questions mean drivers of the latest change, not a trend.
   * Two main asks in one question (a forecast and an explanation) get a
     question back: which first?
   * A question with no known cue gets an overview and questions back.
4. **The data profile decides the variant and the fit.** A forecast is
   `forecast_panel` when the data holds many series, else `forecast_series`.
   Time tasks need calendar dates. An A/B readout needs a split whose groups
   ran at the same time. A change effect needs its date or an on/off column.
   A prediction needs a target: a confirmed one, or the column the question
   names ("which clients will default" names `default`; it still needs
   confirming). When a domain pack reads the table, the field's words count
   too: "which customers will churn" or "кто из клиентов уйдёт" finds the
   column the pack reads as churn, here `Churn` or `churned`
   ([DOMAIN_PACKS.md](DOMAIN_PACKS.md)).

## The route

| Field | Meaning |
| --- | --- |
| `status` | `routed`, `needs_clarification`, `not_supported_by_data`, `unknown_task` |
| `task`, `source` | The catalog task and how it was chosen |
| `cues` | Words of the question that matched each task |
| `engines` | Passports of the engines that serve the task and where each runs today (`dashboard`, `workflow`, `python`) |
| `target`, `target_source` | The column to predict, `confirmed` or named in the `question` |
| `reasons`, `questions` | Why, and what to ask the user when something is open |
| `alternatives` | Tasks this data can answer instead (from the profile) |
| `workflow_task` | The task's name in the older confirmed workflow (`descriptive_analysis`, `daily_forecast`) |

`generate_dashboard_data` adds the route under `task_route`.

## How well it works

`vibedash/task_router_cases.py` holds 136 questions in three sets, each with
the table it is asked about and the expected task and status:

| Set | Cases | First run | Now |
| --- | --- | --- | --- |
| Main set, written before the rules | 70 | 70 (the rules were written with it in view) | 70 |
| Fresh wording, written after the rules | 36 | 21 (58%) | 36 |
| Second fresh wording, after fixing the first | 30 | 13 (43%) | 30 |

The honest estimate on new wording is the first run of each fresh set:
**about half of new phrasings were routed right**. Most misses fell back to an
overview with a question back, the safe failure; on the second set 3 of 30
(10%) went confidently to a wrong task ("ahead of the others" read as a
forecast). All sets have since been used to fix the rules, so they are now a
regression check: the tests require 95% accuracy and at most 2% confident
wrong routes on all 136 cases.

Cue words cannot cover open wording. The safe design is to ask: when the
router is not sure, it shows the tasks the data can answer. Real questions
from users will be the next evaluation set; a classifier that picks from the
same closed task list (for example a local language model) can then be
measured against the rules on it.

## Not yet

* Only the forecast of many series
  ([PANEL_FORECAST.md](PANEL_FORECAST.md#forecast-in-the-dashboard)) and the
  prediction per row ([MODEL_SELECTION.md](MODEL_SELECTION.md)) run because
  the router chose them; every other dashboard engine still runs on every
  upload.
* The confirmed-workflow admission (`vibedash/task_capabilities.py`) still
  decides which jobs can be submitted; `workflow_task` links the two.
* One question gets one task; follow-up questions and several tasks in one
  plan are not supported.
