# Ask or stop before answering

A well-formatted answer to a question the data cannot answer, or to a question the person did not
ask, is worse than no answer: people trust it.  Before this step the product almost never asked:
when the router knew the question was unclear, the page hid its question and showed an overview
with a confident headline; when the question named a measure the table did not have ("why did
profit fall?"), the answer was about another column.

## What happens now

1. **Before the run** the landing page sends the file and the question to
   `POST /vibedash/question-check` (the data check `POST /vibedash/readiness` returns the same
   `question_check` when a question is sent).  When the question does not fit the table, a card
   under the question says why and offers the person's own question rewritten with each column
   that could be meant; one click puts it in the question box and checks again.
2. **After the run** the same check (`src/question_check.py`) runs on the confirmed table.  When it
   asks or stops, the report (`two_level_report["gate"]`) leads with that instead of an answer, gives
   no answer to the question, and the rest of the page says it is an overview of the data, not an
   answer.  API clients that skip the landing page get the same.

| Code | Asks or stops | When |
|---|---|---|
| `unknown_measure` | ask | The question names a measure no column matches ("profit", «прибыль») |
| `ambiguous_measure` | ask | One word fits several columns ("sales": `sales_units`, `sales_amount`) |
| `unknown_group` | ask | "Compare Paris and Berlin" when no column has those values |
| `several_tasks` | ask | Two main tasks in one question (forecast and drivers) |
| `unclear_task` | ask | No task the product knows ("is this good or bad?") |
| `missing_change_date` | ask | The effect of a change, with no date and no on/off column |
| `missing_target` | ask | A prediction with no outcome named |
| `period_outside` | stop | Every year the question names lies outside the data's dates |
| `identifier_measure` | stop | The measure named is an identifier ("average customer_id") |
| `task_not_supported` | stop | The task needs data of another shape (a trend with no dates) |

How a question is read: only shapes it recognises ("why did X fall", "what drives X", "which Y has
the most X", "forecast X", "compare A and B", a year), so a question it cannot parse is left to the
router instead of being blocked.  A phrase matches a column by its words, by stem (score/scores,
survival/Survived, conversion/converted), by the domain packs' names (sales -> revenue) and, for
Russian, by a word list (выручка -> revenue, расходы -> cost).  An identifier counts only when the
phrase names all of it ("employee satisfaction" is not about `employee_id`).

Two router fixes came with it: "which channel has the highest revenue" / «какой канал приносит
больше выручки» is a comparison of groups (it used to fall back to an overview), and "did the new
checkout increase purchases?" on a table split into control and test groups is a readout of that
split.  The analysis focus now finds English columns named in Russian and plural multi-word names
("math scores" -> `math_score`).

## How it is measured

`vibedash/trust_cases.py` (development, 32 cases) and `vibedash/trust_holdout_cases.py` (blind,
30 cases in other fields and wording, written on 2026-12-14 before any of this existed) plant one
problem each in synthetic data and name what a careful analyst does: ask, stop, answer with the
limit named, or (controls) just answer.  `python evaluate_trust.py [--holdout]` sends each case
through the same requests as the browser and scores what the person sees first: `right`, `safe`
(no confident answer, but not the best behaviour), `over_cautious` (a control not answered) or
`wrong`.

| Set | Before | After |
|---|---|---|
| Development, 32 | 11 right, 21 wrong | 25 right, 7 wrong (all 7 are step 29b: data checks and limits) |
| Blind, 30, first run | 8 right, 1 over-cautious, 21 wrong | 20 right, 3 safe, 2 over-cautious, 5 wrong |

Blind run after 29a, by expected behaviour: ask 7 right + 1 safe; stop 8 right + 1 safe; limit 0
right (step 29b); controls 5 right, 2 over-cautious, 1 wrong.  Two of the three control misses had
general causes that also show elsewhere (a Russian comparison answered with another link, as
`ctl_compare_ru` on the development set; "did the new X increase Y" on A/B data routed to a dated
change) and were fixed after the run, so the blind score above is the first run, not a rerun.  The
third (`ctl_study_time`: students in 3 schools, the link test withheld because rows of one school
are not independent) is a policy of the statistical engine, left for 29b.

The earlier exams did not move: real-data development 36 correct / 4 honest / 0 wrong, blind exam
26 / 1 / 2, several files 10 / 10, the router's 136 cases and the 216 question-focus cases.

## Limits

* The check reads question shapes in English and Russian only; other wording passes through.
* The Russian word list is small (about 60 stems); an unknown word in a recognised shape asks.
* Data checks for the named measure (mostly empty, constant, too few rows per group) and the
  limits next to an answer (target leakage, cause asked of observational data, one influential
  row, mixed units, a third factor that reverses a comparison) are step 29b.
