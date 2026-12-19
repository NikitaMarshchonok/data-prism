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
| `missing_measure` | ask | "Does open surgery work better?" with no outcome named: better by which column? |
| `period_outside` | stop | Every year the question names lies outside the data's dates |
| `identifier_measure` | stop | The measure named is an identifier ("average customer_id") |
| `task_not_supported` | stop | The task needs data of another shape (a trend with no dates) |

## Monthly revenue by segment

Ask “Why did revenue fall last month? Show the change by segment.” For a specific period
and group, try “Why did revenue fall by region in 2025-02 vs 2025-01?” The same calculation
supports “Почему упала выручка в прошлом месяце? Покажи вклад каждого сегмента.”
Choose a single revenue amount and a category. When the group is ambiguous, the data check
offers alternative questions that keep the selected period.

The default compares the latest complete month in the upload with its immediate predecessor.
One named month compares with the preceding month. Two named months compare earlier to later.
“Year over year” compares with the same month one year earlier. Use YYYY-MM for ambiguous dates.
Dates consistently on the first or last day of each month are treated as monthly totals.
Otherwise both months must cover every calendar day. A partial final month is skipped by default.
Daily averages help distinguish a shorter month from a lower daily sales pace.

| Segment | January | February | Change | Share of losses |
|---|---:|---:|---:|---:|
| Stores | 15,000 | 9,000 | −6,000 | 75% |
| Online | 12,000 | 10,000 | −2,000 | 25% |
| Partners | 3,000 | 5,000 | +2,000 | — |
| Total | 30,000 | 24,000 | −6,000 | — |

Losses total 8,000. Growth offsets 2,000, leaving a net decline of 20%. The split locates
the decline. Establishing a cause such as a price change needs separate evidence.

The report includes every segment across both months, up to 50. An absent segment has zero
observed revenue and is marked “no rows”. Blank category values form a separate group. A zero
starting amount has no percentage change. Missing amounts, mixed currencies, incomplete dates
and truncated uploads block the calculation. Use monetary amounts with up to two decimal places.
Apply filters before upload. The standalone HTML includes the same comparison.

### What changed within each segment?

Select **Revenue drivers** or ask “Why did revenue fall within each segment? Show each
factor in monetary terms.” Each count must describe the same business activity as the
revenue on its row. Use additive counts and avoid repeating monthly totals across rows.

| Available counts | What the report can split |
| --- | --- |
| Orders | Revenue = orders × average order value |
| Orders and visits | Orders = visits × conversion, where conversion is orders per visit |
| Orders and units sold | Average order value = units per order × revenue per unit |
| Units sold without orders | Revenue = units sold × revenue per unit |

The report derives ratios from monthly totals. It does not average row-level rates or use a
list price in place of realized revenue per unit. Changes in the product mix, discounts and
refunds can affect this value. Without an order count, one complete, unique order ID per row
also supports an order split. Repeated IDs could be order lines or duplicates, so supply
order counts at the right grain instead.

For any product x × y the split uses the change in x times the two-month average of y,
and the change in y times the two-month average of x. This divides the interaction equally.
For example, a move from 1,000 orders at 15 to 750 at 12 reduces revenue by 6,000.
Order volume contributes −250 × 13.5 = −3,375 and average order value contributes
−3 × 875 = −2,625. The nested splits use the same rule and scale back to money using
the average of the other parent factor. Each pair reconciles to its parent to the cent.
Adding child rows to the parent would count the same movement twice.

Missing or ambiguous counts, fractional or negative counts, zero monthly denominators,
or more orders than visits disable the affected split. The original segment change remains
visible when a segment is absent in one month or net revenue is negative. The calculation
attributes an observed change arithmetically. It cannot identify a causal intervention.

### Revenue scenarios

Choose **Revenue scenarios** on the upload page or use the calculator in a
revenue breakdown. A scenario answers a conditional question with arithmetic.
It does not predict demand, project costs or establish that a change is achievable.

| Question | Interpretation |
| --- | --- |
| What if traffic increases by 15%? | Multiply visits by 1.15 at fixed conversion and order value. |
| What if conversion reaches 10%? | Set orders per visit to 0.10. Increasing conversion **by** 10% instead multiplies its original value by 1.10. |
| What if traffic increases by 15% and conversion reaches 10%? | Apply both assumptions to the same observed month. |
| What average order value do we need to reach 50,000 in revenue? | Divide the target by observed orders, rounding the required average up to the next cent when necessary. |

Direct questions use the latest complete month in the upload, or all uploaded rows
when there is no time axis. A historical breakdown opens the calculator on the
later month of that comparison. The calculation uses positive revenue and complete
counts. A total uses pooled counts, never an average of segment conversion rates.
Use the selector to explore one available segment at a time. Changing the scope
resets the calculator. Apply other filters to the data before uploading.

Each factor's individual scenario is observed revenue times its new value divided
by its observed value. **Combine changes** multiplies the independent ratios before
rounding to cents. Orders and average order value can change together. Orders
cannot change alongside traffic or conversion, which already determine orders.
The same rule applies to average order value and its components. Units sold can
be combined with revenue per unit. Price here means realized revenue per unit.

**Compare separately** allows alternatives that overlap and highlights the
highest revenue among the edited rows, including ties. For 24,000 in revenue,
22,500 visits and 2,050 orders, traffic up 15% gives 27,600. Conversion set
to 10% gives 26,341.46. Combining them gives 30,292.68. The two standalone
gains do not add up to the combined gain because the conversion change applies
to the additional traffic too.

Counts in a hypothetical scenario can be fractional. Calculations use exact
ratios and round monetary outputs to the nearest cent, with even ties.
Editing the calculator leaves the original answer and uploaded data unchanged.
The standalone HTML opens with the original question's assumptions. Interactive
edits stay in memory and disappear on reload.

## Matching questions to columns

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

## Step 29b: the data behind the answer

A question can fit the table and the answer can still mislead: the measure is mostly empty, one row
makes the whole link, a column was written after the outcome.  After the engines run, the subject of
the answer (the measure, the outcome, the two columns of a link or a comparison) is checked
(`src/answer_checks.py`, combined in `vibedash/answer_gate.py`).  The empty and constant measure
checks also run before the run, so the landing card says so before anything is computed.

| Code | Effect | When |
|---|---|---|
| `measure_missing` | stop | The named measure is empty in 70% of rows or more |
| `measure_constant` | stop | The named measure has one value |
| `target_one_class` | stop | The outcome to predict has one value ("nobody cancelled") |
| `target_leak` | limit, replaces the headline | One column predicts the outcome almost perfectly (rank AUC >= 0.98): it was probably written after it; the model is retrained without it and the page says so |
| `influential_point` | limit, replaces the headline | Without one row (largest Cook's distance, or one of the 5 highest-leverage rows) the correlation moves by 0.3 or more, changes sign, or a "formula" link exists only because of that row |
| `mixed_scale` | limit, replaces the headline | One group's median is about a conversion factor (60, 100, 1000, 1024, 3600, 10 000, 86 400, a million; within x1.25) times another's, with the same relative spread: probably other units |
| `third_factor` | limit, replaces the headline | A gap of at least two standard errors between two groups turns the other way once compared within the levels of another column (Simpson's paradox) |
| `causal_question` | limit, a note | The question asks for a cause ("does X cause Y", «из-за чего»), the data is observed, not assigned at random |

Order: stop > ask > limit > answer.  A replacing limit becomes the headline and the numbers stay
below it; a note goes into the caution next to the answer.

Engine changes found by the traps: the A/B engine reads `treated`/`exposed`/`intervention` as a
split and prefers the column named in the question; labels such as `old_subject`/`new_subject` count
as arms; when the router picks an experiment readout the A/B engine runs even if the question did
not say "A/B test"; a yes/no cause question ("does X affect Y?") is a link, not a driver analysis;
an effect of a change with no date asks first; "the heaviest", "works better" are comparisons.  The
statistical engine no longer withholds a link when rows are distinct units (a unique id) spread
over fewer than 8 groups: it tests the link within the groups (demeaned correlation) and says so.

### Numbers

| Set | After 29a | After 29b |
|---|---|---|
| Development, 32 | 25 right, 7 wrong | 32 right |
| Blind set 1, 30 (no longer blind: seen after 29a) | 20 right (first run) | 30 right |
| Blind set 2, 14, written 2026-12-15 before the run | - | first run: 10 right, 4 safe, 0 wrong; now 12 right, 2 safe, 0 wrong |

The four "safe" cases of the second set's first run were all asks where a stop or a limit was
expected.  General causes were fixed after the run: an empty or constant measure now stops before
the run instead of being asked about, and "the heaviest" / "works better" are read as comparisons.
Two stay safe: `subs_nobody_cancelled` (the
outcome is not named, so the product asks which column to predict before it can see that it has one
value) and `kidney_simpson` ("does open surgery work better?" asks which column "better" means; the
planted effect is weak: with `success` chosen the overall gap is 1.97 standard errors and the two
stone sizes disagree, so no limit is named and the answer is "no reliable difference").

The final run also caught three regressions introduced during the step and fixed before delivery:
panel forecasts did not run (an edit moved them under the experiment branch), "other units" fired
on real planets data (`orbital_period` by discovery method, 4812 times: a real gap, hence the
conversion-factor rule), and "work better" without a measure answered about another pair of
columns (hence `missing_measure`).

Earlier exams did not move: real-data development 36 correct / 4 honest / 0 wrong, blind exam
26 / 1 / 2, several files 10 / 10.

## Limits

* The check reads question shapes in English and Russian only; other wording passes through.
* The Russian word list is small (about 60 stems); an unknown word in a recognised shape asks.
* Data checks look at the columns of the answer only; a problem in another column is not named.
* `mixed_scale` knows common conversion factors only; a slip by another factor is not seen, and a
  real gap close to a factor (about a third of ratios above 50) with the same spread is flagged.
* `third_factor` looks at category columns with 2-10 levels and two-group comparisons only; a
  confounder that is a number, or a reversal across three or more groups, is not seen.
* Leakage is judged by one column at a time; two columns that leak together are not seen.
* `causal_question` names the limit; it does not estimate the cause (that is step 31: an effect
  without an experiment).
