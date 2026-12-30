# Multi-step calculations

Open **Multi-step calculations** under the question field. Pick an example,
replace its column names and values, then review the proposed roles and
units. One uploaded table supplies the observations. Use an explicit ID for
an entity, a category for a grouping field and measures for arithmetic.

## Examples

| Question | Order of operations |
|---|---|
| `Count CustomerID with total Revenue > 500 by Region` | Within each region, add revenue per customer, then count qualifying customers. One customer can appear in multiple regions. |
| `How many accounts generated more than $400 in April 2024?` | Select April, sum Revenue per AccountID and test the total against 400. |
| `Average total Amount per InvoiceID` | Sum all lines per invoice, then take the mean with equal weight per invoice. |
| `Total Amount where Status = Posted after deduplication by TransferID` | Keep posted rows, check the key and amount, then sum one amount per ID. |
| `Top 2 routes by total Fee after deduplication by PaymentID` | Resolve duplicates before ranking the groups by their totals. |
| `Rate of Clicks / Impressions by Channel` | Divide the two sums in each channel and display a percentage. |
| `Unit cost Spend / Signups by Campaign` | Divide total spend by total signups. Keep the result in the monetary unit. |
| `Median SetupMinutes + CycleMinutes by Plant` | Add the values on each row before taking the group median. |
| `Total Inspected - Rejected for North` | Match North to a unique category, subtract within each row, then sum. |
| `Share of rows where TransitHours > PromisedHours` | Count strict exceedances and divide by all rows in scope. |
| `Average TransitHours - PromisedHours where TransitHours > PromisedHours` | Compute the mean delay among late rows only. |

The supported grammar is bounded. Use single-field names in formulas,
spaces around arithmetic operators and an explicit aggregation. A question
can include a supported scope, group or ranking. Free-form nested formulas,
joins and arbitrary instructions are outside the current plan.

## Conditions on individual entities

See [thresholds and cohorts](ENTITY_THRESHOLDS.md) for worked examples
of a record minimum combined with an average, pooled occupancy and
repeat purchases after registration.

The service chooses when to test the condition from the question. It
first limits the rows to the requested period and filters. Within each
requested segment it then applies one of the following plans.

| Question | Calculation |
|---|---|
| `How many projects went over budget in March 2026 by Region?` | Sum Cost and Budget for each project in each region in March. Count positive differences. |
| `Total budget overrun across projects` | Net savings and overruns within each project. Add only positive project differences. |
| `Share of CustomerID with total Revenue - Cost above 40 by Region` | Test each customer's margin in the region against 40. Divide the qualifying count by the distinct customer count there. |
| `How many students passed at least two exams?` | Check Score ≥ PassMark on each row. Count passes per StudentID, then count students with two or more passes. |
| `Count ProjectID with at least 2 rows where Cost > Budget by Region` | Test each line for an overrun before counting the lines for each project. A project can qualify even if its overall cost is within budget. |
| `What percentage of campaigns had a CTR above 10% by Region?` | Divide total Clicks by total Impressions for each campaign, then give every campaign equal weight when computing the share. |
| `Which region had the highest share of projects over budget?` | Calculate the share separately in every region. Return the highest share including ties, subject to the display limit. |

For example, project A has line differences of +30 and −20. Project B
saves 20. One of two projects is over budget (50%). The total overrun
is 10 even though the portfolio as a whole is 10 under budget.

The report shows the rows used, the calculation order and the number
of qualifying entities out of all eligible entities. It includes
intermediate totals or matching row counts without listing individual
IDs. An ID can appear in several segments. Recompute across all rows
to obtain a portfolio count.

- Use additive amounts in compatible units. A repeated project budget
  or a series of balance snapshots can inflate totals. When every
  project has a single budget value and some IDs repeat, the natural
  budget question asks for [clarification](NATURAL_BUSINESS_QUESTIONS.md#guided-clarification).
  Choose **One budget per ID** for a project-wide budget repeated on
  every line. Choose **Budget per row** only for additive line budgets.
  The calculation keeps the requested filters and checks for conflicts
  before using a single budget for a project.
- Use one graded exam per row. If ExamID is present, repeated exams
  for a student within a segment block the exam count. Without ExamID
  the service assumes each row represents a separate exam. Append
  `Ignore attempts without a grade.` after the question to exclude missing
  scores. Missing pass marks on retained rows still block the calculation.
- Pooled rates require whole counts with the numerator between zero and
  the denominator on each row. Every campaign needs a positive total
  denominator. The threshold is applied before display rounding.

### Event counts

| Question | Order of operations |
|---|---|
| What percentage of drivers had at least two trips delayed by over 15 minutes in May 2026 by Route? | Select May trips. Within each route, count delays above 15 minutes for each driver. Divide drivers with two or more matches by all drivers observed on that route in May. |
| How many accounts had exactly zero failed payments? | Retain every observed account. Count payments labelled Failed for each account, then count accounts with zero matches. |
| How many customers placed at least two orders worth over $1,500? | Test each order amount against 1,500. Count customers with two or more qualifying orders. |
| How many drivers had at least two trips where Route = Express and DelayMinutes > 15? | Require both conditions on the same trip. Count qualifying trips per driver, then apply the minimum. |

The supported comparisons include **at least**, **more than**, **exactly**,
**at most** and **fewer than**. A driver can appear in several routes.
Only IDs observed in the selected population are eligible. A table of
trips alone cannot establish how many registered drivers took no trips.

Use one row per event. When a recognized key such as TripID is available,
a missing key or a repeated pair of DriverID and TripID in scope blocks
the calculation, even if the route differs. Without a key the report
states the one-event-per-row assumption. Purchases and returns require
an explicit transaction label. A single-event time threshold needs a
field with the requested scale, such as DelayMinutes.
An independent pass over the source rows verifies counts and denominators
before display. It cannot verify what a row represents in the source system.

### Per-event and per-entity thresholds

Suppose a customer placed three paid orders for $800, $400 and $400.
One order exceeded $500. Together they total $1,600 and average $533.33
for display. The following conditions therefore have different outcomes.

| Condition | Calculation | This customer |
|---|---|---|
| At least three paid orders worth over $500 each | Count paid orders with Amount > 500 | Fails with one match |
| At least three paid orders worth over $500 in total | Count all paid orders and compare their sum with 500 | Passes |
| At least three paid orders averaging over $500 | Count all paid orders and compare their sum with 500 times that count | Passes |

The calculation applies the period first, then works within each segment
and ID. The frequency and aggregate use the same matching rows. A share
includes every ID observed in the selected segment and period in its
denominator. An ID with no matching events cannot qualify for an amount
or average test. It can still qualify for a simple zero-event count.

The verifier independently reconstructs each ID's event count and sum.
It checks the number meeting the frequency requirement, the number
meeting both conditions, the intermediate totals and the final result.
Repeated recognized event keys, missing amounts on included events,
ambiguous amount columns and conflicting currencies block the calculation.
For an aggregate duration expressed in hours, the service can convert
the threshold to minutes when the only compatible field uses minutes.
The report shows the threshold in the field's units.

### Audiences and follow-up events

Use one row per event, a stable entity ID and one event label column
such as `EventType`. For dated questions, include one event date or
timestamp column. Use explicit years if the table spans several years.
The report shows the range of observed dates. Missing history can make
a conversion or repeat rate too low even when the arithmetic is correct.

- **Repeat purchase.** Count distinct IDs with at least two purchase
  events. “All customers” includes every customer observed in scope.
  “Buyers” includes only IDs with at least one purchase in scope.
  In a named month, both purchases must be in that month.
- **Cohort conversion.** Select IDs with the entry event in the first
  month. Check each ID for the follow-up event in the later month.
  Multiple target events still count as one conversion. Entry records
  determine the segment, even when the customer moves. Conflicting
  entry segments block the grouped result. An empty cohort has no rate.
- **Active buyers.** Require a consistent, explicit Active label in a
  customer status field and at least one purchase in the selected window.
  Active customers can have zero purchases. The three-month window ends
  on the latest event date in the file, inclusive. It starts one day
  after that date shifted back three calendar months. A file ending on
  March 31 therefore uses January 1 through March 31. Spend is the sum
  of purchase amounts. Refunds do not reduce this gross amount.
- **Returns.** A return must be strictly later than a purchase by that
  ID. Ties do not establish order. “Returned it” additionally requires
  the same ProductID, ItemID or SKU. A product match cannot establish
  which individual unit or order was returned.

Repeated event IDs for one entity and repeated purchase lines for the
same order are rejected when those keys are present. Without event keys,
check the one-event-per-row assumption yourself. The verifier rebuilds
histories using individual records and checks the reported counts and
fractions. The report contains group totals without individual IDs.

## Reading the result

- The filter note describes the initial population. The explanation gives
  contributing rows, the formula, and relevant group counts or fractions.
  A threshold on a total applies after grouping. With a row comparison,
  a count reports matches and a share keeps the whole eligible denominator.
- For net receipts, Amount must already contain signed values. The service
  checks recognized sale and return labels. It cannot reconstruct unrecorded
  returns or infer the sign convention from an unsigned table.
- Deduplication requires an explicit key. Rows sharing the key must agree
  on the selected value and grouping field within the selected population.
  Unrelated metadata can vary. Do not deduplicate additive invoice lines.
- A zero denominator in any compared group blocks the ranking. Monetary
  values require a consistent currency. The service does no currency
  conversion. With no currency column, a dollar threshold assumes dollars.
- For an active share of paid seats, PaidSeats takes precedence. When only
  Seats and ActiveSeats are available the report states the assumption that
  all seats are paid. Check the denominator before using this interpretation.
- A month without a year requires a single year on the chosen date axis.
  Missing operands block row arithmetic unless the question explicitly
  says `skipping incomplete rows`. Ties at the ranking boundary are retained.
  The report displays at most ten groups.

## Checking answers before display

When a direct answer says “Calculation checked against the source rows,”
the server has completed a second calculation on the analysis table. This
also applies to the numerical preview after a clarification. The dashboard
runs the check again when it builds its own answer. An HTML export carries
the recorded outcome of that check.

- For totals, averages, medians, extrema, percentiles, distinct counts,
  conditional counts, shares and rankings, a separate implementation
  applies the bound filters by row position. It checks group sizes,
  displayed values, ranking order, ties at the cutoff and population counts.
  For example, 3 of 12 and 6 of 24 both give 25%. Only the pair supported
  by the table passes.
- For derived metrics and multi-step analyses it also checks the evidence
  returned with the result, including skipped rows, duplicates, per-group
  entity counts, amounts and qualifying differences where applicable.
- Monthly revenue checks rebuild segment totals in cents. They reconcile
  changes, gains, losses and each level of the factor breakdown. For an
  initial scenario the check rebuilds the baseline, individual impacts and
  combined outcome using rational arithmetic. A cent moved from one factor
  to another fails the check even when the overall change still balances.

The calculation verifier uses Python collections and scalar arithmetic
independently of the primary filters and aggregations. Counts and integer
cents must match exactly. Nonfinite results fail. For nonzero floating
values, the tolerance is 16 units in the last place, capped at 0.000001
in the reported unit. Zero must match exactly.

If the values disagree (`calculation_mismatch`) or the check cannot run
(`verification_unavailable`), the service withholds the direct answer
and explains why. It does not substitute a different finding. Check
the filters, column meanings and units before retrying.

Both paths share the input table, question interpretation, column bindings
and date normalization. The check cannot establish that source data is
accurate, that the intended metric was chosen or that a change was causal.
It covers the server's direct calculation. Other charts, predictions,
forecasts and subsequent browser edits to a scenario are outside its scope.
Opening an older report does not rerun the check.

## Verification

Run `python -m unittest discover -s tests -p 'test_calculation_verification.py' -v`
to exercise incorrect populations, altered intermediate values, offsetting
cent errors, stale scenarios, verifier failures and report rendering.
The suite also checks seven questions on 75 seeded tables, then changes
the first result by 0.01 and requires the verifier to reject it.

Run `python -m unittest discover -s tests -p 'test_entity_analysis.py' -v`
to check intermediate values, ambiguity handling, web answers and five
questions against SQLite on 20 seeded tables (77123 through 77142).

Run `python -m unittest discover -s tests -p 'test_event_questions.py' -v`
to compare individual driver counts and route shares with SQLite and
check paid orders by channel on ten seeded tables (16200 through 16209).

Run `python -m unittest discover -s tests -p 'test_event_aggregates.py' -v`
to check event and entity thresholds in the web preview, including
SQLite comparisons for sums and averages on seeds 17200 through 17209.

Run `python -m unittest discover -s tests -p 'test_audience_questions.py' -v`
to check entry and follow-up months, repeated purchases, active status,
segment changes, timestamp ties and web results. The suite compares
conversions and same-product returns with SQLite on seeds 18200–18209.

Run `python -m unittest discover -s tests -p 'test_business_calculations.py' -v`
for independent fixtures and web regressions. The [exam](BUSINESS_EXAM.md)
describes the frozen six-domain replay and its limits.
