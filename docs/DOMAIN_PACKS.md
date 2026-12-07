# Domain packs

The engines know statistics, not business. A column called `revenue` and a
column called `body_mass_g` look the same to them: numbers. A data scientist
who joins an online shop knows more on day one: revenue is money and is
summed, conversion is orders divided by sessions and must not be averaged
over days, a refund is a negative amount, two currencies cannot be added, and
churn going up is bad. A *domain pack* writes that knowledge down as a
configuration file, so the same engines read a field the way a specialist of
that field would.

A pack is data, not code: `src/domain_packs/<id>.json`. Adding a field means
adding a file; the code that reads it (`src/core/domain_pack.py`) does not
change. The first pack is `commerce`: online shops, marketplaces and
subscription software.

## What a pack holds

| Part | Contents | Used for |
| --- | --- | --- |
| `metrics` | Each metric: id, title, kind (`money`, `count`, `share`, `outcome`, `number`), how it aggregates (`sum`, `mean`, `ratio`, `none`), which direction is good (`up`, `down`, `neutral`), column names in English and Russian, allowed range, the parts of a ratio, why it may be negative | Reading columns, checks, the good or bad direction in plain words |
| `roles` | Names of the customer, order id, currency, product and segment columns | Checks (duplicate orders, mixed currencies) and questions by segment |
| `questions` | Questions the field asks, in English and Russian, each with its task and what the data must have | Suggested questions on the results page |
| `derived` | Metrics that two other columns give (revenue = quantity × price) | A note when the metric is missing but can be computed |
| `checks` | Which field checks to run | Data checks shown before the answer |
| `activation` | How much evidence switches the pack on | Leaving other fields alone |

`parse_pack` refuses a pack with an unknown field, kind, task, need, check,
or a ratio whose parts are not metrics of the pack, so a typo fails at start-up
and not in front of a user.

## How a table is recognised

1. **Roles first.** A column is a role only if its whole name is one of the
   role's names, or that name plus `_id`, `_name`, `_code`, `_type` or `_no`.
   `InvoiceNo` is an order id; `InvoiceDate` is not, and `DeviceProtection` is
   not a device segment.
2. **Metrics by name, then by values.** A name matches exactly, as a set of
   words (`Sales Amount`), or by a prefix (`заказ*`). Then the values must fit:
   an outcome has exactly two values, other kinds are at least 90% numbers.
   Identifier and date columns are skipped, and a column whose name says
   percent or discount cannot be money or a count
   (`Unit Price Discount Pct` is not a price).
3. **Activation.** The pack switches on when it finds a core metric (revenue,
   orders, conversion, average order value, purchase, churn, recurring revenue)
   or two different metrics. Otherwise the table is left as it is.

The dashboard data carries the reading under `domain` (contract `domain-v1`):
the pack, each column with its metric and why, the roles, the checks, notes,
the language of the question and the suggested questions.

## Checks of the field

| Check | Fails or warns when | Why it matters |
| --- | --- | --- |
| `mixed_currency` | A currency column holds more than one code while money columns are summed | Dollars plus euros is not a number |
| `duplicate_ids` | An order id repeats and there is no product column | Repeated orders inflate revenue; with a product column the rows are order lines and repeats are expected |
| `range` | A share is below 0 or above 1 (or 100 when it is recorded in percent), or a count is negative | An impossible value means the column is not what its name says |
| `negative_values` | Revenue or quantity has negative rows | Probably refunds or returns: totals are net of them |
| `part_exceeds_whole` | More orders than sessions in a row | The funnel is broken or the columns mean something else |
| `ratio_of_sums` | The average of a rate column differs by more than 5% from total numerator / total denominator | The average of daily conversion gives a quiet day the weight of a busy one |

The checks reach the report as one finding of the `domain_checks` engine
(task `data_readiness`, evidence `exact`). A failure or warning is shown as a
"Data check" card before the answer, since the answer stands on the same
numbers; a failure is also named under the headline ("Check the data first:
Amounts in 3 currencies are added together.").

## Questions the data can answer

A question is suggested only when the data has what it needs (a date, a
segment with 2 to 8 levels, an experiment, a before/after change, the metric).
Each one is written in words the task router understands, so a click runs the
analysis it promises. The pack also helps the router: "Which customers will
churn?" or "Кто из клиентов уйдёт?" finds the `Churn` column as the target,
which the router cannot do from the word alone.

The pack also tells the plain report which way is good: "churn rose" becomes
"That needs attention.", "revenue rose" becomes "That is good for the
business."

## How well it works

**Synthetic set**: 10 commerce tables with a known reading
(`vibedash/domain_pack_cases.py`) and the 13 tables of other fields from
`vibedash/data_profile_cases.py`, 10 random seeds each.

| Measure | Result |
| --- | --- |
| Pack switched on for commerce tables, off for others | 150 of 150 on, 0 of 80 wrongly on |
| Every column read as the right metric | 100 of 100 |
| Planted faults found (two currencies, repeated orders, refunds, broken funnel, averaged rate) | 60 of 60 |
| Clean checks passed | 50 of 50 |
| Suggested questions sent to their task by the router | 1300 of 1300 |

The synthetic names are friendlier than real ones, so these numbers are an
upper bound.

**Public real data:**

| Dataset | Reading |
| --- | --- |
| Telco customer churn (7,043 rows) | `MonthlyCharges` recurring revenue, `TotalCharges` revenue, `Churn` churn. "Which customers will churn?" in English and Russian picks `Churn` as the target; the chosen model has AUC 0.85, and the cost threshold (a missed churner costs 5 false alarms) lowers the cost per customer by 38% against the 0.5 threshold |
| Online Retail (100,000 rows) | `Quantity` and `UnitPrice` read; `InvoiceNo` order id and `StockCode` product, so rows are order lines; 2,079 negative quantities (2.1%) flagged as returns; note that revenue is quantity × price |
| AdventureWorks sales | `Sales Amount` revenue, `Order Quantity` quantity, `Unit Price` price |
| Sales by region (51 rows) | `sales` revenue, `region` segment |
| Titanic, penguins, flights, health spending, diamonds, cars, tips | Left alone |

Building the set found two router bugs that every user would have hit:
"Is one channel always **ahead** on revenue?" and "Всегда ли один магазин
**впереди**…" were sent to the forecast, because "ahead" and "вперёд" read as
a forecast horizon. Both are fixed and kept as tests.

## Limits

- Columns are read by **name**. A column called `x7` holding revenue is not
  recognised; a column called `revenue` holding something else is, though the
  checks catch some of those cases (impossible ranges).
- Amounts written as text (`$2.39`) are not parsed, so such a column is not
  read (the Chipotle orders table).
- Dates kept as integer keys (`20170101`) are not read as dates, so the time
  questions are not offered (AdventureWorks).
- The interface is in English; only the suggested questions follow the
  language of the question.
- There is one pack. A table from finance or medicine gets the general
  analysis, as before.
- The checks say what looks wrong; they do not fix the data.

## Adding a pack

1. Copy `src/domain_packs/commerce.json`, change `id`, `title` and the lists.
2. Add cases with a known reading in the style of
   `vibedash/domain_pack_cases.py`, including tables the pack must leave alone.
3. Add tests in the style of `tests/test_domain_pack.py`: the pack must
   parse, read its cases, leave the other fields alone, find its planted
   faults, and every suggested question must route to its task.
