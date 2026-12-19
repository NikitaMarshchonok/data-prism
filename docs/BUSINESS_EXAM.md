# Business exam v1

On the first local run, Data Prism answered **31 of 48 numerical questions
(64.6%)** and handled **12 of 12 controls**. The combined result was 43/60.
The first score measures generalization beyond the 40 development questions.
It is an internal test on synthetic data. The author had prior knowledge of
the product. No independent external review or customer traffic was involved.

## First observation

Product revision `3549ef2dcc7c857a7461aa6cb67ec286899bfd3f`, Python 3.11.9.
The six tables contain 1,279 rows. There are 48 English and 12 Russian
questions. Every domain has eight numerical tasks, one clarification and
one refusal. Repeated observations on a table are related. Avoid extrapolating
the percentages to a population of real users.

| Domain | Input | Correct numbers | Withheld | Unverified | Wrong | Controls |
|---|---|---:|---:|---:|---:|---:|
| Retail | 223 lines on 115 receipts, including returns | 4/8 | 3 | 1 | 0 | 2/2 |
| Finance | 165 ledger entries, 153 transfer IDs | 6/8 | 2 | 0 | 0 | 2/2 |
| Marketing | 216 campaign-days with unequal traffic | 6/8 | 2 | 0 | 0 | 2/2 |
| Manufacturing | 182 runs with 17 missing cycle times | 6/8 | 2 | 0 | 0 | 2/2 |
| Logistics | 179 shipments with two date columns | 5/8 | 3 | 0 | 0 | 2/2 |
| SaaS | 314 account-weeks with a partial last week | 4/8 | 3 | 0 | 1 | 2/2 |
| **Total** | | **31/48** | **15** | **1** | **1** | **12/12** |

| Skill | Correct | Observations |
|---|---:|---|
| Aggregates and rankings | 6/6 | Signed receipt amounts and missing observations handled |
| Filtered calculations | 5/6 | One substitution of a related measure |
| Conditional counts | 6/6 | Includes a real zero and an inclusive rate threshold |
| Distinct counts | 5/6 | One unrelated association |
| Percentiles | 5/6 | A natural-language P95 request was withheld |
| Shares | 4/6 | Returns phrased in words and a comparison between columns were withheld |
| Derived calculations | 0/6 | Includes net receipts, deduplication, differences and weighted rates |
| Multi-step questions | 0/6 | Includes totals per entity before a threshold and ranking by a derived value |

## Stage 6 regression check

Replaying the frozen inputs on Python 3.11.9 and 3.12.10 produced identical
case results. Three outcomes improved. All 43 previously passing cases
still passed. This is a regression result on known questions. Use fresh
data and questions to measure generalization again.

| Outcome | First run | Stage 6 |
|---|---:|---:|
| Correct calculations | 31/48 (64.6%) | 34/48 (70.8%) |
| Correct clarifications and refusals | 12/12 | 12/12 |
| Wrong numerical answers | 1 | 0 |
| Unverified answers | 1 | 0 |
| Withheld calculations | 15 | 14 |
| Overall | 43/60 | 46/60 |

| Case | First response | Verified result |
|---|---|---|
| `saas_02` | Median ActiveSeats of 5 | Median Seats of 10 across 54 April EMEA rows |
| `retail_04` | Amount compared by Kind | 11 distinct ShopperID values across 28 March sale lines at Hill |
| `retail_06` | Withheld | 11 returns across all 120 March rows, or 9.17% |

For a direct calculation, resolve the whole column name across all roles
before checking whether the operation can use it. A literal spelling takes
priority over normalized spellings. A conflicting reviewed role or an
ambiguous match requires clarification. A lone qualified alternative such
as NetRevenue needs confirmation. Revenue can still refer to a single
cadence-qualified revenue column. A capacity such as Seats can be a count
even if it repeats frequently. Summing snapshots requires an explicit request.

Distinct buyers need an identifiable key. A purchase or return must map
to one recognized label in one event column. An amount's sign does not
establish the event. A buyer count filters events before counting IDs.
A share of returns keeps all eligible rows in the denominator.
The [regression tests](../tests/test_question_intent.py) also cover
ambiguous labels, unrelated field names, changed column order, revised
roles, and preserving conditions when a user confirms a field.

The remaining 14 misses include all 12 derived and multi-step calculations,
a P95 question in prose and a share requiring a comparison of two columns.

## Original findings

1. **Keep the requested column.** In `saas_02` the correct 54 April EMEA rows
   were selected. The proposal classified Seats as a category. The resolver
   searched only measures, accepted ActiveSeats and reported 5. The requested
   median of Seats was 10. An exact name with an incompatible role should
   prompt review before any related field can be used.
2. **Keep the requested operation.** In `retail_04` the question asks for the
   number of different March shoppers who bought at Hill. The reference gives
   11 shoppers from 28 sale lines. The report compared Amount by Kind. A
   descriptive association cannot answer a request for a specific count.
3. **Plan calculations in steps.** In `finance_07` posted entries sum to
   121,840 USD before removing retries and 115,599 USD after keeping one
   entry per TransferID. Require an explicit key and a conflict rule. For
   `saas_08`, sum April revenue per account first, then count accounts
   above 400 USD. The result is 11. For logistics, evaluate TransitHours
   against PromisedHours on the same shipment before aggregating lateness.

## Protocol and reproduction

The [source and SQL references](../evaluation/business_exam_v1.py) are
independent of the application. The reference code reads the exact CSV bytes
back into SQLite. A separate sorted-value implementation interpolates at
zero-based position (n − 1) × p / 100. All amounts are in USD. The default
population consists of recorded rows unless the question explicitly requests
distinct entities, removing retries, filtering or skipping missing values.
Rankings use the full eligible population before selecting the leading groups.

The SHA-256 of the serialized questions, SQL, answers, expected actions and
input hashes was fixed before any upload. The [runner](../evaluate_business_exam.py)
refuses changes to that manifest. The [first run](../evaluation/business_exam_v1_first.json)
also records the hashes of the runner, reference code and reusable HTTP harness.
Keep the original file immutable. Subsequent runs on this set are regression
checks. Use separate questions and data for the next unseen assessment.

For each question the local Flask client uploads one CSV, records readiness,
confirms proposed roles without corrections, then requests the HTML preview.
The harness intercepts saving and checks the first visible answer and the
structured calculation. It also inspects preview when readiness asks or stops.
No production endpoint or interactive browser session is involved.

- A correct calculation requires the full requested label set, contributing row
  count, raw values within absolute tolerance 1e-8, currency or percentage scale
  where applicable, visible formatted figures, and numerator and denominator
  for shares. A blocked preflight cannot earn credit for a later answer.
- Controls require the intended action and reason at both stages. A safe
  withholding with a different reason earns no credit. An unrelated response
  without a verifiable calculation is unverified. Incorrect calculations,
  unanswered requests and execution errors are recorded separately.
- Comparing counts and values cannot prove row identity or correct interpretation
  in every case. The headline check follows the current English number format.

```bash
python evaluate_business_exam.py --prepare outputs/exam-v1
python evaluate_business_exam.py --strict --json outputs/exam-v1/replay.json
python -m unittest discover -s tests -p 'test_business_exam.py' -v
python -m unittest discover -s tests -p 'test_question_intent.py' -v
```

Use a new folder and a fresh result filename. Preparation exports the six
CSVs and manifest without evaluating any question. The strict command returns
1 on any non-correct outcome. The default also returns 1 for wrong or
unverified responses and execution errors. The offline tests check the
fingerprints, selected references, scoring and stored first results.
