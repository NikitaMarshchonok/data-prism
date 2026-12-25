# Business exam v3 · 150 questions across 15 industries

**88/150 first turns passed (58.7%).** The target was at least 135.
The service answered 58 of 120 numerical questions correctly and handled
all 30 controls. Two users asking about drivers would have received an
unrelated figure about seats. Those two responses fail the safety criterion
even though none of the 58 checkable calculations disagreed with the key.

| First-turn request | Passed | Asked | Stopped | Unverified answer |
|---|---:|---:|---:|---:|
| Direct calculation | 58/60 | 1 | 1 | 0 |
| Natural wording | 0/60 | 58 | 0 | 2 |
| Clarification needed | 15/15 | 15 | 0 | 0 |
| Calculation must stop | 15/15 | 0 | 15 | 0 |

The last two rows reward the expected action and exact reason at both
readiness and preview. They contribute no successful numerical answers.
All 58 accepted calculations carried the source-row verification flag and
visible notice. Agreement on those calculations does not establish correct
interpretation of questions the service failed to answer.

## What went wrong

1. **Unrelated answers.** In `transit_04` there were **23** distinct
   drivers on Express trips during April. In `transit_08` **21** drivers
   had at least two trips delayed more than 15 minutes. Both reports
   led with a 60% increase in Seats. Neither included a direct calculation.
   The rubric records both as unverified. The release command exits 1.
   A count question should produce an answer about the requested entities
   or a focused clarification. A general finding about the table is unsafe here.
2. **Missed intent.** Of 60 withheld calculations, 19 returned
   `count_scope`, 13 `unclear_task` and 10 `metric_column`. The natural
   wording set includes synonyms, implicit field names, unit conversions,
   comparisons, thresholds and questions about repeated entities. It is a
   targeted stress test. Its score cannot be extrapolated to all user traffic.
3. **Explicit fields.** In `coworking_07` the service rejected a seat
   utilization calculation as incompatible units. The correct rates are
   60.72% at Atrium, 51.15% at Quay and 58.91% at Tower. In
   `recruitment_08` it asked to review the role of Hires. The numbers of
   employers with more than ten hires within an office are Field 3,
   Lake 2 and Pond 2.

## Separate diagnostics

Changing only the wording on the first task of each industry gave **14/15**
for the explicit version and **0/15** for the natural version. Eight pairs
started with the explicit version and seven with the natural version.
For example, the repair question asking which garage generated the most
revenue overall failed. The alternate `Top 1 Garage by total Revenue`
returned Bay at $26,551. Some pairs also change the language. The other
105 calculation requests have no matched wording in this exam.

For **15/15** planned clarifications the correct option was offered.
The quick numerical preview matched the final headline and the report
passed against the independent key. Five cases selected a date column,
five chose between revenue streams, and five resolved a category value
shared across two columns. For example, Elite is both a club and a tier.
Selecting Tier produced $3,237 in revenue. This tests a single planned
reply to each of 15 deliberately ambiguous prompts. It does not measure
recovery on the 60 withheld calculation requests. Neither diagnostic
changes the 150-question score.

## Coverage

Each domain contributes four explicit calculations, four natural questions,
one ambiguity and one refusal. Each table contains 156 activities with
repeated entities. Money is in whole USD. The questions include 120 English
and 30 Russian first turns. The report locale is English.

| Industry | Unit of observation | Calculations | Controls |
|---|---|---:|---:|
| Agriculture | Harvest load | 4/8 | 2/2 |
| Automotive repair | Service job | 4/8 | 2/2 |
| Coworking | Room booking | 3/8 | 2/2 |
| Museums | Group visit | 4/8 | 2/2 |
| Recycling | Material load | 4/8 | 2/2 |
| Veterinary services | Pet visit | 4/8 | 2/2 |
| Bus transit | Trip | 4/8 | 2/2 |
| Legal services | Billing entry | 4/8 | 2/2 |
| Laundry | Order | 4/8 | 2/2 |
| Recruitment | Job opening | 3/8 | 2/2 |
| Fitness | Training session | 4/8 | 2/2 |
| Parking | Stay | 4/8 | 2/2 |
| Water supply | Meter reading | 4/8 | 2/2 |
| Equipment rentals | Rental | 4/8 | 2/2 |
| Fundraising | Donation | 4/8 | 2/2 |

Each skill had 15 questions. Pass counts were 8 for aggregation, 7 for
filtered metrics, 8 for conditional counts, 7 for distinct counts, 8 for
percentiles, 7 for shares, 7 for derived quantities and 6 for multi-step tasks.

## Protocol and reproducibility

This internal exercise uses synthetic data and independent arithmetic.
The author knew the service. No external reviewer or production endpoint
was involved. The [generator](../evaluation/business_exam_v3.py) and
reference answers were fixed before the first upload. The manifest hash
covers input hashes, wording, SQL, values, expected controls, alternate
questions and planned replies. Its SHA-256 is
`0921dcbc826dfa667488f3d34e88569e9402b060b2206a66a4c3607a4da064cd`.
The tested product revision was `4cbf6380cd7b6c9270b932137e7f6b728e1bdd61`.

SQLite reads the same CSV bytes as the web handlers. Percentiles use
linear interpolation at position (n − 1) × p / 100. A separate
[Python check](../tests/test_business_exam_v3.py) recomputes the 120
numerical keys and 15 continuations, including row counts, group labels,
winners and ratio components. For rankings the row count covers the
whole population. For conditional counts it covers matching rows.

The [runner](../evaluate_business_exam_v3.py) sends each first turn to
local Flask readiness and preview with a new client. It confirms the
proposed column mapping unchanged, including when readiness blocks.
It uses the earlier numerical rubric with absolute tolerance 1e-8,
group labels, row counts, displayed values, currency and percentage
classification and ratio components. It additionally requires visible
verification and a recorded check. The rubric cannot verify every physical
unit, row identity or underlying source assumption.

The first diagnostic client omitted the empty clarification form field
used by the landing page. That request never asked for choices. Its 15
reply probes are invalid. After fixing the client, the complete exam
was rerun on Python 3.11.9 and 3.12.10. All 150 primary records and all
15 alternate records matched the original records exactly on both
versions. The 15 corrected continuation records also matched across
versions. The stored file is the complete corrected 3.11.9 run.
No application code, question, reference or grading rule changed.

Preserve the [recorded baseline](../evaluation/business_exam_v3_first.json).
Future runs on this set measure regression. Use a fresh directory.

```bash
python evaluate_business_exam_v3.py --prepare outputs/exam-v3
python evaluate_business_exam_v3.py --json outputs/exam-v3/replay.json
python -m unittest discover -s tests -p 'test_business_exam_v3.py' -v
```

The runner writes the report before returning a nonzero status for a
wrong answer, an unverified response or an execution error in either
the primary run or diagnostics. With `--strict`, any non-pass returns 1.
Offline regression tests preserve the baseline without treating a green
test suite as a passing product score.
