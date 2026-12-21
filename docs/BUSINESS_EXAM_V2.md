# Business exam v2 · 100 new questions

**30 of 80 numerical requests passed end to end (37.5%).** All 20 controls
passed, giving **50/100 overall**. The service withheld 48 calculations.
Two delivered results had the right figures but the wrong unit classification.
Neither run had a crash or a response scored as unverified.

## What a user experienced

| Request | Correct | Asked for clarification | Stopped | Wrong unit |
|---|---:|---:|---:|---:|
| Direct calculation | 28/40 | 4 | 6 | 2 |
| Natural business question | 2/40 | 38 | 0 | 0 |
| Expected clarification | 10/10 | 10 | 0 | 0 |
| Expected refusal | 10/10 | 0 | 10 | 0 |

The last two rows count the requested action as correct. The first two
rows require a number. The two styles cover different questions, so the
gap includes differences in complexity as well as wording. The only
natural questions that passed explicitly named Score and Subject, or Cost
and phase. Of the 38 natural misses, 14 received an unclear-task prompt
and nine asked what to count.

| Industry | Rows | Direct | Natural | Calculations | Controls |
|---|---:|---:|---:|---:|---:|
| Hotels | 147 | 1/4 | 0/4 | 1/8 | 2/2 |
| Telecommunications | 192 | 4/4 | 0/4 | 4/8 | 2/2 |
| Electricity generation | 183 | 3/4 | 0/4 | 3/8 | 2/2 |
| Education | 174 | 3/4 | 1/4 | 4/8 | 2/2 |
| Insurance | 168 | 2/4 | 0/4 | 2/8 | 2/2 |
| Aviation | 181 | 3/4 | 0/4 | 3/8 | 2/2 |
| Publishing | 158 | 3/4 | 0/4 | 3/8 | 2/2 |
| Construction | 140 | 2/4 | 1/4 | 3/8 | 2/2 |
| Restaurants | 253 | 4/4 | 0/4 | 4/8 | 2/2 |
| Cinema | 171 | 3/4 | 0/4 | 3/8 | 2/2 |

Each skill had ten tasks. Correct counts were 6 for aggregates, 5 for
filtered values, 3 for conditional counts, 5 for distinct counts, 4 for
percentiles, 4 for shares, 0 for derived measures and 3 for multi-step tasks.
The derived-measure category includes a paid-claims calculation that
returned the expected value of 219,035 from 104 claims after excluding ten
retries. Payout was typed as a generic number. The three medians for
Reserve had the same issue. Both remain failures under the frozen rubric.

## Follow-up diagnostics outside the score

1. **Field roles and units.** Replaying the 12 failed direct requests in
   preview with corrected metadata produced matching figures for all 12.
   Nights, TargetKWh and PassMark needed numeric roles. Commission,
   Reserve, Payout and Budget needed currency units. Boarded, Printed and
   Sold needed count units. The initial readiness responses still stand.
   This experiment changed the confirmed proposal in a local HTTP request.
   It does not demonstrate that every correction is reachable from the UI.
2. **Wording.** A separate, deliberately selected miss from each sector
   was restated with explicit field names and operations. Eight of ten
   passed with the same data and references. For example, the guest question
   in hotels_04 became `Count distinct GuestID where Hotel = Dune` and
   returned 35. The publishing question still had a currency mismatch.
   The education question still required a rule for missing grades before
   comparing Score to PassMark. These selected examples do not estimate a
   general recovery rate.

The next experiment should pair multiple phrasings of the same request
on fresh tables, with one fixed definition of the intended calculation.
Measure automatic field selection separately from preview after review.
Prioritize showing the proposed metric, date axis, filters and grouping
before calculation, and asking a focused question when any is ambiguous.

## Protocol and scope

The baseline uses product revision `e00f8ab77f77bcb3b9c174de376f4716a581312b`.
The author knew the product. This is an internal held-out exercise with
independent arithmetic references and synthetic inputs. It has no external
grader or real customer traffic. The earlier [60-case exam](BUSINESS_EXAM.md)
had already informed development. Its replay and this first observation
measure different populations. Future runs on v2 are regression tests.

The [generator](../evaluation/business_exam_v2.py) creates ten CSVs with
1,767 rows, 80 English questions and 20 Russian questions. All money is USD.
Unless explicitly asked to deduplicate, each record counts. The cinema
table deliberately repeats one screening with conflicting ticket revenue.
The tests compare numerical values from SQLite on the CSV bytes with a
separate Python calculation for every numerical question. Percentiles use
linear interpolation at position (n − 1) × p / 100. The input hashes,
wording, categories, expected actions, queries and results were fixed
before uploading any table. The manifest SHA-256 is
`6755d3d06df8ff7ccaaa4f7f3b5ce156bcba0c2e1097ee242654512c9ce7111a`.

The [runner](../evaluate_business_exam_v2.py) reuses the v1 web harness
and scorer. Each case starts with a new local Flask test client, submits
the CSV to readiness, accepts the proposed schema unchanged and requests a
preview even when readiness blocks. A calculation must have a visible
headline, matching labels, values within 1e-8 absolute tolerance, contributing
row count, currency and percentage scale where applicable and, for percentages,
the expected numerator and denominator. The check cannot prove the identities
of the selected rows or every physical unit. Each control requires the exact
action and reason at both stages. No production service was contacted.

Python 3.11.9 and 3.12.10 returned identical case records. Preserve the
[first observation](../evaluation/business_exam_v2_first.json). Use new paths
for another run.

```bash
python evaluate_business_exam_v2.py --prepare outputs/exam-v2
python evaluate_business_exam_v2.py --strict --json outputs/exam-v2/replay.json
python -m unittest discover -s tests -p 'test_business_exam_v2.py' -v
```

Strict mode returns 1 for any non-passing case. The default returns 1 for
wrong results, unverified responses and execution errors. Both return 1
for this baseline. The offline tests enforce reproducibility and preserve
the original score without requiring the product to pass every new question.
