# Business exam v4 · 200 first turns in 20 industries

**101/200 passed (50.5%) after auditing the reference key.** The sealed
first run scored 100/200. The one discrepancy was in the reference row
count. The product returned 61 numerical answers, all verified against
the corrected key. It asked for clarification on the other 99 answerable
questions. This falls well short of the previous exam's 90% target.

| Request | Passed | Asked instead | Total |
|---|---:|---:|---:|
| Named fields and explicit operations | 58 | 22 | 80 |
| Natural questions | 3 | 77 | 80 |
| Ambiguity requiring clarification | 20 | 0 | 20 |
| Invalid calculation requiring a stop | 20 | 0 | 20 |

Controls account for 40 passes. Numerical coverage is **61/160 (38.1%)**.
A useful clarification can still be a first-turn miss. No follow-up is
credited and there is no estimate here of eventual resolution.

## Interpretation

* **Language is a bottleneck.** Of 77 natural misses, 28 had
  `unclear_task` and 26 had `count_scope`. The remaining 23 concerned
  metrics, filters, grain or calculation scope. These are routing codes,
  not definitive root causes.
* **Nearby questions require different calculations.** For towing,
  20 trucks had at least two jobs above $300 each, 25 billed over $600
  in total and 14 averaged over $300 per job. All three were withheld.
  In floristry, the same 27 repeat customers mean 50% of 54 observed
  customers or 69.23% of 39 buyers. Neither question received a number.
  The July signup to August purchase question did pass at 25/43 (58.14%).
* **Limitations extend beyond vocabulary.** The service got 0/5 unit
  cost questions, 0/5 per-entity rates and 0/5 per-entity means. It
  handled 3/5 month-to-month conversions and 3/5 entry-segment questions.
  Small related groups are diagnostic examples, not reliable industry rankings.

## Separate wording diagnostic

After scoring, take the first natural question in each industry and name
the columns and operation explicitly in the same language. Keep the CSV
and answer key fixed. **0/20 original prompts passed, then 18/20 explicit
ones passed.** [All 20 pairs and observations](../evaluation/business_exam_v4_wording.json)
are excluded from the 200-question score. These are mostly simple tasks.
This post-exam comparison does not predict recovery across all 99 misses.

For example, "How many words were in the largest assignment for each
team?" was withheld. "Maximum Words by Team" returned Lima 255, Red 248
and Blue 246. The two remaining misses concerned distinct IDs in August
for Russian prompts about listeners and flower buyers.

## Reference audit

The [original observations](../evaluation/business_exam_v4_first.json)
are unchanged. Both Python 3.11.9 and 3.12.10 produced identical observations
and scores. The original SQL summed only qualifying amounts but counted
the entire event table as used. The independent Python calculation initially
used the same scope convention. Reviewing the recorded filter exposed that
mistake. The corrected key counts only rows of the requested event type
for all three filtered totals.

| Case | Original rows | Corrected rows | Effect |
|---|---:|---:|---|
| music_streaming_08 | 189 | 120 | 29 listeners was correct |
| real_estate_08 | 196 | 128 | Still withheld |
| clinical_research_08 | 168 | 99 | Still withheld |

The original and corrected keys have separate locks. Only three SQL strings
and their expected row counts changed. Tests compare all questions, input
bytes, values, groups, units and ratio parts across both versions. Neither
the product nor the grading logic changed. The raw runs exited 1 on the
scope discrepancy. The corrected audit passes the default safety check
and fails strict completeness.

## Design and limits

There are 20 seeded CSVs. Each industry contributes four direct questions,
four natural questions and two controls, with eight prompts in English
and two in Russian. The prompts, data and SQL were locked before the first
request. The four schema families cover production flows, capacity and
revenue, billed services, and event histories. Money is in USD. One service
row represents one bill. Capacity rates weight each available unit equally.
Each event history has one entry per entity. Later actions can change
segment. Conversion uses the entry segment and all rows of eligible IDs
as supporting history. Returning the same product requires a strictly later
date. The fixtures include returns for items absent from the purchase log.

This is an internal synthetic holdout. The normalized questions, industry
keys and files are distinct from exams v1–v3. Related tasks share patterns.
The test measures the local Flask handlers with the proposed column roles
confirmed unchanged, one new client per case. It does not exercise a live
deployment, browser interaction or a representative sample of customers.
The product snapshot included local stage 18 changes on top of
`2962656`. Use `product_files` in the original JSON to identify that
snapshot. A checkout of that commit alone omits the audience work.

The [runner](../evaluate_business_exam_v4.py) reuses the v3 rubric. A pass
requires matching groups, input row count, units, values, ratio parts when
specified, visible headline, verification flag and notice. Controls require
the expected action and reason at readiness and preview with no answer.
[Tests](../tests/test_business_exam_v4.py) recompute all 160 numerical
references directly from the exported CSV rows without SQL.

## Reproduce

Run from the repository root with project dependencies installed.

```bash
workdir="$(mktemp -d)"
python evaluate_business_exam_v4.py --prepare "$workdir/inputs"
python evaluate_business_exam_v4.py --rescore-first
python evaluate_business_exam_v4.py --json "$workdir/run.json"
python -m unittest discover -s tests -p 'test_business_exam_v4.py'
```

The default exit status flags wrong or unverified answers, execution
errors and changes to product sources during a run. Add `--strict` to
require every question to pass. Output paths must be new.

Next, test natural wording against the same operation expressed with
column names. Start with object counts, implicit aggregation and category
aliases. Preserve explicit filters, per-event vs per-entity scope, and
the 40 controls. Use a fresh holdout for the next generalization claim.
