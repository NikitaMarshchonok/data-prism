# Blind exam: data the product had not seen

The 42 datasets of [REAL_DATA_EVALUATION.md](REAL_DATA_EVALUATION.md) are the development set: their
failures were studied and fixed, so their score says little about data the product has not seen. A
score that is improved again and again on the same questions stops measuring anything. This exam is
the held-out set.

## Rules

1. The questions and the expected answers were written on 2026-12-12, before any of these files went
   through the product (`vibedash/holdout_cases.py`).
2. The expected answer is the one in the datasets' documentation and the textbook analyses of them,
   and it is scored, not only the routing: a confident answer with the wrong verdict ("no difference"
   where there is one, a link in the wrong direction) is **wrong**.
3. The first run is recorded as it came out.
4. A fix is made only for a cause that is general (it would break other tables the same way) and is
   tested on small tables of its own (`tests/test_blind_exam.py`), never for one exam question.
5. Once used for fixes, the exam is spent: its second score is reported but no longer counts as blind.
   The next exam is a new set of datasets.

## The set

24 of R's teaching datasets, as published by the Rdatasets project: the first column is `rownames`, as
people export them from R, and time series come as a decimal `time` column (1920.083 = February 1920).
29 questions, 3 in Russian:

| Kind | Questions | Examples (expected answer) |
|---|---|---|
| Group differences | 11 | tooth growth by supplement (no reliable difference, p = 0.06), sleep by drug (differs: the same 10 people took both), car price by origin (no difference), salary by sex and by rank (differs) |
| Links between measures | 9 | ozone and temperature, brain and body weight of mammals (heavy tails), iris sepal width and length over all species (no reliable link: Simpson's paradox), drivers killed after the seat-belt law |
| Over time | 4 | Nile flow (falls after 1898), Lake Huron level (falls), Nottingham temperature and US accidental deaths (seasonal cycle) |
| Prediction and forecasts | 5 | diabetes (Pima), credit default, iris species, deaths next 12 months, Texas housing sales for each city |

## Results

| | First run (blind) | After the fixes |
|---|---|---|
| Correct | **20 of 29** (69%) | 26 of 29 (90%) |
| Honest misses (no answer, and it says why) | 7 | 1 |
| Wrong | **2** | 2 |
| Development set (42 datasets, 40 questions) | 35 / 4 / 1 | 36 / 4 / 0 |

The blind number is the first column. The second shows the fixes work on the questions that found
them, which is expected and proves less.

## What the exam found

| Found on | Cause | Fix |
|---|---|---|
| credit default (Russian question) | **Crash**: the yes/no column `student` was taken for a repeating unit (its name is an entity word), so the model was validated with whole units held out and only 2 units: "n_splits=5 greater than the number of groups: 2" | A yes/no column named like an entity (Yes/No, True/False, 0/1) is a flag, not a unit; a split that holds out whole units needs at least 5 units, otherwise rows are treated as independent, with the reason |
| Nottingham temperature, US accidental deaths (3 questions) | R time series exported to CSV: `time` = 1920.083 was read as a number, so the table had no time axis | A column named time / year / period whose values are years with fractions of whole months or quarters is read as dates; ordinary decimals are left alone |
| professors' salaries (2 questions) | `rank` (Prof, AssocProf, AsstProf) was read as a position in a list, so the rows were treated as repeating 3 units and every test was withheld | A column named rank / index is an identifier only when it holds numbers |
| heights and weights of women | Heights 58, 59, ..., 72 were read as row numbers | Consecutive whole numbers are row numbers only when they start at 0 or 1, or run 50 or more |
| exoplanets (development set) | **Heavy tails**: orbital periods span seven orders of magnitude, the means hide a large difference between discovery methods | A positive measure with skew above 2 whose logarithm is nearly symmetric, with about the same spread of logs in every group (largest / smallest SD at most 1.5), is compared on the log scale (typical, geometric-mean values); the report says so. The equal-spread rule matters: with uneven spread, equal means give unequal typical values, and the log test would raise false alarms about the means (51% in the step-22 gate before the rule, within the 8% limit after) |

The log scale, checked on 2,000 simulated pairs of samples (log-normal, 40 and 60 rows): false alarms
4.8% (nominal 5%); power to find a difference of one log unit 65% (30% with the means).

## Still wrong or missed (not fixed)

Step 32 (2026-12-17) changed two of these: women is now answered as a link (the lockstep rule needs the
correlation above 0.99 with 95% confidence, and 15 rows give 0.986); Lake Huron keeps "no clear trend"
but says the level ended lower and why that is not called a trend.  See
[CHANGE_EFFECT.md](CHANGE_EFFECT.md).  The text below is the state after step 27.

* **Lake Huron (wrong).** The level fell by about 2 feet over 1875-1972; a linear trend with AR(2)
  errors (the textbook model) finds it, our trend test (Mann-Kendall with the Hamed-Rao correction for
  autocorrelation) says "no clear trend". The test is cautious on slowly wandering series on purpose,
  to keep false trends rare; a series this persistent with 98 points sits at the edge.
* **Women (wrong).** Average weight for each height rises in near lockstep (r = 0.9955), above the
  0.995 at which two columns are treated as one quantity recorded twice. A smooth table of averages
  looks like a formula. Fixing it would mean guessing which tables are averages.
* **Seat-belt law (honest miss).** "Did deaths drop after the law?" with a 0/1 `law` column and no date
  is routed to "latest change" and answered with an overview. A before/after flag without dates is not
  yet read as a change.

## How to run

```bash
python evaluate_real_data.py --holdout --json exam.json
```
