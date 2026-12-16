# Prediction per row: choosing and checking a model

When a question asks which rows will have an outcome ("which clients will
default?", "predict current from voltage"), the [task router](TASK_ROUTER.md)
sends it to `vibedash/prediction_task.py`, which calls
`src/model_selection.py`. The older `src/ml_predictor.py` (two model families
on a random split) is kept for the existing Python callers.

The choice of algorithm matters less than four decisions a careful data
scientist makes first. Each is made on the training rows only; a final
holdout is used once, for the reported numbers.

## 1. How to validate

The split copies how the model will be used. The [data profile](DATA_PROFILE.md)
tells which case applies:

| Scheme | When | Holdout | Cross-validation |
| --- | --- | --- | --- |
| `time` | the table has calendar dates | the latest ~20% of rows (rows with the same date stay together) | expanding window: train on everything before a date, test on the next block |
| `group` | a column repeats (customer, patient, store) | about 20% of the units, all their rows | group folds: a unit's rows are never on both sides |
| `random` | otherwise | 20% of rows at random | (stratified) K-fold |

Over time the baseline is the mean (or class shares) of the latest 10% of
training rows, not of all history: under a trend, beating the long-run mean
is no achievement. The time and group columns are not features.

## 2. How complex a model: the ladder

A baseline, a linear model (logistic or ridge regression) and gradient-boosted
trees are scored on the same folds (log loss for classes, mean absolute error
for numbers). The next rung is taken only if its mean paired fold gain is
larger than the gain's standard error (the one-standard-error rule): a
complex model has to beat the simpler one by more than the noise between
folds. No class weights are used: they bend probabilities, and costs act at
the threshold instead.

## 3. Can the probabilities be trusted (yes/no targets)

Out-of-fold probabilities of the training rows show whether "70%" means 70%.
A calibration map (Platt scaling below 1,000 rows, isotonic regression above)
is learned from half of them and kept only if it lowers the Brier score on
the other half. The holdout reports the calibration error (ECE) before and
after.

## 4. Where to act (yes/no targets)

With the cost of a false alarm and of a miss, the threshold is the one with
the lowest average cost on the out-of-fold probabilities; with calibrated
probabilities theory puts it at `cost_fp / (cost_fp + cost_fn)` (1/11 when a
miss costs ten false alarms). The question can give the costs ("a missed
default costs 10 times a false alarm", "пропуск в 5 раз дороже"). The holdout
reports the cost per row at the chosen threshold, at 0.5, and of acting on
nobody or on everybody. Without costs the threshold is 0.5 and the report
asks for them.

## Is the model real?

On the holdout the chosen model is compared with the baseline, and a
permutation test asks how often shuffled outcomes score as well. Over time
the outcomes are shifted in a circle instead of shuffled, which keeps their
autocorrelation: two unrelated trends look related under a free shuffle
(spurious regression). The model is reported as predictive only when the
ladder left the baseline, it beats the baseline on the holdout and the test
gives p ≤ 0.05.

## How precise is the score?

The plain answer says "a model predicts X better than a simple guess: about N% smaller errors".
Until step 31 N came from one holdout of 20% of the rows.  Loading the same tables from a
database (step 30) changed only the order of the rows, and N moved by up to 17 points; a study
of 8 real tables, each shuffled 20 times, measured how much:

| Table (rows) | One holdout: N from shuffle to shuffle (SD) | Mean of 10 holdouts (SD) |
|---|---|---|
| heart (303) | 0.114 (19% to 66% in 30 shuffles) | 0.033 |
| pima (200) | 0.158 | 0.030 |
| iris (150) | 0.169 | 0.031 |
| titanic (891) | 0.066 | 0.022 |
| credit (1 000) | 0.044 (and once in 30 shuffles not "better" at all) | 0.023 |
| insurance (1 338) | 0.021 | 0.007 |

Now the whole procedure (split, ladder by cross-validation, fit, score) is repeated on 10
holdouts of other rows for tables up to 5 000 rows, 5 up to 50 000, and once above (where one
holdout is large enough).  The reported N is the mean, and its range is the **Nadeau-Bengio
corrected t interval**: the holdouts share rows, so their scores are not independent and the
plain standard error is too small; the variance is inflated by test/train rows,
`s² · (1/k + n_test/n_train)` (Nadeau & Bengio, 2003, "Inference for the Generalization Error").
A time split cannot be repeated (the holdout must be the latest rows): there the range is a
bootstrap of the one holdout in blocks of neighbouring rows; a group split resamples whole units.

Is the range honest?  For each table the "stable" value was taken as the mean over all 200
holdouts, and each shuffle's range was checked for containing it: the corrected interval of 10
holdouts held it in 98.5% of shuffles (a 95% interval), narrower than the bootstrap range of one
holdout, which held it in only 90% (46% on iris, where nearly perfect predictions make a single
holdout's range too narrow).

The plain level now says "about 46% smaller errors … with other such rows the gain is likely
between 31% and 61%"; the expert level adds the method.  A gain whose range reaches zero is not
reported as reliable even when the first holdout's permutation test passed.

The first holdout still chooses and fits the model that is reported (calibration, threshold,
permutation test); the repeats only measure how good such a model is.  The number therefore
describes the procedure on data like this, not one fitted model, which is what a person deciding
whether to use a model needs.  Cost: 10 fits instead of one on small tables (heart: 6 s; telco,
7 043 rows and 5 repeats: 12 s; diamonds, 53 940 rows: one holdout, 9 s).

Checked again with `evaluate_sources.py` (the same 63 questions from a file and from PostgreSQL,
rows in another order): the same verdict 63 of 63 as before, the same headline in 57 instead of 54,
and the 6 numbers that still differ now differ by 1 to 10 points instead of 2 to 17 (iris 83% /
93%, the largest), with overlapping ranges.  The old exams are unchanged: development set 36 / 4
/ 0, blind exam 26 / 1 / 2, several files 10 / 10, trust traps 32 / 32, 30 / 30 and 12 + 2 safe.

## Synthetic ground truth

`src.model_selection_quality.evaluate_model_selection`, 20 seeds each:

| Scenario | Truth | Result |
| --- | --- | --- |
| 150 customers × 8 rows, outcome set by the customer, not by the features | no skill on new customers (AUC 0.5) | random split: claimed AUC 0.79, called predictive in 100% of runs; **group split: 0%** |
| Sales following a random walk, a drifting unrelated feature | no skill on the future | random split: claimed 18% lower error, predictive in 95%; **time split: 0%** |
| Linear outcome | linear model | linear chosen in 100% |
| Outcome with a threshold interaction | trees | boosting chosen in 100% |
| Pure noise | nothing | baseline in 90%, linear in 10%; called predictive in 0% |
| Risk rising with the cube of a feature (logistic model misspecified) | calibration helps | calibration used in 100%; holdout ECE 0.073 to 0.033 |
| Logistic risk, a miss costs 10 false alarms | the cost threshold helps | 48% lower cost per row than at 0.5; calibration correctly not used (95%) |

The first version of the time split compared the model with the mean of all
training rows and shuffled freely in the permutation test: on the
drifting-sales scenario it called unrelated data predictive in 15% of runs.
The recent-level baseline and circular shifts brought that to 0%.

## Where it appears

`generate_dashboard_data` runs it when the route is `predict` and the router
has a target (confirmed, or named in the question), and adds it under
`prediction`. The results page and the report show the ladder, the threshold
and the notes; the finding carries the checks (validation scheme, permutation
test, calibration, threshold, target confirmation).

## Not yet

* No tuning inside a rung (one setting per model); no feature engineering
  from dates or text.
* Over time the score has one holdout (the latest rows) and a bootstrap range, not repeats.
* Multi-class targets get the ladder and the holdout, not calibration or
  costs.
* The model is not saved for scoring new rows; the dashboard shows the
  evaluation only.
