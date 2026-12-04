# Forecasting many series: benchmark against strong simple methods

`src/panel_forecast.py` forecasts a panel of series (sales per store, demand
per product, load per meter) and answers the question a careful forecaster asks
first: does a learned model beat the simple methods that are notoriously hard
to beat? It is an evaluation engine (Python and `evaluate_panel_forecast.py`),
not yet a VibeDash workflow.

## Methods

| Method | What it does |
| --- | --- |
| `naive` | Last value |
| `seasonal_naive` | Value one season ago |
| `naive2` | Last value after removing a multiplicative seasonal pattern, when the M4 seasonality test (autocorrelation at the seasonal lag above its 90% limit, at least three seasons of history) finds one; the M4 reference method |
| `theta` | Simple exponential smoothing plus half the slope of the linear trend, on the seasonally adjusted series (Assimakopoulos & Nikolopoulos 2000; Hyndman & Billah 2003); M3 winner and M4 benchmark |
| `global_gbm` | One gradient-boosted tree model (scikit-learn `HistGradientBoostingRegressor`, absolute-error loss) trained on windows of *all* series and predicting every step of the horizon directly |

The global model sees, for each forecast origin, the last `window` values
divided by their mean absolute value (so a store selling 10 units and one
selling 10,000 share one model), the recent level, mean and spread, the log of
the level, the step ahead, the most recent value at the same position in the
season as the target, and the mean of up to four such values. Missing lags
(short series) stay missing; the trees handle them.

## Leakage rules

* Every feature of an origin uses only values at or before that origin (a test
  changes all later values and checks the features are identical).
* Training windows are taken only from history: every training target is at or
  before the last observed value of its series. Test values are never passed
  to the model (a test multiplies them by three and checks the fitted model is
  unchanged).
* Boosting stops on the most recent training targets (the last horizon before
  the cutoff), not on a random split, which would score windows overlapping the
  training windows in time.
* Rolling-origin backtests (`backtest_panel`) refit everything at each origin
  from the history before it.

## Is the model really better?

Accuracy uses the M4 measures: MASE (errors divided by the in-sample error of
the seasonal naive method at the scoring period), sMAPE, and OWA relative to
`naive2`. The global model is compared with the best simple method and with
the reference, per series, with two summaries:

* **typical ratio**: geometric mean of model MASE / simple MASE, "better on most
  series?";
* **average ratio**: mean model MASE / mean simple MASE, the competition score,
  "better once large misses count in full?".

Each has a 95% percentile bootstrap interval over series. The verdict is
`better` (or `worse`) only when both intervals are below (above) 1; `mixed`
when they point opposite ways; otherwise `no_reliable_difference`. A sign test
of how many series improved is reported alongside. In a rolling-origin
backtest each series' MASE is averaged over the windows first, so windows of
one series are not counted as independent evidence.

## Results on public data

The baselines reproduce the published M4 benchmark scores (Makridakis et al.
2020) to the third decimal, which validates the data handling and the
measures: Naive2 sMAPE / MASE 9.161 / 2.777 (weekly), 3.045 / 3.278 (daily),
18.383 / 2.395 (hourly); seasonal naive hourly 13.912 / 1.193; Theta 2.637
(weekly MASE), 3.262 (daily MASE), 18.139 / 2.455 (hourly; published 18.138 /
2.455). Theta's weekly sMAPE is 9.062 against the published 9.093 (the
published version also optimizes the initial level).

| Data | Series | Horizon | Best simple method (MASE) | Global model (MASE) | OWA | Verdict vs best simple |
| --- | --- | --- | --- | --- | --- | --- |
| M4 Weekly | 359 | 13 | Theta 2.637 | 2.322 | 0.824 | better: typical ratio 0.89 [0.84, 0.94], average 0.88 [0.83, 0.94] |
| M4 Hourly | 414 | 48 | Seasonal naive 1.193 | 1.076 | 0.560 | better: typical 0.89 [0.85, 0.94], average 0.90 [0.85, 0.95] |
| M4 Daily | 4,227 | 14 | Theta 3.262 | 3.278 | 1.010 | no reliable difference: better on 60% of series (typical 0.97 [0.96, 0.98]) but not on average (1.005 [0.99, 1.02]) |
| Walmart stores, weekly sales | 45 | 13 | Seasonal naive (52 weeks) 0.966 | 0.783 | 0.437 vs naive | better: typical 0.81 [0.74, 0.88]; best in all 3 rolling windows |
| Walmart stores, weekly sales | 45 | 8 | Seasonal naive 0.875 | 0.722 | 0.556 vs naive | better: typical 0.82 [0.73, 0.92]; 62% of stores improved |

M4 settings follow the competition: scoring period 1 for weekly and daily, 24
for hourly; the global model is offered seasons of 52, 7 and 24. Walmart uses
three rolling windows at the end of the 143 weeks and season 52. Five model
seeds change M4 Weekly OWA between 0.816 and 0.836 and Hourly between 0.557
and 0.568.

What the results say: one model trained on all series beats the strongest
simple method where series share structure the model can learn (weekly retail
and M4 weekly, hourly cycles). On M4 Daily, which is close to random walks, it
does not, and the engine says so instead of reporting the 60% of series it
wins. The model is not tuned per dataset; published top M4 entries (ensembles
and hybrid neural models) are more accurate on hourly data.

## Synthetic ground truth

`src/panel_forecast_quality.py` (`evaluate_panel_forecasts`), 100 seeds each:

* 60 random walks of 200 days: the global model is called better than the best
  simple method in 0% of runs (it has the lower average error in 9%: a
  comparison of averages without intervals would report those as wins);
* 150 new series with 18 days of history and one shared weekly shape, sizes
  from 1 to over 10,000 (cold start: alone, no series is long enough for its
  season to be estimated): the global model is called better in 100%.

## Reproduce

```bash
python evaluate_panel_forecast.py --m4-train Weekly-train.csv --m4-test Weekly-test.csv \
    --horizon 13 --period 1 --model-period 52
python evaluate_panel_forecast.py --csv Walmart.csv --series Store --time Date --dayfirst \
    --target Weekly_Sales --horizon 13 --period 52 --origins 3 --reference naive
```

M4 files: `Dataset/Train` and `Dataset/Test` of github.com/Mcompetitions/M4-methods.

## Not implemented

Prediction intervals and probabilistic scores; calendar and holiday features
from dates; external drivers (price, promotion); hierarchical reconciliation
(store totals equal the sum of products); intermittent-demand methods (many
zeros); per-dataset tuning; a VibeDash workflow for uploading a panel.
