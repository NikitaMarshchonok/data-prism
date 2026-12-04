import json
import unittest
import warnings
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import evaluate_panel_forecast
from src.panel_forecast import (
    GlobalSettings,
    _training_windows,
    _window_features,
    backtest_panel,
    compare_scores,
    evaluate_panel,
    is_seasonal,
    mase,
    mase_scale,
    naive2,
    seasonal_indices,
    seasonal_naive,
    smape,
    theta,
)
from src.panel_forecast_quality import _random_walks, _shared_week, evaluate_panel_forecasts


class BaselineTests(unittest.TestCase):
    def test_seasonal_pattern_is_found_only_when_present(self):
        rng = np.random.default_rng(0)
        shape = np.array([0.6, 0.8, 1.0, 1.1, 1.3, 1.5, 0.7])
        series = 100 * np.tile(shape, 12) * rng.lognormal(0, 0.05, 84)
        figure = seasonal_indices(series, 7)
        self.assertIsNotNone(figure)
        np.testing.assert_allclose(figure, shape / shape.mean(), atol=0.05)
        self.assertFalse(is_seasonal(rng.normal(100, 5, 84), 7))
        self.assertFalse(is_seasonal(series[:20], 7))  # under three seasons
        self.assertIsNone(seasonal_indices(np.r_[series[:-1], 0.0], 7))  # multiplicative needs positive values

    def test_naive2_reseasonalizes_and_seasonal_naive_repeats(self):
        shape = np.array([1.0, 2.0, 3.0, 2.0])
        series = 10 * np.tile(shape, 6)
        np.testing.assert_allclose(naive2(series, 4, 4), 10 * shape, rtol=1e-6)
        np.testing.assert_allclose(seasonal_naive(series, 6, 4), 10 * np.r_[shape, shape[:2]])
        np.testing.assert_allclose(seasonal_naive(series[:3], 2, 4), [30.0, 30.0])

    def test_theta_follows_half_the_trend(self):
        series = 50 + 2.0 * np.arange(60)
        forecast = theta(series, 5, 1)
        self.assertTrue(np.all(np.diff(forecast) > 0.9) and np.all(np.diff(forecast) < 1.1))  # slope / 2

    def test_accuracy_measures(self):
        self.assertAlmostEqual(smape(np.array([100.0, 100.0]), np.array([110.0, 90.0])), 100 * (20 / 210 + 20 / 190) / 2)
        self.assertEqual(smape(np.zeros(3), np.zeros(3)), 0.0)
        self.assertAlmostEqual(mase_scale(np.array([1.0, 3.0, 2.0, 6.0]), 1), (2 + 1 + 4) / 3)
        self.assertAlmostEqual(mase(np.array([4.0]), np.array([2.0]), 2.0), 1.0)
        self.assertIsNone(mase_scale(np.ones(10), 1))


class NoLeakageTests(unittest.TestCase):
    def test_features_use_only_the_past(self):
        settings = GlobalSettings(window=28, period=7)
        rng = np.random.default_rng(1)
        series = rng.lognormal(3, 0.3, 120)
        changed = series.copy()
        changed[81:] *= 50.0  # everything after the origin
        steps = np.arange(1, 15)
        before, scale = _window_features(series, 80, steps, settings)
        after, scale_after = _window_features(changed, 80, steps, settings)
        np.testing.assert_array_equal(before, after)
        self.assertEqual(scale, scale_after)

    def test_training_targets_end_at_the_cutoff(self):
        settings = GlobalSettings(window=14, period=7, max_rows=5_000)
        panel = [np.arange(1.0, 101.0), np.arange(1.0, 61.0)]
        features, targets, distance = _training_windows(panel, [79, 49], 7, settings, np.random.default_rng(0))
        self.assertTrue(np.all(distance >= 0))
        self.assertEqual(features.shape[0], targets.size)

    def test_test_values_never_reach_the_forecast(self):
        warnings.simplefilter("ignore")
        panel = _shared_week(np.random.default_rng(2), series=60, length=60)
        train = [values[:-14] for values in panel]
        test = [values[-14:] for values in panel]
        first = evaluate_panel(train, test, horizon=14, period=7, methods=("theta", "global_gbm"), reference="theta")
        second = evaluate_panel(train, [values * 3 for values in test], horizon=14, period=7, methods=("theta", "global_gbm"),
                                reference="theta")
        # Errors change with the test values, but the forecasts (hence the fitted model) do not.
        self.assertEqual(first["details"], second["details"])
        self.assertNotEqual(first["methods"]["global_gbm"]["mase"], second["methods"]["global_gbm"]["mase"])


class ComparisonTests(unittest.TestCase):
    def test_verdicts(self):
        rng = np.random.default_rng(3)
        reference = rng.lognormal(0, 0.5, 300)
        self.assertEqual(compare_scores(reference, reference)["verdict"], "no_reliable_difference")
        self.assertEqual(compare_scores(reference * 0.8, reference)["verdict"], "better")
        self.assertEqual(compare_scores(reference * 1.2, reference)["verdict"], "worse")
        # Better on most series, but a few large misses make the average worse.
        reference = rng.lognormal(0, 0.2, 1000)
        mixed = reference * 0.6
        mixed[:80] = reference[:80] * 8
        result = compare_scores(mixed, reference)
        self.assertLess(result["ratio"], 1)
        self.assertGreater(result["mean_ratio"], 1)
        self.assertEqual(result["verdict"], "mixed")
        self.assertIsNone(compare_scores([1, 2], [1, 2]))

    def test_backtest_reports_every_method_and_is_json(self):
        warnings.simplefilter("ignore")
        panel = _shared_week(np.random.default_rng(4), series=80, length=60)
        report = backtest_panel(panel, horizon=7, period=7, origins=2)
        self.assertEqual(set(report["methods"]), {"naive", "seasonal_naive", "naive2", "theta", "global_gbm"})
        self.assertEqual(len(report["per_origin"]), 2)
        self.assertIn(report["best_baseline"], report["comparisons"])
        json.dumps(report, allow_nan=False)
        with self.assertRaises(ValueError):
            backtest_panel([np.ones(10)] * 5, horizon=7, period=7, origins=3)


class CommandLineTests(unittest.TestCase):
    def test_long_table(self):
        warnings.simplefilter("ignore")
        panel = _random_walks(np.random.default_rng(5), series=30, length=80)
        rows = [{"store": f"s{index}", "day": day.strftime("%d-%m-%Y"), "sales": value}
                for index, values in enumerate(panel)
                for day, value in zip(pd.date_range("2024-01-01", periods=values.size), values)]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "panel.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            stream = StringIO()
            with redirect_stdout(stream):
                code = evaluate_panel_forecast.main(["--csv", str(path), "--series", "store", "--time", "day", "--target", "sales",
                                                     "--dayfirst", "--horizon", "7", "--period", "7", "--origins", "1"])
        self.assertEqual(code, 0)
        report = json.loads(stream.getvalue())
        self.assertEqual(report["series"], 30)
        self.assertNotIn("per_series_mase", report)


class QualityGateTests(unittest.TestCase):
    def test_quality_gate(self):
        warnings.simplefilter("ignore")
        report = evaluate_panel_forecasts(seeds=6)
        failed = [item for item in report["scenarios"] if not item["passed"]]
        self.assertEqual(failed, [], json.dumps(failed, indent=1))


if __name__ == "__main__":
    unittest.main()
