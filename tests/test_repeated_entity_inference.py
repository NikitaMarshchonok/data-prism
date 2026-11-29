import json
import unittest

import numpy as np
import pandas as pd

from vibedash.decision_brief import build_decision_brief
from vibedash.group_quality import evaluate_repeated_entities
from vibedash.plain_language import explain_statistics
from vibedash.statistical_engine import MIN_ENTITIES, StatisticalValidationEngine


def _players(rng, players=30, rows=20, icc=0.3, team_shift=0.0):
    player = np.repeat(np.arange(players), rows)
    team = rng.permutation(np.repeat(["Red", "Blue"], players // 2))[player]
    position = rng.choice(["DF", "MF", "FW"], players)[player]

    def measure(base, scale, shift=0.0):
        between = rng.normal(0, np.sqrt(icc), players)[player]
        within = rng.normal(0, np.sqrt(1 - icc), len(player))
        return base + scale * (between + within + shift * (team == "Red"))

    return pd.DataFrame({
        "Player": [f"P{index}" for index in player],
        "Team": team,
        "Position": position,
        "Minutes": measure(70, 10, team_shift),
        "Rating": measure(6.5, 0.8),
    })


class RepeatedEntityInferenceTests(unittest.TestCase):
    def test_tests_are_clustered_by_the_detected_entity(self):
        report = StatisticalValidationEngine(_players(np.random.default_rng(1))).analyze(max_results=50)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["design"]["entity_column"], "Player")
        self.assertEqual(report["design"]["entity_count"], 30)
        self.assertIn("Player", report["summary"])
        self.assertTrue(report["tests"])
        for test in report["tests"]:
            self.assertNotIn("Player", test["columns"])
            if test["estimates"].get("compared_per_entity"):
                # Team and position are both fixed per player: one row per player.
                self.assertIn("one row per Player", test["method"])
                self.assertLessEqual(test["estimates"]["entity_count"], 30)
            else:
                self.assertEqual(test["estimates"]["entity_count"], 30)
                self.assertTrue(any("CR2" in note for note in test["limitations"]))
        team = next(test for test in report["tests"] if test["columns"] == ["Minutes", "Team"])
        self.assertTrue(team["estimates"]["segment_fixed_within_entity"])
        self.assertEqual(team["estimates"]["group_a_entities"] + team["estimates"]["group_b_entities"], 30)
        json.dumps(report)

    def test_repeated_rows_no_longer_create_discoveries(self):
        clustered, naive = 0, 0
        for seed in range(40):
            frame = _players(np.random.default_rng(100 + seed), icc=0.5)
            clustered += StatisticalValidationEngine(frame).analyze(max_results=50)["significant_test_count"] > 0
            naive += StatisticalValidationEngine(frame.drop(columns="Player")).analyze(max_results=50)["significant_test_count"] > 0
        self.assertGreaterEqual(naive, 30)
        self.assertLessEqual(clustered, 6)

    def test_a_real_team_difference_is_still_found(self):
        frame = _players(np.random.default_rng(2), players=40, team_shift=1.5)
        report = StatisticalValidationEngine(frame).analyze(max_results=50)
        team = next(test for test in report["tests"] if test["columns"] == ["Minutes", "Team"])
        self.assertTrue(team["significant"])
        self.assertIn("Entity-clustered", team["method"])

    def test_too_few_entities_withhold_inference(self):
        frame = _players(np.random.default_rng(3), players=MIN_ENTITIES - 2)
        report = StatisticalValidationEngine(frame).analyze()
        self.assertEqual(report["status"], "inference_withheld")
        self.assertEqual(report["reason"], "too_few_entities")
        self.assertEqual(report["tests"], [])
        self.assertIn(f"only {MIN_ENTITIES - 2}", report["summary"])
        plain = explain_statistics(report)
        self.assertIn("“Player”", plain["headline"])
        brief = build_decision_brief({"statistical_validation": report}, {})
        self.assertTrue(any("more entities" in item["title"] for item in brief["priorities"]))

    def test_plain_explanation_mentions_the_entity(self):
        report = StatisticalValidationEngine(_players(np.random.default_rng(4))).analyze()
        self.assertIn("30 “Player” values", explain_statistics(report)["meaning"])

    def test_opposite_within_and_between_associations_are_flagged(self):
        rng = np.random.default_rng(5)
        players, rows = 30, 15
        player = np.repeat(np.arange(players), rows)
        level = rng.normal(0, 3, players)[player]
        practice = level + rng.normal(0, 1, len(player))
        errors = 2.0 * level - 1.5 * (practice - level) + rng.normal(0, 0.5, len(player))
        frame = pd.DataFrame({"Player": [f"P{i}" for i in player], "Practice": practice, "Errors": errors})
        test = StatisticalValidationEngine(frame).analyze()["tests"][0]
        self.assertLess(test["estimates"]["within_entity_r"], 0)
        self.assertGreater(test["estimates"]["between_entity_r"], 0)
        self.assertIn("other way", test["limitations"][0])

    def test_groups_with_too_few_entities_are_not_compared(self):
        rng = np.random.default_rng(6)
        frame = _players(rng)
        goalkeeper = frame["Player"].isin(["P0", "P1"])
        frame.loc[goalkeeper, "Position"] = "GK"
        report = StatisticalValidationEngine(frame).analyze(max_results=50)
        for test in report["tests"]:
            groups = [item["group"] for item in (test["estimates"].get("groups") or [])]
            self.assertNotIn("GK", groups)

    def test_independent_rows_keep_the_row_level_tests(self):
        rng = np.random.default_rng(7)
        frame = pd.DataFrame({
            "Region": rng.choice(["N", "S", "E"], 200),
            "Revenue": rng.normal(100, 10, 200),
            "Units": rng.normal(20, 3, 200),
        })
        report = StatisticalValidationEngine(frame).analyze()
        self.assertEqual(report["design"], {"unit": "row", "clustered": False})
        self.assertTrue(all("clustered" not in test["method"].lower() for test in report["tests"]))


class RepeatedEntityQualityGateTests(unittest.TestCase):
    def test_false_alarms_and_detection_meet_thresholds(self):
        report = evaluate_repeated_entities(seeds=200)
        failed = [item for item in report["scenarios"] if not item["passed"]]
        self.assertEqual(failed, [])
        for item in report["scenarios"]:
            if item["metric"] == "false_alarm":
                self.assertGreater(item["naive_rate"], 0.25, item["name"])


if __name__ == "__main__":
    unittest.main()
