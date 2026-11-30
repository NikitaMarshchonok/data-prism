import unittest

import numpy as np
import pandas as pd

from src.column_semantics import profile_dataframe_columns
from src.repeated_entities import detect_entity_column, entity_labels


def _detect(frame, context=None, min_entities=10):
    return detect_entity_column(frame, profile_dataframe_columns(frame), context, min_entities=min_entities)


def _players(rng, players=30, rows=10, clubs=None):
    player = np.repeat(np.arange(players), rows)
    frame = pd.DataFrame({
        "Player": [f"P{index}" for index in player],
        "Team": np.array(["Red", "Blue"])[player % 2],
        "Goals": rng.poisson(1.0, len(player)),
        "Rating": rng.normal(6.5, 0.8, len(player)),
    })
    if clubs:
        frame["Club"] = [f"C{index % clubs}" for index in player]
    return frame


class EntityDetectionTests(unittest.TestCase):
    def test_a_column_named_like_an_entity_is_found_and_segments_are_not(self):
        design = _detect(_players(np.random.default_rng(1)))
        self.assertEqual(design["entity_column"], "Player")
        self.assertEqual(design["reason"], "named")
        self.assertEqual(design["entity_count"], 30)
        self.assertEqual(design["median_rows_per_entity"], 10)

    def test_identifier_columns_win_over_other_repeating_labels(self):
        rng = np.random.default_rng(2)
        frame = pd.DataFrame({
            "customer_id": np.repeat(np.arange(40), 5),
            "City": [f"City {index % 25}" for index in range(200)],
            "Spend": rng.gamma(2.0, 30.0, 200),
        })
        design = _detect(frame)
        self.assertEqual(design["entity_column"], "customer_id")
        self.assertEqual(design["reason"], "identifier")
        self.assertIn("City", design["other_repeating_columns"])

    def test_nested_entities_are_clustered_at_the_coarser_level(self):
        design = _detect(_players(np.random.default_rng(3), players=60, rows=5, clubs=20))
        self.assertEqual(design["entity_column"], "Club")
        self.assertEqual(design["nested_from"], "Player")
        self.assertEqual(design["entity_count"], 20)

    def test_too_few_coarse_entities_keep_the_finer_level(self):
        design = _detect(_players(np.random.default_rng(4), players=60, rows=5, clubs=4))
        self.assertEqual(design["entity_column"], "Player")

    def test_tables_without_repeats_have_no_entity(self):
        rng = np.random.default_rng(5)
        frame = pd.DataFrame({
            "order_id": np.arange(300),
            "Region": rng.choice(["N", "S", "E", "W"], 300),
            "Revenue": rng.normal(100, 10, 300),
        })
        self.assertIsNone(_detect(frame))

    def test_numeric_entity_codes_are_recognised_by_name_only(self):
        rng = np.random.default_rng(6)
        frame = pd.DataFrame({
            "Patient": np.repeat(np.arange(1, 31), 6),
            "Dose": np.repeat(rng.choice([10, 20], 30), 6),
            "Temperature": rng.normal(37, 0.4, 180),
        })
        self.assertEqual(_detect(frame)["entity_column"], "Patient")

    def test_plural_and_russian_names(self):
        rng = np.random.default_rng(7)
        for name in ("Players", "Игрок", "store_name"):
            frame = pd.DataFrame({name: np.repeat([f"x{i}" for i in range(8)], 5), "v": rng.normal(size=40)})
            self.assertEqual(_detect(frame)["entity_column"], name)

    def test_attributes_and_measures_of_an_entity_are_not_entities(self):
        rng = np.random.default_rng(9)
        frame = pd.DataFrame({
            "Date": pd.date_range("2025-01-01", periods=120),
            "CustomerCount": rng.integers(50, 80, 120),
            "Customer type": rng.choice(["new", "returning"], 120),
            "Revenue": rng.normal(100, 10, 120),
        })
        self.assertIsNone(_detect(frame))

    def test_requested_entity_overrides_detection(self):
        frame = _players(np.random.default_rng(8), players=60, rows=5, clubs=20)
        design = _detect(frame, {"entity_column": "Player"})
        self.assertEqual(design["entity_column"], "Player")
        self.assertEqual(design["reason"], "requested")

    def test_rows_without_an_entity_get_their_own_label(self):
        frame = pd.DataFrame({"Player": ["a", "a", None, "b", "b", None], "v": range(6)})
        design = _detect(frame)
        labels = entity_labels(frame, design)
        self.assertEqual(design["rows_without_entity"], 2)
        self.assertEqual(labels.nunique(), 4)


if __name__ == "__main__":
    unittest.main()
