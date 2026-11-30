"""Tests for hfin_ml next-day direction models."""

import unittest
from pathlib import Path

from hfin_ml import (
    FEATURE_NAMES,
    accuracy,
    build_dataset,
    confusion_counts,
    load_closes,
    load_closes_volumes,
    logistic_accuracy,
    majority_predictions,
    persistence_predictions,
    random_forest_accuracy,
    run,
    train_test_split_by_date,
    walk_forward,
    walk_forward_run,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

# Steady ~+1% a day: every next-day move is up.
STEADY_UP = [100 + i for i in range(30)]

# Alternating +10% / -10% days: tomorrow always reverses today.
ALTERNATING = [100.0]
for _ in range(29):
    ALTERNATING.append(
        ALTERNATING[-1] * 1.10 if len(ALTERNATING) % 2 == 1 else ALTERNATING[-1] * 0.90
    )

# Volumes rising 100 shares a day, aligned with STEADY_UP.
RISING_VOLUMES = [1000 + 100 * j for j in range(30)]

# Falls 1% a day for the first 25 closes, then rises 1% a day: the
# first samples' targets are all down, so the first walk-forward
# fold trains on a single class.
DOWN_THEN_UP = [100.0]
for _ in range(24):
    DOWN_THEN_UP.append(DOWN_THEN_UP[-1] * 0.99)
for _ in range(15):
    DOWN_THEN_UP.append(DOWN_THEN_UP[-1] * 1.01)


class TestBuildDataset(unittest.TestCase):
    def test_steady_up_features(self):
        features, targets = build_dataset(STEADY_UP)
        self.assertEqual(len(features), 9)
        self.assertEqual(targets, [1] * 9)
        self.assertEqual(len(features[0]), 5)
        # First sample (i=20): yesterday's return = 100/119,
        # 5/10/20-day means of the returns before it.
        self.assertAlmostEqual(features[0][0], 0.840336, places=4)
        self.assertAlmostEqual(features[0][1], 0.854826, places=4)
        self.assertAlmostEqual(features[0][2], 0.873913, places=4)
        self.assertAlmostEqual(features[0][3], 0.915787, places=4)
        # No volumes given: the volume feature is 0.0.
        self.assertEqual(features[0][4], 0.0)

    def test_volume_feature(self):
        features, _ = build_dataset(STEADY_UP, RISING_VOLUMES)
        # First sample (i=20): volume change from day 19 to day 20
        # is 100 / 2900.
        self.assertAlmostEqual(features[0][4], 3.448276, places=4)
        # Later sample (i=25): 100 / 3400.
        self.assertAlmostEqual(features[5][4], 2.941176, places=4)

    def test_zero_volume_day_does_not_crash(self):
        # The real CSV has a zero-volume day (2026-06-12); a zero
        # previous volume must not raise, it reads as no change.
        volumes = RISING_VOLUMES[:]
        volumes[19] = 0
        features, _ = build_dataset(STEADY_UP, volumes)
        self.assertEqual(features[0][4], 0.0)

    def test_alternating_targets(self):
        features, targets = build_dataset(ALTERNATING)
        self.assertEqual(len(features), 9)
        # Tomorrow always reverses today, so every target is the
        # opposite of yesterday's direction.
        self.assertEqual(targets, [1, 0, 1, 0, 1, 0, 1, 0, 1])

    def test_needs_enough_closes(self):
        # 21 closes give only 20 returns -- not enough for the
        # 20-day momentum feature, which needs i=20 to exist.
        with self.assertRaises(ValueError):
            build_dataset([100] * 21)

    def test_volumes_must_align(self):
        with self.assertRaises(ValueError):
            build_dataset(STEADY_UP, [1000] * 10)

    def test_no_lookahead(self):
        # Changing only the LAST close must change only the last
        # target -- earlier features/targets use earlier data only.
        base_features, base_targets = build_dataset(STEADY_UP)
        changed = STEADY_UP[:-1] + [50]
        new_features, new_targets = build_dataset(changed)
        self.assertEqual(new_features[:-1], base_features[:-1])
        self.assertEqual(new_targets[:-1], base_targets[:-1])
        self.assertNotEqual(new_targets[-1], base_targets[-1])

    def test_feature_names(self):
        self.assertEqual(len(FEATURE_NAMES), 5)
        self.assertIn("mean_return_20d_pct", FEATURE_NAMES)
        self.assertIn("volume_change_pct", FEATURE_NAMES)


class TestSplit(unittest.TestCase):
    def test_chronological_split(self):
        features, targets = build_dataset(STEADY_UP)
        x_train, y_train, x_test, y_test = train_test_split_by_date(
            features, targets, 0.25
        )
        self.assertEqual(len(y_train), 7)
        self.assertEqual(len(y_test), 2)
        # Order preserved: train first, test last, nothing shuffled.
        self.assertEqual(y_train + y_test, targets)
        self.assertEqual(x_train + x_test, features)

    def test_bad_fraction(self):
        features, targets = build_dataset(STEADY_UP)
        with self.assertRaises(ValueError):
            train_test_split_by_date(features, targets, 1.5)


class TestBaselines(unittest.TestCase):
    def test_persistence_wrong_on_reversal(self):
        # On the alternating series, "tomorrow = today" is always wrong.
        features, targets = build_dataset(ALTERNATING)
        self.assertAlmostEqual(
            accuracy(persistence_predictions(features), targets), 0.0
        )

    def test_persistence_right_on_trend(self):
        features, targets = build_dataset(STEADY_UP)
        self.assertAlmostEqual(
            accuracy(persistence_predictions(features), targets), 1.0
        )

    def test_majority_baseline(self):
        self.assertEqual(majority_predictions([1, 1, 0], 2), [1, 1])
        self.assertEqual(majority_predictions([0, 0, 0, 1], 3), [0, 0, 0])

    def test_accuracy_helper(self):
        self.assertAlmostEqual(accuracy([1, 0, 1], [1, 1, 1]), 2 / 3)
        with self.assertRaises(ValueError):
            accuracy([1, 0], [1])
        with self.assertRaises(ValueError):
            accuracy([], [])


class TestModels(unittest.TestCase):
    def test_logistic_learns_perfect_reversal(self):
        # Alternating series: the sign of yesterday's return perfectly
        # predicts tomorrow, so logistic regression should nail it.
        features, targets = build_dataset(ALTERNATING)
        x_train, y_train, x_test, y_test = train_test_split_by_date(
            features, targets, 0.25
        )
        self.assertAlmostEqual(logistic_accuracy(x_train, y_train, x_test, y_test), 1.0)

    def test_random_forest_learns_perfect_reversal(self):
        # Same pattern: a 200-tree forest should also nail it.
        features, targets = build_dataset(ALTERNATING)
        x_train, y_train, x_test, y_test = train_test_split_by_date(
            features, targets, 0.25
        )
        self.assertAlmostEqual(
            random_forest_accuracy(x_train, y_train, x_test, y_test), 1.0
        )


class TestConfusionCounts(unittest.TestCase):
    def test_counts(self):
        counts = confusion_counts([1, 0, 1, 1], [1, 1, 0, 1])
        self.assertEqual(counts, {"tp": 2, "fn": 1, "fp": 1, "tn": 0})

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            confusion_counts([1, 0], [1])
        with self.assertRaises(ValueError):
            confusion_counts([], [])


class TestWalkForward(unittest.TestCase):
    def test_folds_cover_test_samples(self):
        # STEADY_UP gives 9 samples, all up. initial 4, step 2:
        # folds train 4/6/8, test 2/2/1.
        features, targets = build_dataset(STEADY_UP)
        results = walk_forward(features, targets, initial_train=4, step=2)
        self.assertEqual(results["n_folds"], 3)
        self.assertEqual(results["n_test_total"], 5)
        self.assertEqual([fold["n_train"] for fold in results["folds"]], [4, 6, 8])
        self.assertEqual([fold["n_test"] for fold in results["folds"]], [2, 2, 1])
        self.assertEqual(results["n_up_total"], 5)
        self.assertEqual(results["logistic_missed_up"], 0)
        for key in ("logistic", "random_forest", "persistence", "majority"):
            self.assertGreaterEqual(results[key], 0.0)
            self.assertLessEqual(results[key], 1.0)
        # Steady up: every model and baseline predicts up every time.
        self.assertEqual(results["logistic"], 1.0)
        self.assertEqual(results["random_forest"], 1.0)

    def test_no_lookahead(self):
        # Flipping only the LAST target must not change the earlier
        # folds -- their training and test data are all before it.
        features, targets = build_dataset(STEADY_UP)
        first = walk_forward(features, targets, initial_train=4, step=2)
        changed_targets = targets[:-1] + [0]
        second = walk_forward(features, changed_targets, initial_train=4, step=2)
        self.assertEqual(first["folds"][0], second["folds"][0])
        self.assertEqual(first["folds"][1], second["folds"][1])
        self.assertNotEqual(first["folds"][2], second["folds"][2])

    def test_single_class_train_falls_back(self):
        # First 4 sample targets are all down, so fold 0 trains on a
        # single class -- it must fall back to predicting down, not
        # crash inside sklearn.
        features, targets = build_dataset(DOWN_THEN_UP)
        self.assertEqual(len(features), 19)
        self.assertEqual(targets[:4], [0, 0, 0, 0])
        results = walk_forward(features, targets, initial_train=4, step=3)
        self.assertEqual(results["n_folds"], 5)
        self.assertEqual(results["n_test_total"], 15)
        self.assertEqual(results["n_up_total"], 15)
        # Fold 0's test days are all up; the fallback predicts down.
        self.assertEqual(results["folds"][0]["logistic"], 0.0)
        self.assertEqual(results["folds"][0]["majority"], 0.0)
        for key in ("logistic", "random_forest", "persistence", "majority"):
            self.assertGreaterEqual(results[key], 0.0)
            self.assertLessEqual(results[key], 1.0)

    def test_bad_params(self):
        features, targets = build_dataset(STEADY_UP)
        with self.assertRaises(ValueError):
            walk_forward(features, targets, initial_train=0, step=2)
        with self.assertRaises(ValueError):
            walk_forward(features, targets, initial_train=4, step=0)
        with self.assertRaises(ValueError):
            walk_forward(features, targets, initial_train=9, step=2)
        with self.assertRaises(ValueError):
            walk_forward(features[:-1], targets, initial_train=4, step=2)


class TestRealDataset(unittest.TestCase):
    def test_real_csv_run(self):
        results = run(REPO_ROOT / "hfin_stock_data.csv")
        self.assertEqual(results["n_days"], 106)
        self.assertEqual(results["n_samples"], 85)
        self.assertEqual(results["n_train"], 68)
        self.assertEqual(results["n_test"], 17)
        self.assertEqual(results["n_features"], 5)
        for key in ("logistic", "random_forest", "persistence", "majority"):
            self.assertGreaterEqual(results[key], 0.0)
            self.assertLessEqual(results[key], 1.0)

    def test_walk_forward_real_csv(self):
        results = walk_forward_run(REPO_ROOT / "hfin_stock_data.csv")
        self.assertEqual(results["n_days"], 106)
        self.assertEqual(results["n_samples"], 85)
        self.assertEqual(results["n_folds"], 5)
        self.assertEqual(results["n_test_total"], 45)
        self.assertEqual(
            [fold["n_train"] for fold in results["folds"]],
            [40, 50, 60, 70, 80],
        )
        self.assertEqual(
            [fold["n_test"] for fold in results["folds"]],
            [10, 10, 10, 10, 5],
        )
        self.assertGreater(results["n_up_total"], 0)
        self.assertLess(results["n_up_total"], 45)
        self.assertLessEqual(results["logistic_missed_up"], results["n_up_total"])
        for key in ("logistic", "random_forest", "persistence", "majority"):
            self.assertGreaterEqual(results[key], 0.0)
            self.assertLessEqual(results[key], 1.0)

    def test_walk_forward_is_deterministic(self):
        first = walk_forward_run(REPO_ROOT / "hfin_stock_data.csv")
        second = walk_forward_run(REPO_ROOT / "hfin_stock_data.csv")
        self.assertEqual(first, second)

    def test_run_is_deterministic(self):
        first = run(REPO_ROOT / "hfin_stock_data.csv")
        second = run(REPO_ROOT / "hfin_stock_data.csv")
        self.assertEqual(first, second)

    def test_load_closes_is_chronological(self):
        pairs = load_closes(REPO_ROOT / "hfin_stock_data.csv")
        self.assertEqual(len(pairs), 106)
        dates = [d for d, _ in pairs]
        self.assertEqual(dates, sorted(dates))
        self.assertEqual(str(dates[0]), "2026-03-15")
        self.assertEqual(str(dates[-1]), "2026-11-06")

    def test_load_closes_volumes(self):
        triples = load_closes_volumes(REPO_ROOT / "hfin_stock_data.csv")
        self.assertEqual(len(triples), 106)
        dates = [d for d, _, _ in triples]
        self.assertEqual(dates, sorted(dates))
        # Volumes are never negative; one real trading day
        # (2026-06-12) recorded zero traded shares.
        self.assertTrue(all(v >= 0 for _, _, v in triples))
        zero_days = [d for d, _, v in triples if v == 0]
        self.assertEqual([str(d) for d in zero_days], ["2026-06-12"])
        # Volumes line up with the closes loader.
        pairs = load_closes(REPO_ROOT / "hfin_stock_data.csv")
        self.assertEqual([(d, c) for d, c, _ in triples], pairs)


if __name__ == "__main__":
    unittest.main()
