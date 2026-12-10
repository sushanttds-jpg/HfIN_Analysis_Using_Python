"""Tests for hfin_ml next-day direction models."""

import random
import unittest
from pathlib import Path

from hfin_ml import (
    FEATURE_NAMES,
    accuracy,
    balanced_logistic_accuracy,
    balanced_logistic_predictions,
    balanced_logistic_probabilities,
    build_dataset,
    confusion_counts,
    load_closes,
    load_closes_volumes,
    load_market_rows,
    logistic_accuracy,
    logistic_predictions,
    majority_predictions,
    persistence_predictions,
    random_forest_accuracy,
    run,
    threshold_sweep,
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

# Highs one rupee above and lows one rupee below the steady closes:
# every day's intraday range is 2 rupees.
STEADY_HIGHS = [c + 1 for c in STEADY_UP]
STEADY_LOWS = [c - 1 for c in STEADY_UP]

# Traded values rising 1,000 rupees a day, aligned with STEADY_UP.
RISING_VALUES = [10000 + 1000 * j for j in range(30)]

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
        self.assertEqual(len(features[0]), 7)
        # First sample (i=20): yesterday's return = 100/119,
        # 5/10/20-day means of the returns before it.
        self.assertAlmostEqual(features[0][0], 0.840336, places=4)
        self.assertAlmostEqual(features[0][1], 0.854826, places=4)
        self.assertAlmostEqual(features[0][2], 0.873913, places=4)
        self.assertAlmostEqual(features[0][3], 0.915787, places=4)
        # No volumes given: the volume feature is 0.0.
        self.assertEqual(features[0][4], 0.0)
        # No highs/lows/values given: the range and turnover
        # features are 0.0 too.
        self.assertEqual(features[0][5], 0.0)
        self.assertEqual(features[0][6], 0.0)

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

    def test_range_feature(self):
        # Highs 1 above and lows 1 below the close: range is
        # 2 / close. First sample (i=20, close 120): 2/120.
        features, _ = build_dataset(
            STEADY_UP, RISING_VOLUMES, STEADY_HIGHS, STEADY_LOWS
        )
        self.assertAlmostEqual(features[0][5], 2 / 120 * 100, places=4)
        # Later sample (i=25, close 125): 2/125.
        self.assertAlmostEqual(features[5][5], 2 / 125 * 100, places=4)

    def test_turnover_feature(self):
        # First sample (i=20): value change from day 19 to day 20
        # is 1000 / 29000.
        features, _ = build_dataset(
            STEADY_UP, RISING_VOLUMES, STEADY_HIGHS, STEADY_LOWS, RISING_VALUES
        )
        self.assertAlmostEqual(features[0][6], 3.448276, places=4)
        # Later sample (i=25): 1000 / 34000.
        self.assertAlmostEqual(features[5][6], 2.941176, places=4)

    def test_zero_value_day_does_not_crash(self):
        # Same zero guard as volume: a zero previous traded value
        # reads as no turnover change, not a division by zero.
        values = RISING_VALUES[:]
        values[19] = 0
        features, _ = build_dataset(
            STEADY_UP, RISING_VOLUMES, STEADY_HIGHS, STEADY_LOWS, values
        )
        self.assertEqual(features[0][6], 0.0)

    def test_new_inputs_must_align(self):
        with self.assertRaises(ValueError):
            build_dataset(STEADY_UP, highs=[100] * 10)
        with self.assertRaises(ValueError):
            build_dataset(STEADY_UP, lows=[100] * 10)
        with self.assertRaises(ValueError):
            build_dataset(STEADY_UP, values=[100] * 10)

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

    def test_no_lookahead_with_range_and_turnover(self):
        # Same check with the new features filled in: changing the
        # last sample day's high, low and value (day 28, the day
        # the last sample's features are built from) must not touch
        # earlier features -- they only use their own day's data.
        base_features, base_targets = build_dataset(
            STEADY_UP, RISING_VOLUMES, STEADY_HIGHS, STEADY_LOWS, RISING_VALUES
        )
        changed_highs = STEADY_HIGHS[:]
        changed_highs[28] = 999
        changed_lows = STEADY_LOWS[:]
        changed_lows[28] = 1
        changed_values = RISING_VALUES[:]
        changed_values[28] = 999999
        new_features, new_targets = build_dataset(
            STEADY_UP, RISING_VOLUMES, changed_highs, changed_lows, changed_values
        )
        self.assertEqual(new_features[:-1], base_features[:-1])
        self.assertEqual(new_targets, base_targets)
        self.assertNotEqual(new_features[-1], base_features[-1])

    def test_feature_names(self):
        self.assertEqual(len(FEATURE_NAMES), 7)
        self.assertIn("mean_return_20d_pct", FEATURE_NAMES)
        self.assertIn("volume_change_pct", FEATURE_NAMES)
        self.assertIn("intraday_range_pct", FEATURE_NAMES)
        self.assertIn("turnover_change_pct", FEATURE_NAMES)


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


class TestBalancedLogistic(unittest.TestCase):
    def test_balanced_catches_up_days_plain_misses(self):
        # Imbalanced synthetic set: 12 up days with a weak signal
        # (feature centred at +0.6) against 48 down days centred at
        # 0. The plain model barely predicts up; reweighting the
        # minority class must catch strictly more up days.
        random.seed(7)
        features, targets = [], []
        for i in range(60):
            if i % 5 == 0:
                features.append([random.gauss(0.6, 1.0)] + [0.0] * 6)
                targets.append(1)
            else:
                features.append([random.gauss(0.0, 1.0)] + [0.0] * 6)
                targets.append(0)
        plain = confusion_counts(
            logistic_predictions(features, targets, features), targets
        )
        balanced = confusion_counts(
            balanced_logistic_predictions(features, targets, features), targets
        )
        self.assertEqual(plain, {"tp": 2, "fn": 10, "fp": 1, "tn": 47})
        self.assertEqual(balanced, {"tp": 8, "fn": 4, "fp": 16, "tn": 32})
        self.assertGreater(balanced["tp"], plain["tp"])
        self.assertLess(balanced["fn"], plain["fn"])

    def test_balanced_single_class_train_falls_back(self):
        # First 4 sample targets of DOWN_THEN_UP are all down, so
        # the balanced model must fall back to predicting down,
        # same as the plain model -- not crash inside sklearn.
        features, targets = build_dataset(DOWN_THEN_UP)
        predictions = balanced_logistic_predictions(
            features[:4], targets[:4], features[4:7]
        )
        self.assertEqual(predictions, [0, 0, 0])

    def test_balanced_accuracy_matches_plain_on_reversal(self):
        # Alternating series: the signal is perfect, so reweighting
        # changes nothing -- both models nail it.
        features, targets = build_dataset(ALTERNATING)
        x_train, y_train, x_test, y_test = train_test_split_by_date(
            features, targets, 0.25
        )
        self.assertAlmostEqual(
            balanced_logistic_accuracy(x_train, y_train, x_test, y_test), 1.0
        )


class TestThresholdSweep(unittest.TestCase):
    def test_sweep_tradeoff(self):
        # Five days, two of them up. Lowering the cut-off catches
        # more up days and calls more false alarms -- the curve
        # must show that trade-off, not a free lunch.
        probs = [0.05, 0.25, 0.45, 0.65, 0.85]
        targets = [0, 0, 1, 1, 0]
        rows = threshold_sweep(probs, targets, thresholds=(0.3, 0.5, 0.9))
        self.assertEqual([r["threshold"] for r in rows], [0.3, 0.5, 0.9])
        self.assertEqual(rows[0]["confusion"], {"tp": 2, "fn": 0, "fp": 1, "tn": 2})
        self.assertAlmostEqual(rows[0]["accuracy"], 0.8)
        self.assertAlmostEqual(rows[0]["recall"], 1.0)
        self.assertAlmostEqual(rows[0]["precision"], 2 / 3)
        self.assertEqual(rows[1]["confusion"], {"tp": 1, "fn": 1, "fp": 1, "tn": 2})
        self.assertAlmostEqual(rows[1]["accuracy"], 0.6)
        self.assertAlmostEqual(rows[1]["recall"], 0.5)
        self.assertAlmostEqual(rows[1]["precision"], 0.5)
        self.assertEqual(rows[2]["confusion"], {"tp": 0, "fn": 2, "fp": 0, "tn": 3})
        self.assertAlmostEqual(rows[2]["recall"], 0.0)
        self.assertAlmostEqual(rows[2]["precision"], 0.0)

    def test_sweep_no_up_days_does_not_crash(self):
        # No up day in the test set: recall is 0.0 by definition,
        # not a division-by-zero crash.
        rows = threshold_sweep([0.1, 0.9], [0, 0], thresholds=(0.5,))
        self.assertEqual(rows[0]["confusion"], {"tp": 0, "fn": 0, "fp": 1, "tn": 1})
        self.assertAlmostEqual(rows[0]["recall"], 0.0)
        self.assertAlmostEqual(rows[0]["precision"], 0.0)

    def test_sweep_needs_aligned_inputs(self):
        with self.assertRaises(ValueError):
            threshold_sweep([0.5, 0.5], [1])

    def test_probabilities_in_unit_interval(self):
        # Balanced probabilities must be real probabilities, and a
        # single-class training slice must fall back to the majority
        # class's probability instead of crashing in sklearn.
        features, targets = build_dataset(DOWN_THEN_UP)
        probs = balanced_logistic_probabilities(features[:7], targets[:7], features[7:])
        self.assertEqual(len(probs), len(features) - 7)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in probs))
        fallback = balanced_logistic_probabilities(
            features[:4], targets[:4], features[4:7]
        )
        self.assertEqual(fallback, [0.0, 0.0, 0.0])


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
        self.assertEqual(results["balanced_logistic_missed_up"], 0)
        for key in (
            "logistic",
            "balanced_logistic",
            "random_forest",
            "persistence",
            "majority",
        ):
            self.assertGreaterEqual(results[key], 0.0)
            self.assertLessEqual(results[key], 1.0)
        # Steady up: every model and baseline predicts up every time.
        self.assertEqual(results["logistic"], 1.0)
        self.assertEqual(results["balanced_logistic"], 1.0)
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
        self.assertEqual(results["folds"][0]["balanced_logistic"], 0.0)
        self.assertEqual(results["folds"][0]["majority"], 0.0)
        for key in (
            "logistic",
            "balanced_logistic",
            "random_forest",
            "persistence",
            "majority",
        ):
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
        self.assertEqual(results["n_days"], 125)
        self.assertEqual(results["n_samples"], 104)
        self.assertEqual(results["n_train"], 83)
        self.assertEqual(results["n_test"], 21)
        self.assertEqual(results["n_features"], 7)
        for key in (
            "logistic",
            "balanced_logistic",
            "random_forest",
            "persistence",
            "majority",
        ):
            self.assertGreaterEqual(results[key], 0.0)
            self.assertLessEqual(results[key], 1.0)
        # Split: 4 up days in the 21-day test set (Nov 2 - Dec 10,
        # the two fresh backfill up days, Dec 1 and Dec 2, plus the
        # Dec 9 and Dec 10 up days; Oct 30 dropped out of the window).
        # Plain logistic catches none; balanced catches 1 of the 4,
        # at the cost of 6 false up calls -- accuracy falls to 57.1%.
        self.assertEqual(
            results["logistic_confusion"], {"tp": 0, "fn": 4, "fp": 0, "tn": 17}
        )
        self.assertEqual(
            results["balanced_logistic_confusion"],
            {"tp": 1, "fn": 3, "fp": 6, "tn": 11},
        )
        self.assertAlmostEqual(results["logistic"], 17 / 21)
        self.assertAlmostEqual(results["balanced_logistic"], 12 / 21)
        # Threshold sweep on the balanced model's test-set
        # probabilities: no cut-off beats always-down while catching
        # up days. At 0.2-0.4 it catches all four but calls almost
        # every day up (15-17 false alarms); at 0.6+ it catches none.
        sweep = {row["threshold"]: row for row in results["threshold_sweep"]}
        self.assertEqual(
            [row["threshold"] for row in results["threshold_sweep"]],
            [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
        )
        self.assertAlmostEqual(sweep[0.2]["accuracy"], 4 / 21)
        self.assertAlmostEqual(sweep[0.2]["recall"], 1.0)
        self.assertEqual(sweep[0.2]["confusion"], {"tp": 4, "fn": 0, "fp": 17, "tn": 0})
        self.assertAlmostEqual(sweep[0.4]["accuracy"], 6 / 21)
        self.assertAlmostEqual(sweep[0.4]["recall"], 1.0)
        self.assertEqual(sweep[0.4]["confusion"], {"tp": 4, "fn": 0, "fp": 15, "tn": 2})
        self.assertAlmostEqual(sweep[0.5]["accuracy"], 12 / 21)
        self.assertAlmostEqual(sweep[0.5]["recall"], 0.25)
        self.assertEqual(sweep[0.5]["confusion"], {"tp": 1, "fn": 3, "fp": 6, "tn": 11})
        self.assertAlmostEqual(sweep[0.6]["accuracy"], 17 / 21)
        self.assertAlmostEqual(sweep[0.6]["recall"], 0.0)
        self.assertEqual(sweep[0.6]["confusion"], {"tp": 0, "fn": 4, "fp": 0, "tn": 17})

    def test_walk_forward_real_csv(self):
        results = walk_forward_run(REPO_ROOT / "hfin_stock_data.csv")
        self.assertEqual(results["n_days"], 125)
        self.assertEqual(results["n_samples"], 104)
        self.assertEqual(results["n_folds"], 7)
        self.assertEqual(results["n_test_total"], 64)
        self.assertEqual(
            [fold["n_train"] for fold in results["folds"]],
            [40, 50, 60, 70, 80, 90, 100],
        )
        self.assertEqual(
            [fold["n_test"] for fold in results["folds"]],
            [10, 10, 10, 10, 10, 10, 4],
        )
        self.assertGreater(results["n_up_total"], 0)
        self.assertLess(results["n_up_total"], 60)
        self.assertLessEqual(results["logistic_missed_up"], results["n_up_total"])
        # Balanced walk-forward: catches 4 of the 14 up days (plain
        # catches none -- it misses all 14, including the two fresh
        # Dec 1-2 up days in fold 6 and the new Dec 9-10 up days in
        # fold 7) but makes 15 false up calls, so pooled accuracy
        # stays at 60.9% -- below always-down. Fold 7 is four days
        # (Dec 7-10: down, down, up, up).
        self.assertEqual(results["n_up_total"], 14)
        self.assertEqual(results["balanced_logistic_missed_up"], 10)
        self.assertEqual(
            results["balanced_logistic_confusion"],
            {"tp": 4, "fn": 10, "fp": 15, "tn": 35},
        )
        self.assertAlmostEqual(results["balanced_logistic"], 39 / 64)
        self.assertEqual(
            [fold["balanced_logistic"] for fold in results["folds"]],
            [0.5, 0.8, 0.4, 0.9, 0.3, 0.8, 0.5],
        )
        for key in (
            "logistic",
            "balanced_logistic",
            "random_forest",
            "persistence",
            "majority",
        ):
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
        self.assertEqual(len(pairs), 125)
        dates = [d for d, _ in pairs]
        self.assertEqual(dates, sorted(dates))
        self.assertEqual(str(dates[0]), "2026-03-15")
        self.assertEqual(str(dates[-1]), "2026-12-10")

    def test_load_closes_volumes(self):
        triples = load_closes_volumes(REPO_ROOT / "hfin_stock_data.csv")
        self.assertEqual(len(triples), 125)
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

    def test_load_market_rows(self):
        rows = load_market_rows(REPO_ROOT / "hfin_stock_data.csv")
        self.assertEqual(len(rows), 125)
        dates = [d for d, _, _, _, _, _ in rows]
        self.assertEqual(dates, sorted(dates))
        # High is never below low; values are never negative.
        self.assertTrue(all(high >= low for _, _, high, low, _, _ in rows))
        self.assertTrue(all(value >= 0 for *_, value in rows))
        # Spot-check the first and last rows against the CSV.
        first = rows[0]
        self.assertEqual(str(first[0]), "2026-03-15")
        self.assertEqual(first[1:], (122.9, 122.9, 110.7, 140, 16688.0))
        last = rows[-1]
        self.assertEqual(str(last[0]), "2026-12-10")
        self.assertEqual(last[1:], (452.1, 462.8, 440.0, 11396, 5220225.7))
        # Closes line up with the closes loader.
        pairs = load_closes(REPO_ROOT / "hfin_stock_data.csv")
        self.assertEqual([(d, c) for d, c, _, _, _, _ in rows], pairs)


if __name__ == "__main__":
    unittest.main()
