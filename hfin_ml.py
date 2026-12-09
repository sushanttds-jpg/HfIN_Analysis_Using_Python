"""Next-day direction models for the HFIN dataset.

Second ML step for the repo (3-year plan: HFIN -> HFIN-ML): predict
whether tomorrow's close is up or down, using only past prices and
volume. Features are yesterday's return, the 5/10/20-day mean returns
(momentum at three horizons), yesterday's volume change, yesterday's
intraday range (high minus low, as a share of the close -- a
volatility proxy), and yesterday's traded-value (turnover) change.
Two models are compared on a chronological train/test split (no
shuffling -- this is a time series, so the test set must come after
the training set):
  * logistic regression (Scikit-learn, scaled)
  * random forest (Scikit-learn, 200 trees)

Up days are rare in this dataset (only 14% of the test split, 13
of the 63 walk-forward test days), and the plain logistic model
never predicts up at all -- it scores by calling every day down.
So a third model is reported alongside, to test whether the miss
is a weighting problem rather than a feature problem:
  * balanced logistic regression -- the same logistic model with
    class_weight="balanced", so up days count more in the loss and
    the model is pushed to predict up sometimes. Its confusion
    counts (up days caught vs false up calls) are the point, not
    just its accuracy.

Two baselines are reported alongside the models, because a model that
cannot beat "tomorrow moves like today" has learned nothing:
  * persistence -- predict tomorrow's direction = today's direction
  * majority   -- always predict the more common direction in training

A single train/test split can flatter or damn a model by luck of
which weeks land in the test set, so the same comparison is also run
as a walk-forward evaluation: train on the first 40 samples, predict
the next 10, grow the training set by 10, repeat until the data runs
out. The pooled accuracy across all folds, and how many of the up
days the logistic model missed (error analysis), are the honest
numbers. See the README for the reading of the results.

With only 124 trading days this is a baseline, not a trading signal.
See the README for the honest reading of the results.
"""

import csv
from datetime import date

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CSV_PATH = "hfin_stock_data.csv"

# Samples need 20 prior returns for the 20-day momentum feature, so
# at least 21 returns (22 closes) are required to build a dataset.
MIN_CLOSES = 22
FEATURE_NAMES = [
    "yesterday_return_pct",
    "mean_return_5d_pct",
    "mean_return_10d_pct",
    "mean_return_20d_pct",
    "volume_change_pct",
    "intraday_range_pct",
    "turnover_change_pct",
]


def load_closes_volumes(csv_path=CSV_PATH):
    """Chronological (date, close, volume) triples.

    Skips MARKET CLOSED rows, same as load_closes.
    """
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            close = row["CLOSE PRICE"].strip()
            if close.upper() == "MARKET CLOSED":
                continue
            rows.append(
                (
                    date.fromisoformat(row["BUSINESS DATE"].strip()),
                    float(close),
                    int(float(row["TOTAL TRADED QUANTITY"].strip())),
                )
            )
    rows.sort(key=lambda triple: triple[0])
    return rows


def load_closes(csv_path=CSV_PATH):
    """Chronological (date, close) pairs, skipping MARKET CLOSED rows."""
    return [(d, c) for d, c, _ in load_closes_volumes(csv_path)]


def load_market_rows(csv_path=CSV_PATH):
    """Chronological (date, close, high, low, volume, value) tuples.

    The full daily row the ML features are built from: close, the
    day's high and low (for the intraday-range feature), traded
    quantity, and traded value / turnover (for the turnover-change
    feature). Skips MARKET CLOSED rows, same as load_closes.
    """
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            close = row["CLOSE PRICE"].strip()
            if close.upper() == "MARKET CLOSED":
                continue
            rows.append(
                (
                    date.fromisoformat(row["BUSINESS DATE"].strip()),
                    float(close),
                    float(row["HIGH PRICE"].strip()),
                    float(row["LOW PRICE"].strip()),
                    int(float(row["TOTAL TRADED QUANTITY"].strip())),
                    float(row["TOTAL TRADED VALUE"].strip()),
                )
            )
    rows.sort(key=lambda row: row[0])
    return rows


def build_dataset(closes, volumes=None, highs=None, lows=None, values=None):
    """Features/targets for next-day direction prediction.

    For each trading day i (with at least 20 prior returns available):
      features = [yesterday's return %,
                  mean return % over the last 5 days,
                  mean return % over the last 10 days,
                  mean return % over the last 20 days,
                  yesterday's traded-volume change %,
                  yesterday's intraday range % ((high - low) / close),
                  yesterday's traded-value (turnover) change %]
      target   = 1 if the close rises from day i to day i+1, else 0
    Returns (features, targets). Sample i is the prediction made at
    the close of day i, using only data known by then -- no
    look-ahead: the target is the *next* day's move. When volumes is
    None the volume feature is 0.0 (price-only mode, used by the
    synthetic-series tests); highs/lows/values behave the same way
    for their two features.
    """
    closes = [float(c) for c in closes]
    if len(closes) < MIN_CLOSES:
        raise ValueError(f"need at least {MIN_CLOSES} closes to build features")
    if volumes is not None and len(volumes) != len(closes):
        raise ValueError("volumes must align with closes")
    if highs is not None and len(highs) != len(closes):
        raise ValueError("highs must align with closes")
    if lows is not None and len(lows) != len(closes):
        raise ValueError("lows must align with closes")
    if values is not None and len(values) != len(closes):
        raise ValueError("values must align with closes")
    returns = [(closes[i] / closes[i - 1] - 1.0) * 100.0 for i in range(1, len(closes))]
    if volumes is None:
        volume_changes = [0.0] * len(returns)
    else:
        # A zero-volume day makes the change undefined (the real CSV
        # has one: 2026-06-12 traded 0 shares); treat it as no change
        # rather than crashing.
        volume_changes = [
            0.0 if volumes[i - 1] == 0 else (volumes[i] / volumes[i - 1] - 1.0) * 100.0
            for i in range(1, len(volumes))
        ]
    if highs is None or lows is None:
        ranges = [0.0] * len(closes)
    else:
        ranges = [
            (float(highs[i]) - float(lows[i])) / closes[i] * 100.0
            for i in range(len(closes))
        ]
    if values is None:
        turnover_changes = [0.0] * len(returns)
    else:
        # Same zero guard as volume: a zero-value previous day reads
        # as no change.
        turnover_changes = [
            0.0 if values[i - 1] == 0 else (values[i] / values[i - 1] - 1.0) * 100.0
            for i in range(1, len(values))
        ]
    features, targets = [], []
    for i in range(20, len(returns)):
        # returns[i] is the move from day i to day i+1; features use
        # returns up to i (known at the close of day i).
        features.append(
            [
                returns[i - 1],
                sum(returns[i - 5 : i]) / 5,
                sum(returns[i - 10 : i]) / 10,
                sum(returns[i - 20 : i]) / 20,
                volume_changes[i - 1],
                ranges[i],
                turnover_changes[i - 1],
            ]
        )
        targets.append(1 if returns[i] > 0 else 0)
    return features, targets


def train_test_split_by_date(features, targets, test_fraction=0.2):
    """Chronological split: the last test_fraction is the test set."""
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between 0 and 1")
    n_test = max(1, round(len(targets) * test_fraction))
    cut = len(targets) - n_test
    return (
        features[:cut],
        targets[:cut],
        features[cut:],
        targets[cut:],
    )


def accuracy(predictions, targets):
    """Share of correct predictions (0.0-1.0)."""
    if len(predictions) != len(targets) or not targets:
        raise ValueError("predictions and targets must be non-empty and equal length")
    correct = sum(1 for p, t in zip(predictions, targets) if p == t)
    return correct / len(targets)


def confusion_counts(predictions, targets):
    """Confusion counts with "up" (1) as the positive class.

    Returns {"tp": up predicted up, "fn": up predicted down
    (missed up days), "fp": down predicted up, "tn": down
    predicted down}. The fn count is the error analysis that
    matters most here: up days are rare in this dataset, so a
    model can score well while missing every single one.
    """
    if len(predictions) != len(targets) or not targets:
        raise ValueError("predictions and targets must be non-empty and equal length")
    counts = {"tp": 0, "fn": 0, "fp": 0, "tn": 0}
    for prediction, target in zip(predictions, targets):
        if target == 1 and prediction == 1:
            counts["tp"] += 1
        elif target == 1:
            counts["fn"] += 1
        elif prediction == 1:
            counts["fp"] += 1
        else:
            counts["tn"] += 1
    return counts


def persistence_predictions(features):
    """Tomorrow moves the same way as today: up if yesterday's return > 0."""
    return [1 if row[0] > 0 else 0 for row in features]


def majority_predictions(train_targets, n):
    """Always predict the more common direction in the training set."""
    up = sum(train_targets)
    majority = 1 if up * 2 >= len(train_targets) else 0
    return [majority] * n


def _predict_with_fallback(make_model, x_train, y_train, x_test):
    """Fit a model and predict, falling back to the majority class
    when the training slice holds only one class. Scikit-learn
    refuses to fit a classifier on a single class, which can happen
    in the first walk-forward folds of a small or one-sided dataset
    (e.g. a long down-trend where every early target is 0)."""
    if len(set(y_train)) < 2:
        return majority_predictions(y_train, len(x_test))
    model = make_model()
    model.fit(x_train, y_train)
    return model.predict(x_test).tolist()


def logistic_predictions(x_train, y_train, x_test):
    """Predictions from a scaled logistic regression on the test set."""
    return _predict_with_fallback(
        lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        x_train,
        y_train,
        x_test,
    )


def logistic_accuracy(x_train, y_train, x_test, y_test):
    """Accuracy of a scaled logistic regression on the test set."""
    predictions = logistic_predictions(x_train, y_train, x_test)
    return accuracy(predictions, y_test)


def balanced_logistic_predictions(x_train, y_train, x_test):
    """Predictions from a scaled logistic regression with
    class_weight="balanced": up days count more in the loss, so the
    model is pushed to predict up sometimes instead of always
    calling down. Falls back to the majority class when the
    training slice holds only one class, same as the plain model."""
    return _predict_with_fallback(
        lambda: make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced"),
        ),
        x_train,
        y_train,
        x_test,
    )


def balanced_logistic_accuracy(x_train, y_train, x_test, y_test):
    """Accuracy of the balanced logistic regression on the test set."""
    predictions = balanced_logistic_predictions(x_train, y_train, x_test)
    return accuracy(predictions, y_test)


def balanced_logistic_probabilities(x_train, y_train, x_test):
    """P(up) from the balanced logistic model on the test set.

    Same model as balanced_logistic_predictions, but returns the
    predicted probability of an up day instead of a 0/1 call, so a
    threshold sweep can ask what each cut-off costs. Falls back to
    the majority class's probability (1.0 when the training slice
    is all up days, else 0.0) when the slice holds a single class.
    """
    if len(set(y_train)) < 2:
        majority = 1 if sum(y_train) * 2 >= len(y_train) else 0
        return [float(majority)] * len(x_test)
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )
    model.fit(x_train, y_train)
    return model.predict_proba(x_test)[:, 1].tolist()


def threshold_sweep(
    probabilities, y_test, thresholds=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
):
    """Accuracy / recall trade-off of the balanced model at several
    up-probability thresholds. At threshold t, predict up when
    P(up) >= t. Returns one dict per threshold: threshold, accuracy,
    recall (share of real up days caught; 0.0 when the test set has
    no up day), precision (share of up calls that were right; 0.0
    when nothing is called up), and the confusion counts. A lower
    threshold catches more up days but calls more false alarms --
    the point is the curve, not one number.
    """
    if len(probabilities) != len(y_test):
        raise ValueError("probabilities and targets must be equal length")
    rows = []
    for threshold in thresholds:
        predictions = [1 if p >= threshold else 0 for p in probabilities]
        counts = confusion_counts(predictions, y_test)
        up_total = counts["tp"] + counts["fn"]
        called_up = counts["tp"] + counts["fp"]
        rows.append(
            {
                "threshold": threshold,
                "accuracy": accuracy(predictions, y_test),
                "recall": counts["tp"] / up_total if up_total else 0.0,
                "precision": counts["tp"] / called_up if called_up else 0.0,
                "confusion": counts,
            }
        )
    return rows


def random_forest_accuracy(x_train, y_train, x_test, y_test):
    """Accuracy of a random forest on the test set.

    Trees need no scaling; random_state is fixed so runs are
    deterministic.
    """
    predictions = _predict_with_fallback(
        lambda: RandomForestClassifier(n_estimators=200, random_state=42),
        x_train,
        y_train,
        x_test,
    )
    return accuracy(predictions, y_test)


def walk_forward(features, targets, initial_train=40, step=10):
    """Expanding-window (walk-forward) evaluation of both models.

    Train on the first initial_train samples, predict the next step
    samples, then grow the training set by step and repeat until the
    data runs out. Every fold's test set is strictly after its
    training set -- no look-ahead, and no single lucky (or unlucky)
    test window decides the result the way one train/test split can.

    Returns a dict with per-fold results ("folds": each fold's train
    / test sizes, the five accuracies, and the plain and balanced
    logistic models' confusion counts) plus pooled accuracies over
    all fold test predictions combined, the total up days in those
    test folds, and how many of them each logistic model missed
    ("logistic_missed_up", "balanced_logistic_missed_up").
    """
    if len(features) != len(targets):
        raise ValueError("features and targets must be equal length")
    if not isinstance(initial_train, int) or initial_train < 1:
        raise ValueError("initial_train must be a positive integer")
    if not isinstance(step, int) or step < 1:
        raise ValueError("step must be a positive integer")
    if initial_train >= len(targets):
        raise ValueError("initial_train must be smaller than the number of samples")
    folds = []
    pooled = {
        "logistic": [],
        "balanced_logistic": [],
        "random_forest": [],
        "persistence": [],
        "majority": [],
    }
    pooled_targets = []
    start = initial_train
    fold_no = 1
    while start < len(targets):
        end = min(start + step, len(targets))
        x_train, y_train = features[:start], targets[:start]
        x_test, y_test = features[start:end], targets[start:end]
        fold_predictions = {
            "logistic": logistic_predictions(x_train, y_train, x_test),
            "balanced_logistic": balanced_logistic_predictions(
                x_train, y_train, x_test
            ),
            "random_forest": _predict_with_fallback(
                lambda: RandomForestClassifier(n_estimators=200, random_state=42),
                x_train,
                y_train,
                x_test,
            ),
            "persistence": persistence_predictions(x_test),
            "majority": majority_predictions(y_train, len(y_test)),
        }
        folds.append(
            {
                "fold": fold_no,
                "n_train": len(y_train),
                "n_test": len(y_test),
                "logistic": accuracy(fold_predictions["logistic"], y_test),
                "balanced_logistic": accuracy(
                    fold_predictions["balanced_logistic"], y_test
                ),
                "random_forest": accuracy(fold_predictions["random_forest"], y_test),
                "persistence": accuracy(fold_predictions["persistence"], y_test),
                "majority": accuracy(fold_predictions["majority"], y_test),
                "logistic_confusion": confusion_counts(
                    fold_predictions["logistic"], y_test
                ),
                "balanced_logistic_confusion": confusion_counts(
                    fold_predictions["balanced_logistic"], y_test
                ),
            }
        )
        for key, predictions in pooled.items():
            predictions.extend(fold_predictions[key])
        pooled_targets.extend(y_test)
        start = end
        fold_no += 1
    pooled_confusion = confusion_counts(pooled["logistic"], pooled_targets)
    pooled_balanced_confusion = confusion_counts(
        pooled["balanced_logistic"], pooled_targets
    )
    return {
        "folds": folds,
        "n_folds": len(folds),
        "n_test_total": len(pooled_targets),
        "n_up_total": sum(pooled_targets),
        "logistic": accuracy(pooled["logistic"], pooled_targets),
        "balanced_logistic": accuracy(pooled["balanced_logistic"], pooled_targets),
        "random_forest": accuracy(pooled["random_forest"], pooled_targets),
        "persistence": accuracy(pooled["persistence"], pooled_targets),
        "majority": accuracy(pooled["majority"], pooled_targets),
        "logistic_missed_up": pooled_confusion["fn"],
        "logistic_confusion": pooled_confusion,
        "balanced_logistic_missed_up": pooled_balanced_confusion["fn"],
        "balanced_logistic_confusion": pooled_balanced_confusion,
    }


def walk_forward_run(csv_path=CSV_PATH, initial_train=40, step=10):
    """Walk-forward evaluation on the CSV; returns a results dict."""
    rows = load_market_rows(csv_path)
    closes = [close for _, close, _, _, _, _ in rows]
    volumes = [volume for _, _, _, _, volume, _ in rows]
    highs = [high for _, _, high, _, _, _ in rows]
    lows = [low for _, _, _, low, _, _ in rows]
    values = [value for _, _, _, _, _, value in rows]
    features, targets = build_dataset(closes, volumes, highs, lows, values)
    results = walk_forward(features, targets, initial_train, step)
    results["n_days"] = len(closes)
    results["n_samples"] = len(targets)
    results["initial_train"] = initial_train
    results["step"] = step
    return results


def run(csv_path=CSV_PATH, test_fraction=0.2):
    """Full model comparison run on the CSV; returns a results dict."""
    rows = load_market_rows(csv_path)
    closes = [close for _, close, _, _, _, _ in rows]
    volumes = [volume for _, _, _, _, volume, _ in rows]
    highs = [high for _, _, high, _, _, _ in rows]
    lows = [low for _, _, _, low, _, _ in rows]
    values = [value for _, _, _, _, _, value in rows]
    features, targets = build_dataset(closes, volumes, highs, lows, values)
    x_train, y_train, x_test, y_test = train_test_split_by_date(
        features, targets, test_fraction
    )
    plain_predictions = logistic_predictions(x_train, y_train, x_test)
    balanced_predictions = balanced_logistic_predictions(x_train, y_train, x_test)
    balanced_probabilities = balanced_logistic_probabilities(x_train, y_train, x_test)
    return {
        "n_days": len(closes),
        "n_samples": len(targets),
        "n_train": len(y_train),
        "n_test": len(y_test),
        "n_features": len(FEATURE_NAMES),
        "up_share_test": sum(y_test) / len(y_test),
        "logistic": accuracy(plain_predictions, y_test),
        "logistic_confusion": confusion_counts(plain_predictions, y_test),
        "balanced_logistic": accuracy(balanced_predictions, y_test),
        "balanced_logistic_confusion": confusion_counts(balanced_predictions, y_test),
        "threshold_sweep": threshold_sweep(balanced_probabilities, y_test),
        "random_forest": random_forest_accuracy(x_train, y_train, x_test, y_test),
        "persistence": accuracy(persistence_predictions(x_test), y_test),
        "majority": accuracy(majority_predictions(y_train, len(y_test)), y_test),
    }


def main():
    results = run()
    print(
        f"HFIN next-day direction models "
        f"({results['n_days']} trading days, "
        f"{results['n_samples']} samples, "
        f"{results['n_features']} features)"
    )
    print(
        f"Train {results['n_train']} / test {results['n_test']} "
        f"(chronological split; test up-days "
        f"{results['up_share_test']:.0%})"
    )
    print(f"Logistic regression: {results['logistic']:.1%} accuracy")
    print(
        f"Balanced logistic:    {results['balanced_logistic']:.1%} accuracy "
        f"(caught {results['balanced_logistic_confusion']['tp']} of "
        f"{results['balanced_logistic_confusion']['tp'] + results['balanced_logistic_confusion']['fn']} "
        f"up days, {results['balanced_logistic_confusion']['fp']} false up calls; "
        f"plain logistic caught "
        f"{results['logistic_confusion']['tp']} of "
        f"{results['logistic_confusion']['tp'] + results['logistic_confusion']['fn']})"
    )
    print("Balanced threshold sweep (test set, P(up) cut-off):")
    for row in results["threshold_sweep"]:
        print(
            f"  >= {row['threshold']:.1f}: accuracy {row['accuracy']:.1%}, "
            f"recall {row['recall']:.0%} "
            f"({row['confusion']['tp']} of "
            f"{row['confusion']['tp'] + row['confusion']['fn']} up days), "
            f"precision {row['precision']:.0%} "
            f"({row['confusion']['fp']} false up calls)"
        )
    print(f"Random forest:       {results['random_forest']:.1%} accuracy")
    print(f"Persistence baseline: {results['persistence']:.1%} accuracy")
    print(f"Majority baseline:    {results['majority']:.1%} accuracy")
    print()
    wf = walk_forward_run()
    print(
        f"Walk-forward evaluation (expanding window: first "
        f"{wf['initial_train']} samples train, then {wf['step']} at a "
        f"time, {wf['n_folds']} folds, {wf['n_test_total']} out-of-sample "
        f"predictions)"
    )
    for fold in wf["folds"]:
        print(
            f"Fold {fold['fold']}: train {fold['n_train']} / test "
            f"{fold['n_test']} — logistic {fold['logistic']:.1%}, "
            f"balanced {fold['balanced_logistic']:.1%}, "
            f"forest {fold['random_forest']:.1%}, persistence "
            f"{fold['persistence']:.1%}, majority {fold['majority']:.1%}"
        )
    print(
        f"Pooled ({wf['n_test_total']} predictions): logistic "
        f"{wf['logistic']:.1%}, balanced {wf['balanced_logistic']:.1%}, "
        f"forest {wf['random_forest']:.1%}, "
        f"persistence {wf['persistence']:.1%}, majority "
        f"{wf['majority']:.1%}"
    )
    print(
        f"Error analysis: logistic missed {wf['logistic_missed_up']} "
        f"of {wf['n_up_total']} up days across the folds "
        f"(it predicted down on those days); balanced logistic missed "
        f"{wf['balanced_logistic_missed_up']} of {wf['n_up_total']} "
        f"but made {wf['balanced_logistic_confusion']['fp']} false up calls"
    )


if __name__ == "__main__":
    main()
