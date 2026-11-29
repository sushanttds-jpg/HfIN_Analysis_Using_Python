"""Next-day direction models for the HFIN dataset.

Second ML step for the repo (3-year plan: HFIN -> HFIN-ML): predict
whether tomorrow's close is up or down, using only past prices and
volume. Features are yesterday's return, the 5/10/20-day mean returns
(momentum at three horizons), and yesterday's volume change. Two
models are compared on a chronological train/test split (no shuffling
-- this is a time series, so the test set must come after the
training set):
  * logistic regression (Scikit-learn, scaled)
  * random forest (Scikit-learn, 200 trees)

Two baselines are reported alongside the models, because a model that
cannot beat "tomorrow moves like today" has learned nothing:
  * persistence -- predict tomorrow's direction = today's direction
  * majority   -- always predict the more common direction in training

With only 106 trading days this is a baseline, not a trading signal.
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


def build_dataset(closes, volumes=None):
    """Features/targets for next-day direction prediction.

    For each trading day i (with at least 20 prior returns available):
      features = [yesterday's return %,
                  mean return % over the last 5 days,
                  mean return % over the last 10 days,
                  mean return % over the last 20 days,
                  yesterday's traded-volume change %]
      target   = 1 if the close rises from day i to day i+1, else 0
    Returns (features, targets). Sample i is the prediction made at
    the close of day i, using only returns and volume known by then --
    no look-ahead: the target is the *next* day's move. When volumes
    is None the volume feature is 0.0 (price-only mode, used by the
    synthetic-series tests).
    """
    closes = [float(c) for c in closes]
    if len(closes) < MIN_CLOSES:
        raise ValueError(f"need at least {MIN_CLOSES} closes to build features")
    if volumes is not None and len(volumes) != len(closes):
        raise ValueError("volumes must align with closes")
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


def persistence_predictions(features):
    """Tomorrow moves the same way as today: up if yesterday's return > 0."""
    return [1 if row[0] > 0 else 0 for row in features]


def majority_predictions(train_targets, n):
    """Always predict the more common direction in the training set."""
    up = sum(train_targets)
    majority = 1 if up * 2 >= len(train_targets) else 0
    return [majority] * n


def logistic_accuracy(x_train, y_train, x_test, y_test):
    """Accuracy of a scaled logistic regression on the test set."""
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )
    model.fit(x_train, y_train)
    return accuracy(model.predict(x_test).tolist(), y_test)


def random_forest_accuracy(x_train, y_train, x_test, y_test):
    """Accuracy of a random forest on the test set.

    Trees need no scaling; random_state is fixed so runs are
    deterministic.
    """
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(x_train, y_train)
    return accuracy(model.predict(x_test).tolist(), y_test)


def run(csv_path=CSV_PATH, test_fraction=0.2):
    """Full model comparison run on the CSV; returns a results dict."""
    triples = load_closes_volumes(csv_path)
    closes = [close for _, close, _ in triples]
    volumes = [volume for _, _, volume in triples]
    features, targets = build_dataset(closes, volumes)
    x_train, y_train, x_test, y_test = train_test_split_by_date(
        features, targets, test_fraction
    )
    return {
        "n_days": len(closes),
        "n_samples": len(targets),
        "n_train": len(y_train),
        "n_test": len(y_test),
        "n_features": len(FEATURE_NAMES),
        "up_share_test": sum(y_test) / len(y_test),
        "logistic": logistic_accuracy(x_train, y_train, x_test, y_test),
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
    print(f"Random forest:       {results['random_forest']:.1%} accuracy")
    print(f"Persistence baseline: {results['persistence']:.1%} accuracy")
    print(f"Majority baseline:    {results['majority']:.1%} accuracy")


if __name__ == "__main__":
    main()
