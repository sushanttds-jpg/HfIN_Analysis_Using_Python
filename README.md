# HFIN — NEPSE Market Analysis & Automated Price Tracking

[![CI Pipeline](https://github.com/sushanttds-jpg/HfIN_Analysis_Using_Python/actions/workflows/ci.yml/badge.svg)](https://github.com/sushanttds-jpg/HfIN_Analysis_Using_Python/actions/workflows/ci.yml)

### Hotel Forest Inn Ltd | Nepal Stock Exchange (NEPSE) | Reliable Market Dataset

A data science analysis and reproducible tracking project for **Hotel Forest Inn Limited (HFIN)** on the Nepal Stock Exchange. It keeps a documented price dataset, describes the stock's 11x rise and fall in 2026, and tests whether simple models can predict the next day's direction (they can't).

![HFIN event study dashboard](hfin_event_study.png)

---

## 📊 The Story In Numbers

| Event | Date | Price (NPR) |
|---|---|---|
| First close in dataset | Mar 15, 2026 | 122.9 |
| Balen Shah sworn in (RSP majority) | Mar 29, 2026 | 289.1 |
| Peak price | Apr 21, 2026 | 1,386.0 |
| Consolidated post-correction | Oct 6, 2026 | 550.5 |
| Lowest close since the peak | Dec 8, 2026 | 445.0 |
| Latest close in dataset | Dec 14, 2026 | 449.0 |
| **First close to peak** | | **+1,028%** |
| Latest close vs peak | | -67.6% |
| Maximum drawdown (Apr 21 to Dec 8) | | -67.9% |

*The swearing-in was Fri Mar 27, 2026, a NEPSE non-trading day — NPR 289.1 is the close of the first trading session after it (Sun Mar 29).*

---

## 📁 Repository Structure

```
HfIN_Analysis_Using_Python/
├── .github/workflows/
│   ├── daily_stock_sync.yml                       # Scheduled GitHub Actions cron for daily market sync
│   └── ci.yml                                     # Continuous integration (Ruff linting + tests)
├── docs/
│   ├── about_hfin.md                              # Company background & dataset metadata
│   └── data-notes.md                              # Where every row came from, gaps and quirks
├── hfin_stock_data.csv                            # Core historical OHLCV dataset
├── Stock Trading of Hotel Forest Inn Limited.csv  # Legacy raw file (see Data Freshness note)
├── hfin_analysis.py                               # Event study visualization & return analysis script
├── hfin_stats.py                                  # Return statistics (mean, volatility, t-test) — stdlib only
├── hfin_ml.py                                     # Next-day direction models (logistic + balanced logistic + random forest, Scikit-learn)
├── hfin_sqlite.py                                 # SQLite mirror of the dataset + SQL queries — stdlib only
├── hfin_backfill_*.csv                            # Closes added by hand while the feed was stalled
├── hfin_event_study.png                           # Exported 5-panel dashboard chart
├── scripts/
│   └── update_hfin.py                             # Automated daily price updater CLI
├── tests/
│   ├── fixtures/                                  # Frozen 126-day snapshot for the exact-result tests
│   ├── test_updater.py                            # Price updater tests
│   ├── test_live_data.py                          # Sanity checks on the live CSV
│   ├── test_stats.py                              # Return-statistics unit tests
│   ├── test_sqlite.py                             # SQLite storage + query tests
│   └── test_ml.py                                 # Next-day direction model tests (logistic + balanced logistic + random forest)
├── requirements.txt                               # Minimal Python dependencies
├── .gitignore                                     # Clean VCS exclusions
└── README.md                                      # Documentation & usage guide
```

---

## 🗄️ Dataset Schema

The primary dataset file is [`hfin_stock_data.csv`](./hfin_stock_data.csv), stored in reverse chronological order (newest date first):

| Column | Type | Description |
|---|---|---|
| `BUSINESS DATE` | `string (YYYY-MM-DD)` | Trading date in Nepal Standard Time (`Asia/Kathmandu`) |
| `CLOSE PRICE` | `numeric / text` | Finalized closing price (or `MARKET CLOSED` on non-trading days) |
| `HIGH PRICE` | `numeric / text` | Highest intraday traded price |
| `LOW PRICE` | `numeric / text` | Lowest intraday traded price |
| `TOTAL TRADED QUANTITY` | `integer` | Total shares exchanged during the session |
| `TOTAL TRADED VALUE` | `numeric` | Total transaction turnover in NPR |
| `TOTAL TRADES` | `integer` | Total executed trade count |

---

## 🗄️ SQLite Mirror

The dataset can be mirrored into SQLite for SQL queries — no pandas needed:

```bash
python3 hfin_sqlite.py --summary
```

This builds `hfin.db` (gitignored) from `hfin_stock_data.csv` and prints trading days, date range, peak and latest close, plus average close per month. `hfin_sqlite.py` is standard library only (`sqlite3` + `csv`); the CSV stays the source of truth and the database is rebuilt from it at any time. The mirror can also answer how long the worst losing run was: `longest_down_streak()` finds 16 straight down closes, Oct 29 – Nov 30, 2026 — the post-freeze slide from 514.9 toward the 445.0 trough (Dec 8). The mirror image, `longest_up_streak()`, finds 25 straight up closes, Mar 16 – Apr 21, 2026 — the climb from 122.9 to the 1,386 peak. `biggest_moves()` uses the SQL window function `LAG` to compare each day with the one before: the biggest fall was −10.75% on Apr 22, the day after the peak. It skips the jump across the Aug–Sep hole in the data, because that is not a one-day move.

---

## 🤖 ML Baseline — Next-Day Direction

This section uses data through Dec 11. Predict whether tomorrow's close is up or down, from price history and volume only. Features are yesterday's return, the 5-day, 10-day and 20-day mean returns (momentum at three horizons), yesterday's traded-volume change, yesterday's intraday range ((high − low) / close — a volatility proxy), and yesterday's traded-value (turnover) change. Three Scikit-learn models are compared — logistic regression, the same logistic model with `class_weight="balanced"`, and a 200-tree random forest — on a chronological train/test split (first 80% train, last 20% test — no shuffling, this is a time series). The balanced variant is there to test whether the plain model's missed up days are a weighting problem: up days are rare here, so it is pushed to predict up sometimes, and its confusion counts (up days caught vs false up calls) are reported alongside its accuracy.

```bash
pip install -r requirements.txt
python3 hfin_ml.py
```

Result on the frozen snapshot `tests/fixtures/hfin_stock_data_2026-12-11.csv` (126 trading days, 105 samples — the 20-day momentum feature needs 20 prior returns; test window Nov 3 – Dec 11, 2026):

| Model | Test accuracy |
|---|---|
| Logistic regression | 76.2% |
| Balanced logistic (`class_weight="balanced"`) | 52.4% |
| Random forest | 66.7% |
| Persistence ("tomorrow moves like today") | 85.7% |
| Majority (always predict down) | 76.2% |

Honest reading: logistic regression only **ties** the always-down baseline again (76.2% each) — but the test window is only 21 days, mostly down days (only 5 of 21 up: Dec 1, Dec 2, Dec 9, Dec 10 and Dec 11), so a high score here mostly means "predicted down a lot", not skill. The plain model caught none of the 5 up days. The balanced logistic caught 1 of the 5, but it called 6 down days up, so its accuracy fell to 52.4%, far below the always-down baseline: reweighting still buys almost no up-day recall, only false alarms. Persistence scored 85.7% (18/21), the best of the five — the Dec 9–11 three-day up run is exactly what "tomorrow moves like today" gets right, and it is the only thing that changed. The walk-forward check below is the real test of whether the new features helped. One data quirk worth knowing: 2026-06-12 recorded zero traded shares, so its volume change is treated as no change rather than dividing by zero. See `hfin_ml.py` for the split, features, and baselines.

### Walk-forward evaluation

A single split can flatter or damn a model by luck of which weeks land in the test set, so the same comparison is also run as an expanding-window walk-forward: train on the first 40 samples, predict the next 10, grow the training set by 10, repeat — 7 folds, 65 out-of-sample predictions in total.

| Model | Pooled accuracy (65 predictions) |
|---|---|
| Logistic regression | 73.8% |
| Balanced logistic (`class_weight="balanced"`) | 60.0% |
| Random forest | 70.8% |
| Persistence ("tomorrow moves like today") | 76.9% |
| Majority (always predict down) | 76.9% |

Per-fold logistic accuracy swung from 40% to 100% (folds: 60%, 90%, 40%, 90%, 100%, 80%, 40%) — one test window is not the story. The new range and turnover features did not change the walk-forward verdict: logistic sits at 73.8%, still below the always-down baseline, and the forest's single-split score of 66.7% did not survive the seven folds (70.8%). Error analysis: the logistic model still missed **15 of the 15 up days** across the folds — it predicted down on every single one, including the fresh Dec 9–11 up days in fold 7 (Dec 7–11) and the Dec 1–2 up days in fold 6 (Nov 23 – Dec 4). The balanced variant caught 4 of the 15 up days (per-fold: 50%, 80%, 40%, 90%, 30%, 80%, 40%) but made 15 false up calls, so its pooled accuracy stayed at 60.0% — reweighting alone does not fix the miss, it just trades missed up days for false alarms, which says the features do not separate up from down days. There is still **no real signal yet** — daily HFIN moves look close to unpredictable from price, volume, range and turnover history alone on this small sample. See `walk_forward()` and `confusion_counts()` in `hfin_ml.py`.

### Threshold sweep — is there a cut-off that catches up days?

The balanced model outputs a probability of an up day, not just a 0/1 call, so the cut-off can move: predict up when P(up) >= t. On the same 21-day test set:

| Cut-off | Accuracy | Up days caught | False up calls |
|---|---|---|---|
| 0.2 | 23.8% | 5 of 5 | 16 |
| 0.3 | 23.8% | 5 of 5 | 16 |
| 0.4 | 33.3% | 5 of 5 | 14 |
| 0.5 | 52.4% | 1 of 5 | 6 |
| 0.6 | 76.2% | 0 of 5 | 0 |
| 0.7 | 76.2% | 0 of 5 | 0 |
| 0.8 | 76.2% | 0 of 5 | 0 |

There is no cut-off that beats always-down (76.2%) while catching an up day: below 0.5 the model calls almost every day up, at 0.6 and above it never calls up at all. The probabilities do not separate up from down days — the trade-off curve is the evidence. See `threshold_sweep()` and `balanced_logistic_probabilities()` in `hfin_ml.py`.

---

## 🔄 Automated Daily Price Updater

The updater script ([`scripts/update_hfin.py`](./scripts/update_hfin.py)) automatically updates the dataset with verifiable market data.

### Features
- **Strict Symbol & Company Validation:** Verifies symbol `HFIN` and exact name `Hotel Forest Inn Limited`.
- **Timezone Awareness:** Uses `Asia/Kathmandu` (UTC+5:45) for all record dates.
- **Finalization Verification:** Queries market open/closed status and manifest finalization status so intraday snapshots are never recorded as official daily closing prices.
- **Duplicate Prevention:** Detects existing business dates and exits safely without mutating the CSV.
- **Atomic File Writing:** Writes to a temporary buffer before replacing the target file to avoid corruption.

### Usage

**1. Dry-Run (Preview what would change without modifying the file):**
```bash
python3 scripts/update_hfin.py --dry-run
```

**2. Live Update:**
```bash
python3 scripts/update_hfin.py
```

**3. Record Weekend / Public Holiday:**
```bash
# Record today as non-trading / holiday:
python3 scripts/update_hfin.py --holiday

# Or record a specific date:
python3 scripts/update_hfin.py --holiday 2026-10-11
```

---

## 🧪 Running Tests

The test suite requires no third-party test runners and runs directly with Python's built-in `unittest`:

```bash
python3 -m unittest discover tests
```

Tests cover:
- Successful record insertion and header metadata update
- Duplicate date prevention
- Missing HFIN symbol and company name mismatch detection
- Malformed JSON handling
- Price range sanity checks (negative prices, inverted high/low)
- Market-open / unfinalized state protection
- SQLite storage and queries (`hfin_sqlite.py`)
- Next-day direction models: logistic regression + class-weighted ("balanced") logistic + random forest vs persistence and majority baselines (`hfin_ml.py`), with intraday-range and turnover features, plus walk-forward evaluation and missed-up-day error analysis
- Network connection error handling
- Dry-run non-mutation guarantee

---

## 📈 Running the Event Study Analysis

To regenerate the 5-panel analytical dashboard (`hfin_event_study.png`):

```bash
pip install -r requirements.txt
python3 hfin_analysis.py
```

---

## 🌐 Data Sources & Disclaimer

- **Official Source:** [Nepal Stock Exchange (NEPSE)](https://nepalstock.com.np) historical trading records.
- **Automated Feed:** [YONEPSE Public JSON Data Feed](https://shubhamnpk.github.io/yonepse) ([docs](https://shubhamnpk.github.io/yonepse/pages/docs.html)).
  > *Disclaimer: The YONEPSE data feed is a community-maintained third-party scraper feed and is not an official service of NEPSE. The updater cross-checks finalization status and market closure before recording data.*

### ⚠️ Data Freshness (as of Dec 22, 2026)

- **The dataset ends on Dec 14, 2026** (127 trading days). Later closes have not been added yet.
- **The YONEPSE feed stalls.** It stood still at Nov 6, jumped to Dec 9 in mid-December, then stopped again. The daily sync adds nothing while the feed is stale, and the workflow run shows a warning when that happens.
- **Closes from Nov 13 to Dec 14 were added by hand** in the `hfin_backfill_*.csv` batches. Those up to Dec 11 were checked against two sources (StockNepals and HamroShare); no such check is recorded for Dec 14.
- **August and September 2026 are missing**, cause unknown. The fall from 720 to 550.5 across that gap (-23.5%) is counted as one "daily" return, which affects the statistics below.
- **NEPSE has traded Mon-Fri, 11 AM-3 PM, since Apr 6, 2026** (Sun-Thu before).

Batch-by-batch details, holidays and known quirks: [`docs/data-notes.md`](./docs/data-notes.md).

---

## 💡 Key Research Findings

1. **The climb looks like a price limit, not normal trading.** The stock rose on 25 sessions in a row (Mar 16 to Apr 21), and 24 of those rises were about 10% (the other was 15%). On 24 of the 25 it closed at the day's high. In the first nine sessions only about 200 shares a day changed hands, so very little trading set those prices.
2. **The swearing-in did not start the rise.** The price had already gone up 2.1x (122.9 to 262.9) by the last session before Mar 27, and it kept climbing about 10% a day afterwards. The timing fits political optimism, but this data cannot show that politics caused it: there is no comparison with other NEPSE stocks or the index.
3. **Volume arrived at the top.** The busiest day (292,797 shares, Apr 20) was the session before the peak close, and volume stayed high as the price fell. That is what early holders selling to late buyers would look like, but the data does not say who traded.
4. **The average daily return misleads.** It is +1.18% (volatility 5.46%, t = 2.43, p = 0.015, 126 returns), yet the stock has lost 67.6% since its peak: the average comes from the limit-up run. The t-test also assumes independent days, which 25 rises in a row clearly break. Leaving out the Aug-Sep gap return gives +1.38% and 5.01%.

---

## 👤 About

Built as part of my data science portfolio  
**Sushant Singh Thapa** — School of Mathematical Sciences, Tribhuvan University  
📍 Kathmandu, Nepal | 🎯 Building toward Erasmus Mundus EMJM
