# HFIN — NEPSE Market Analysis & Automated Price Tracking
### Hotel Forest Inn Ltd | Nepal Stock Exchange (NEPSE) | Reliable Market Dataset

A data science analysis and reproducible tracking project for **Hotel Forest Inn Limited (HFIN)** on the Nepal Stock Exchange. This repository maintains a verified historical price dataset and analyzes how market speculation, political events, and thin-float trading dynamics affect stock behavior.

---

## 📊 The Story In Numbers

| Event | Date | Price (NPR) |
|---|---|---|
| Data starts (post-election) | Mar 12, 2026 | 111.8 |
| Balen Shah sworn in (RSP majority) | Mar 29, 2026 | 289.1 |
| Peak price | Apr 21, 2026 | 1,386.0 |
| Consolidated post-correction | Oct 6, 2026 | 550.5 |
| Latest close in dataset | Dec 11, 2026 | 455.1 |
| **Total peak gain** | | **+1,140%** |
| Current correction from peak | | -67.9% |

*The swearing-in was Fri Mar 27, 2026, a NEPSE non-trading day — NPR 289.1 is the close of the first trading session after it (Sun Mar 29).*

---

## 📁 Repository Structure

```
HfIN_Analysis_Using_Python/
├── .github/workflows/
│   ├── daily_stock_sync.yml                       # Scheduled GitHub Actions cron for daily market sync
│   └── ci.yml                                     # Continuous integration (Ruff linting + tests)
├── assets/                                        # Generated charts & reference figures
├── docs/
│   └── about_hfin.md                              # Company background & dataset metadata
├── hfin_stock_data.csv                            # Core historical OHLCV dataset
├── Stock Trading of Hotel Forest Inn Limited.csv  # Legacy raw file (see Data Freshness note)
├── hfin_analysis.py                               # Event study visualization & return analysis script
├── hfin_stats.py                                  # Return statistics (mean, volatility, t-test) — stdlib only
├── hfin_ml.py                                   # Next-day direction models (logistic + balanced logistic + random forest, Scikit-learn)
├── hfin_sqlite.py                                 # SQLite mirror of the dataset + SQL queries — stdlib only
├── hfin_event_study.png                           # Exported 5-panel dashboard chart
├── scripts/
│   └── update_hfin.py                             # Automated daily price updater CLI
├── tests/
│   ├── test_updater.py                            # Comprehensive test suite (unittest)
│   └── test_stats.py                              # Return-statistics unit tests
│   └── test_sqlite.py                             # SQLite storage + query tests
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

This builds `hfin.db` (gitignored) from `hfin_stock_data.csv` and prints trading days, date range, peak and latest close, plus average close per month. `hfin_sqlite.py` is standard library only (`sqlite3` + `csv`); the CSV stays the source of truth and the database is rebuilt from it at any time. The mirror can also answer how long the worst losing run was: `longest_down_streak()` finds 16 straight down closes, Oct 29 – Nov 30, 2026 — the post-freeze slide from 514.9 toward the 445.0 trough (Dec 8). The mirror image, `longest_up_streak()`, finds 25 straight up closes, Mar 16 – Apr 21, 2026 — the climb from 122.9 to the 1,386 peak.

---

## 🤖 ML Baseline — Next-Day Direction

Predict whether tomorrow's close is up or down, from price history and volume only. Features are yesterday's return, the 5-day, 10-day and 20-day mean returns (momentum at three horizons), yesterday's traded-volume change, yesterday's intraday range ((high − low) / close — a volatility proxy), and yesterday's traded-value (turnover) change. Three Scikit-learn models are compared — logistic regression, the same logistic model with `class_weight="balanced"`, and a 200-tree random forest — on a chronological train/test split (first 80% train, last 20% test — no shuffling, this is a time series). The balanced variant is there to test whether the plain model's missed up days are a weighting problem: up days are rare here, so it is pushed to predict up sometimes, and its confusion counts (up days caught vs false up calls) are reported alongside its accuracy.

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

### ⚠️ Data Freshness (as of Dec 5, 2026)

- The YONEPSE feed **froze on Nov 6, 2026 (last update 14:59 NPT)** — every symbol, not just HFIN. No live feed has replaced it yet, so the dataset below Nov 6 comes from a verified backfill, not the updater.
- The updater (`scripts/update_hfin.py`) and the daily GitHub Actions sync are **not broken**: the updater's duplicate guard correctly sees Nov 6 already recorded and adds nothing, so the workflow has nothing to commit.
- **Correction (Nov 29, 2026): NEPSE trades Mon–Fri, 11 AM–3 PM, since Apr 6, 2026** — not Sun–Thu as previously assumed. The Fri Nov 13 and Fri Nov 20 closes are real trading days; Nov 9–12 was the Tihar holiday and Nov 14–16 was Chhath, which is why those days are missing.
- The missing Nov 13 – Dec 2 closes (13 trading days, 514.9 → 460.00, −10.7%) were **verified from two independent sources that agree exactly** (StockNepals and HamroShare; both match the CSV's Nov 6 anchor row), and the legacy `Stock Trading of Hotel Forest Inn Limited.csv` file agrees with them on close/high/low/volume for Nov 13, 17, 18, 19, 20 and 24. Its Nov 23 row wrongly read MARKET CLOSED (a Monday labelled WEEKEND); corrected Dec 3 to the verified close 479 (high 483, low 473, volume 11,224). They were **merged into `hfin_stock_data.csv` on Dec 3, 2026** with the repo owner's approval (106 → 119 trading days). Nov 30's total-trades count was never published, so that cell is blank — not zero, just unpublished. Dec 1 (+0.95%) and Dec 2 (+0.35%) were the first back-to-back up days since the freeze. Dec 3 closed flat at 460.00 (0.00%) and Dec 4 fell to 454.10 (−1.28%); both verified the same way (StockNepals and HamroShare agree on close and volume) and merged Dec 5 (119 → 121 trading days). Merged stats: mean +1.25%/day, volatility 5.58%, t = 2.45, p = 0.0142 — still significant; max drawdown 67.2%. Dec 7 fell to 452.00 (−0.46%), open 450.00, high 460.00, low 450.00, volume 9,246, turnover 4,211,732.50, 233 trades; verified the same way and merged Dec 7 (121 → 122 trading days). Merged stats: mean +1.24%/day, volatility 5.56%, t = 2.44, p = 0.0146 — still significant; max drawdown 67.4% (new trough Dec 7). Dec 8 fell to 445.00 (−1.55%), open 452.00, high 456.00, low 445.00, volume 17,292, turnover 7,783,789.40, 278 trades; verified the same way and merged Dec 8 (122 → 123 trading days). Merged stats: mean +1.21%/day, volatility 5.54%, t = 2.42, p = 0.0157 — still significant; max drawdown 67.9% (new trough Dec 8). Dec 9 rose to 446.40 (+0.31%), open 445.00, high 453.00, low 440.50, volume 12,134, turnover 5,427,932.20, 211 trades; verified the same way and merged Dec 9 (123 → 124 trading days). Merged stats: mean +1.21%/day, volatility 5.52%, t = 2.42, p = 0.0155 — still significant; max drawdown 67.9% (trough still Dec 8, 445.0). Dec 10 rose to 452.10 (+1.28%), open 440.00, high 462.80, low 440.00, volume 11,396, turnover 5,220,225.70, 224 trades; verified the same way and merged Dec 10 (124 → 125 trading days). Merged stats: mean +1.21%/day, volatility 5.50%, t = 2.44, p = 0.0146 — still significant; max drawdown 67.9% (trough still Dec 8, 445.0). Dec 11 rose to 455.10 (+0.66%), open 452.10, high 464.00, low 452.10, volume 13,990, turnover 6,402,799.70, 188 trades; verified the same way and merged Dec 11 (125 → 126 trading days). Merged stats: mean +1.20%/day, volatility 5.48%, t = 2.45, p = 0.0142 — still significant; max drawdown 67.9% (trough still Dec 8, 445.0).
- Next step: the `nepsepy` client remains a candidate live source to test for future daily prices. The Dec 11 step re-ran the stats and ML on 126 trading days — the plain model still missed all 15 walk-forward up days (73.8% vs always-down 76.9%), and the balanced variant still only caught 4 of 15 with 15 false up calls (60.0%): the new day (Dec 11 up, third up day in a row) did not create a signal. Persistence scored 85.7% on the split, again from the Dec 9–11 up run, not a new signal. Full provenance, gaps and quirks: [`docs/data-notes.md`](./docs/data-notes.md).

---

## 💡 Key Research Findings

1. **Pre-Event Speculation:** The stock price surged 2.3× *before* the government was formally sworn in—the market priced political anticipation rather than earnings fundamentals.
2. **Distribution Signal at Peak:** April 20 recorded the highest single-day volume (292,797 shares) right at the price peak, matching a classic institutional distribution pattern into retail momentum buying.
3. **Thin-Float Behavior:** Normal daily trading volume was 10,000–40,000 shares; daily return volatility is 5.48% (full-sample standard deviation over 125 daily returns), confirming thin-float manipulation susceptibility. Largest peak-to-trough drawdown: 67.9% (Apr 21 peak NPR 1,386 → Dec 8 trough NPR 445.0).
4. **Sentiment Driven:** Movement was driven by sentiment surrounding Nepal's first majority government since 1999 rather than changes in hotel revenue or tourism fundamentals.

---

## 👤 About

Built as part of my data science portfolio  
**Sushant Singh Thapa** — School of Mathematical Sciences, Tribhuvan University  
📍 Kathmandu, Nepal | 🎯 Building toward Erasmus Mundus EMJM
