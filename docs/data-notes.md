# HFIN data notes — provenance, gaps, and quirks

The source of truth is `hfin_stock_data.csv` (newest first). Everything
in this note is about how rows got there, and what is still missing.

## The feed freeze (Nov 6, 2026)

The YONEPSE community feed froze on Nov 6, 2026 (last update 14:59
NPT) — every symbol, not just HFIN. The updater
(`scripts/update_hfin.py`) and the daily GitHub Actions sync are not
broken: the updater's duplicate guard correctly sees Nov 6 already
recorded and adds nothing, so the workflow has nothing to commit.
No live feed has replaced YONEPSE yet.

## The backfill (Nov 13 – Dec 2, 2026)

The 13 missing closes were recovered from two independent sources
that agree exactly on every close: StockNepals
(`stocknepals.com/stock-details/HFIN`) and HamroShare
(`hamroshare.com.np/company/HFIN`). Both match the CSV's Nov 6
anchor row (514.9), and the legacy raw file agrees on
close/high/low/volume for Nov 13, 17, 18, 19, 20 and 24. Merged into
`hfin_stock_data.csv` on Dec 3, 2026 with the repo owner's approval:
106 → 119 trading days, latest close Dec 2, 2026 (460.00).

- Dec 1 (+0.95%) and Dec 2 (+0.35%) were the first back-to-back up
  days since the freeze, after 16 straight down closes (Oct 29 –
  Nov 30).
- Nov 30's total-trades count was never published, so that cell is
  blank — not zero, just unpublished.
- Merged stats (119 days): mean +1.28%/day, volatility 5.62%,
  t = 2.47, p = 0.0133 (still significant); max drawdown 67.2%
  (Apr 21 peak 1,386 → Nov 30 trough 454.1).

## The Dec 3–4 extension (Dec 5, 2026)

Two more closes, verified the same way (StockNepals and HamroShare
agree on close and volume), merged Dec 5: 119 → 121 trading days,
latest close Dec 4, 2026 (454.10).

- Dec 3: close 460.00 (flat, 0.00%), open 460.00, high 472.50,
  low 455.00, volume 5,331, turnover 2,467,201.30. Total trades
  was not published in either readable source, so that cell is
  blank — not zero, just unpublished.
- Dec 4: close 454.10 (−1.28%), open 446.00, high 470.70,
  low 446.00, volume 5,937, turnover 2,706,762.90, 149 trades.
- Merged stats (121 days): mean +1.25%/day, volatility 5.58%,
  t = 2.45, p = 0.0142 (still significant); max drawdown 67.2%
  unchanged; longest down run still 16 days (Oct 29 – Nov 30).

## The Dec 7 extension (Dec 7, 2026)

One more close, verified the same way (StockNepals and HamroShare
agree on close and volume), merged Dec 7: 121 → 122 trading days,
latest close Dec 7, 2026 (452.00).

- Dec 7: close 452.00 (−0.46%), open 450.00, high 460.00,
  low 450.00, volume 9,246, turnover 4,211,732.50, 233 trades.
- Merged stats (122 days): mean +1.24%/day, volatility 5.56%,
  t = 2.44, p = 0.0146 (still significant); max drawdown 67.4%
  (new trough Dec 7, 452.0); longest down run still 16 days
  (Oct 29 – Nov 30).

## The Dec 8 extension (Dec 8, 2026)

One more close, verified the same way (StockNepals and HamroShare
agree on close and volume), merged Dec 8: 122 → 123 trading days,
latest close Dec 8, 2026 (445.00).

- Dec 8: close 445.00 (−1.55%), open 452.00, high 456.00,
  low 445.00, volume 17,292, turnover 7,783,789.40, 278 trades.
- Merged stats (123 days): mean +1.21%/day, volatility 5.54%,
  t = 2.42, p = 0.0157 (still significant); max drawdown 67.9%
  (new trough Dec 8, 445.0); longest down run still 16 days
  (Oct 29 – Nov 30).

## The Dec 9 extension (Dec 9, 2026)

One more close, verified the same way (StockNepals and HamroShare
agree on close and volume), merged Dec 9: 123 → 124 trading days,
latest close Dec 9, 2026 (446.40).

- Dec 9: close 446.40 (+0.31%), open 445.00, high 453.00,
  low 440.50, volume 12,134, turnover 5,427,932.20, 211 trades.
- Merged stats (124 days): mean +1.21%/day, volatility 5.52%,
  t = 2.42, p = 0.0155 (still significant); max drawdown 67.9%
  (trough still Dec 8, 445.0 — Dec 9 closed above it); longest
  down run still 16 days (Oct 29 – Nov 30).

## The Dec 10 extension (Dec 10, 2026)

One more close, verified the same way (StockNepals and HamroShare
agree on close and volume), merged Dec 10: 124 → 125 trading days,
latest close Dec 10, 2026 (452.10).

- Dec 10: close 452.10 (+1.28%), open 440.00, high 462.80,
  low 440.00, volume 11,396, turnover 5,220,225.70, 224 trades.
- Merged stats (125 days): mean +1.21%/day, volatility 5.50%,
  t = 2.44, p = 0.0146 (still significant); max drawdown 67.9%
  (trough still Dec 8, 445.0 — Dec 10 closed above it); longest
  down run still 16 days (Oct 29 – Nov 30). Dec 9–10 were the
  second back-to-back up days since the freeze (after Dec 1–2).

## The Dec 11 extension (Dec 11, 2026)

One more close, verified the same way (StockNepals and HamroShare
agree on close and volume), merged Dec 11: 125 → 126 trading days,
latest close Dec 11, 2026 (455.10).

- Dec 11: close 455.10 (+0.66%), open 452.10, high 464.00,
  low 452.10, volume 13,990, turnover 6,402,799.70, 188 trades.
- Merged stats (126 days): mean +1.20%/day, volatility 5.48%,
  t = 2.45, p = 0.0142 (still significant); max drawdown 67.9%
  (trough still Dec 8, 445.0 — Dec 11 closed above it); longest
  down run still 16 days (Oct 29 – Nov 30). Dec 9–11 were three
  up days in a row.

## The Dec 14 extension (Dec 14, 2026)

One more close merged Dec 14 (from `hfin_backfill_dec14.csv`): 126 → 127
trading days, latest close Dec 14, 2026 (449.00). Unlike the entries above,
this note does not record a two-source check; the figures are the ones in
the CSV.

- Dec 14: close 449.00 (-1.34%), high 453.00, low 448.00, volume 7,219,
  turnover 3,254,527.10, 149 trades.
- Merged stats (127 days, same method as above): mean +1.18%/day,
  volatility 5.46%, t = 2.43, p = 0.0152 (still significant); max drawdown
  67.9% (trough still Dec 8, 445.0 - Dec 14 closed above it). It broke the
  Dec 9-11 run of up days.

## Known gaps and quirks

- **Aug–Sep 2026: no rows.** The core CSV jumps from the summer to
  October. Cause unknown — genuine closure vs collection gap, still
  open.
- **Nov 23, 2026 in the legacy file.** The legacy raw file
  (`Stock Trading of Hotel Forest Inn Limited.csv`) wrongly marked
  Nov 23 as MARKET CLOSED (a Monday labelled WEEKEND). Nov 23 was a
  trading day (close 479); corrected Dec 3 to the verified values.
  The legacy file's turnover figures differ slightly from the
  backfill on Nov 17/19/20/24 — no analysis code reads turnover
  from the legacy file, so this is noted, not fixed.
- **Jun 12, 2026: zero traded shares.** The volume-change feature
  treats it as "no change" rather than dividing by zero (see
  `hfin_ml.py`).
- **Trading week: Mon–Fri, 11 AM–3 PM, since Apr 6, 2026** — not
  Sun–Thu. Nov 9–12 was the Tihar holiday and Nov 14–16 was
  Chhath, which is why those days are missing.

- **Dec 7, 2026: duplicate merge + re-run in history.** The Dec 7
  merge and stats/ML re-run each appear twice in main's history
  (`7c06f9e` + `ce6f25b`, then `3101e4e` + `4bb1900`) with identical
  file contents — the evening check worker and the main agent both
  pushed the same batch within a minute of each other, each on the
  owner's approval tap. The dataset and numbers are unaffected; the
  duplication is history only, not data.
- **Dec 10, 2026: duplicate merge in history (again).** The Dec 10
  merge appears twice in main's history (`717d5b1`, then the
  identical `1a44288` landed between the stats re-run `26bdf14` and
  the up-streak commit `806e5a4`). Same cause as Dec 7: the evening
  check worker had stalled, so the main agent built and pushed the
  batch; the worker later finished its own copy and its merge push
  was approved too. The CSV was verified clean afterwards — 125 rows
  at that point, Dec 10 appearing exactly once. The duplication is
  history only, not data. Since then the division of labour is
  fixed: the worker starts only the first push and the main agent
  continues, so only one merge card is ever waiting.

## What would unblock live data again

- The `nepsepy` client (`pip install nepsepy`) is the candidate live
  source to test — it needs a numeric security id, not the symbol
  (see `security_price_history` / `stock_trading_history`). It has
  not been proven live yet; the test runs on a machine with direct
  internet access to nepalstock.com.np.
- Until then, each new close is a manual verified backfill row, not
  an updater run.
