"""Tests for hfin_sqlite storage and queries."""

import csv
import sqlite3
import tempfile
import unittest
from pathlib import Path

from hfin_sqlite import (
    SCHEMA,
    biggest_moves,
    load_csv_to_db,
    longest_down_streak,
    longest_up_streak,
    monthly_avg_close,
    summary,
)

FIXTURE_ROWS = [
    {
        "BUSINESS DATE": "2026-03-15",
        "CLOSE PRICE": "122.9",
        "HIGH PRICE": "122.9",
        "LOW PRICE": "110.7",
        "TOTAL TRADED QUANTITY": "140",
        "TOTAL TRADED VALUE": "16688",
        "TOTAL TRADES": "14",
    },
    {
        "BUSINESS DATE": "2026-03-16",
        "CLOSE PRICE": "135.1",
        "HIGH PRICE": "135.1",
        "LOW PRICE": "121.7",
        "TOTAL TRADED QUANTITY": "150",
        "TOTAL TRADED VALUE": "19828",
        "TOTAL TRADES": "15",
    },
    {
        "BUSINESS DATE": "2026-03-17",
        "CLOSE PRICE": "MARKET CLOSED",
        "HIGH PRICE": "WEEKEND",
        "LOW PRICE": "WEEKEND",
        "TOTAL TRADED QUANTITY": "0",
        "TOTAL TRADED VALUE": "0",
        "TOTAL TRADES": "0",
    },
    {
        "BUSINESS DATE": "2026-03-18",
        "CLOSE PRICE": "148.6",
        "HIGH PRICE": "148.6",
        "LOW PRICE": "137.8",
        "TOTAL TRADED QUANTITY": "90",
        "TOTAL TRADED VALUE": "13107",
        "TOTAL TRADES": "9",
    },
]

REPO_ROOT = Path(__file__).resolve().parent.parent
# Frozen copy of the data as of 2026-12-11 (126 trading days); the live CSV grows daily.
SNAPSHOT = REPO_ROOT / "tests" / "fixtures" / "hfin_stock_data_2026-12-11.csv"


class TestLoadCsv(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.csv_path = Path(self.tmp.name) / "fixture.csv"
        self.db_path = Path(self.tmp.name) / "test.db"
        with self.csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(FIXTURE_ROWS[0]))
            writer.writeheader()
            writer.writerows(FIXTURE_ROWS)

    def tearDown(self):
        self.tmp.cleanup()

    def test_skips_market_closed_rows(self):
        stored = load_csv_to_db(self.csv_path, self.db_path)
        self.assertEqual(stored, 3)

    def test_reload_is_idempotent(self):
        load_csv_to_db(self.csv_path, self.db_path)
        stored = load_csv_to_db(self.csv_path, self.db_path)
        self.assertEqual(stored, 3)
        self.assertEqual(summary(self.db_path)["trading_days"], 3)

    def test_summary_and_monthly_average(self):
        load_csv_to_db(self.csv_path, self.db_path)
        stats = summary(self.db_path)
        self.assertEqual(stats["first_date"], "2026-03-15")
        self.assertEqual(stats["last_date"], "2026-03-18")
        self.assertEqual(stats["peak_close"], 148.6)
        self.assertEqual(stats["peak_date"], "2026-03-18")
        self.assertEqual(stats["latest_close"], 148.6)
        monthly = monthly_avg_close(self.db_path)
        self.assertEqual(monthly, [("2026-03", 135.53)])


class TestLongestDownStreak(unittest.TestCase):
    def _load_closes(self, tmp, closes):
        csv_path = Path(tmp) / "streak.csv"
        db_path = Path(tmp) / "streak.db"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "BUSINESS DATE",
                    "CLOSE PRICE",
                    "HIGH PRICE",
                    "LOW PRICE",
                    "TOTAL TRADED QUANTITY",
                    "TOTAL TRADED VALUE",
                    "TOTAL TRADES",
                ]
            )
            for i, close in enumerate(closes):
                writer.writerow(
                    [f"2026-03-{15 + i:02d}", close, close, close, 100, 1000, 1]
                )
        load_csv_to_db(csv_path, db_path)
        return db_path

    def test_finds_longest_run(self):
        # Down, down, up, then down x3: the longest run is the last
        # three days, not the first two.
        with tempfile.TemporaryDirectory() as tmp:
            db_path = self._load_closes(tmp, [100, 90, 80, 85, 70, 60, 50])
            self.assertEqual(
                longest_down_streak(db_path),
                {"days": 3, "start_date": "2026-03-19", "end_date": "2026-03-21"},
            )

    def test_no_down_day_is_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = self._load_closes(tmp, [100, 110, 120])
            self.assertEqual(
                longest_down_streak(db_path),
                {"days": 0, "start_date": None, "end_date": None},
            )


class TestLongestUpStreak(unittest.TestCase):
    def _load_closes(self, tmp, closes):
        csv_path = Path(tmp) / "streak.csv"
        db_path = Path(tmp) / "streak.db"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "BUSINESS DATE",
                    "CLOSE PRICE",
                    "HIGH PRICE",
                    "LOW PRICE",
                    "TOTAL TRADED QUANTITY",
                    "TOTAL TRADED VALUE",
                    "TOTAL TRADES",
                ]
            )
            for i, close in enumerate(closes):
                writer.writerow(
                    [f"2026-03-{15 + i:02d}", close, close, close, 100, 1000, 1]
                )
        load_csv_to_db(csv_path, db_path)
        return db_path

    def test_finds_longest_run(self):
        # Up, up, down, then up x3: the longest run is the last
        # three days, not the first two.
        with tempfile.TemporaryDirectory() as tmp:
            db_path = self._load_closes(tmp, [100, 110, 120, 115, 130, 140, 150])
            self.assertEqual(
                longest_up_streak(db_path),
                {"days": 3, "start_date": "2026-03-19", "end_date": "2026-03-21"},
            )

    def test_no_up_day_is_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = self._load_closes(tmp, [100, 90, 80])
            self.assertEqual(
                longest_up_streak(db_path),
                {"days": 0, "start_date": None, "end_date": None},
            )


class TestBiggestMoves(unittest.TestCase):
    def _db(self, tmp, rows):
        db_path = Path(tmp) / "moves.db"
        with sqlite3.connect(db_path) as conn:
            conn.executescript(SCHEMA)
            conn.executemany("INSERT INTO hfin_prices (business_date, close) VALUES (?, ?)", rows)
        return db_path

    def test_rises_and_falls_biggest_first(self):
        rows = [("2026-03-15", 100), ("2026-03-16", 110), ("2026-03-17", 88), ("2026-03-18", 92.4),
                ("2026-03-19", 87.78)]
        with tempfile.TemporaryDirectory() as tmp:
            moves = biggest_moves(self._db(tmp, rows), top=2)
        self.assertEqual(moves["rises"], [("2026-03-16", 10.0), ("2026-03-18", 5.0)])
        self.assertEqual(moves["falls"], [("2026-03-17", -20.0), ("2026-03-19", -5.0)])

    def test_change_across_a_long_gap_is_not_a_daily_move(self):
        rows = [("2026-07-30", 720), ("2026-10-06", 550), ("2026-10-07", 561)]
        with tempfile.TemporaryDirectory() as tmp:
            moves = biggest_moves(self._db(tmp, rows))
        self.assertEqual(moves, {"falls": [], "rises": [("2026-10-07", 2.0)]})


class TestRealDataset(unittest.TestCase):
    def test_real_csv_loads(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "hfin.db"
            stored = load_csv_to_db(SNAPSHOT, db_path)
            self.assertEqual(stored, 126)
            stats = summary(db_path)
            self.assertEqual(stats["first_date"], "2026-03-15")
            self.assertEqual(stats["last_date"], "2026-12-11")
            self.assertEqual(stats["peak_close"], 1386.0)
            self.assertEqual(stats["peak_date"], "2026-04-21")
            self.assertEqual(stats["latest_close"], 455.1)

    def test_real_csv_longest_down_streak(self):
        # The post-freeze slide: 16 straight down closes, Oct 29 -
        # Nov 30, 2026 (the last leg of the 514.9 -> 454.1 fall; the
        # slide later reached 445.0 on Dec 8, then Dec 9-11 rose
        # to 446.4, 452.1 and 455.1).
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "hfin.db"
            load_csv_to_db(SNAPSHOT, db_path)
            self.assertEqual(
                longest_down_streak(db_path),
                {"days": 16, "start_date": "2026-10-29", "end_date": "2026-11-30"},
            )

    def test_real_csv_longest_up_streak(self):
        # The climb to the peak: 25 straight up closes, Mar 16 -
        # Apr 21, 2026 (122.9 -> 1,386.0). The mirror image of the
        # 16-day down run, and the longest winning run in the
        # dataset by a wide margin.
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "hfin.db"
            load_csv_to_db(SNAPSHOT, db_path)
            self.assertEqual(
                longest_up_streak(db_path),
                {"days": 25, "start_date": "2026-03-16", "end_date": "2026-04-21"},
            )


if __name__ == "__main__":
    unittest.main()
