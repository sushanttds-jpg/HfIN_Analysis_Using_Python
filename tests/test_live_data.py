"""Light checks on the live CSV. It grows daily, so no exact counts here."""
import csv
import unittest
from pathlib import Path

LIVE = Path(__file__).resolve().parent.parent / "hfin_stock_data.csv"


class TestLiveData(unittest.TestCase):
    def setUp(self):
        with open(LIVE, newline="") as f:
            self.rows = list(csv.DictReader(f))

    def test_at_least_the_frozen_history(self):
        self.assertGreaterEqual(len(self.rows), 126)

    def test_dates_are_newest_first_and_unique(self):
        dates = [r["BUSINESS DATE"] for r in self.rows]
        self.assertEqual(dates, sorted(dates, reverse=True))
        self.assertEqual(len(dates), len(set(dates)))

    def test_newest_date_not_before_snapshot(self):
        self.assertGreaterEqual(self.rows[0]["BUSINESS DATE"], "2026-12-11")

    def test_prices_are_sane(self):
        for r in self.rows:
            low, high, close = (float(r[k]) for k in ("LOW PRICE", "HIGH PRICE", "CLOSE PRICE"))
            self.assertLessEqual(low, close, r["BUSINESS DATE"])
            self.assertLessEqual(close, high, r["BUSINESS DATE"])


if __name__ == "__main__":
    unittest.main()
