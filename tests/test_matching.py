"""Matching recall and number normalization tests (Phase 2)."""

import unittest
from datetime import datetime, timedelta, timezone

from matcher.config import ScanConfig
from matcher.core import (Reporter, extract_numbers, find_matches,
                          normalize_for_matching, numbers_compatible, poly_match_text)

QUIET = Reporter(on_log=lambda _m: None)


class NumberNormalizationTests(unittest.TestCase):
    def test_k_suffix_matches_comma_separated_thousands(self):
        self.assertTrue(numbers_compatible("BTC above $100k", "Bitcoin above $100,000"))
        self.assertFalse(numbers_compatible("BTC above $100k", "Bitcoin above $120,000"))

    def test_decimals_match_equivalent_precision_and_reject_different_values(self):
        self.assertTrue(numbers_compatible("CPI above 2.5%", "CPI above 2.50%"))
        self.assertFalse(numbers_compatible("CPI above 2.5%", "CPI above 3.5%"))

    def test_million_and_billion_suffixes(self):
        self.assertTrue(numbers_compatible("Revenue above $1.5M", "Revenue above $1,500,000"))
        self.assertFalse(numbers_compatible("Revenue above $1.5M", "Revenue above $1.5B"))

    def test_direction_guard_rejects_opposite_and_allows_equivalent(self):
        self.assertFalse(numbers_compatible("Inflation above 5%", "Inflation below 5%"))
        self.assertTrue(numbers_compatible("Inflation at least 5%", "Inflation above 5%"))

    def test_year_on_one_side_does_not_clash_but_conflicting_years_do(self):
        self.assertTrue(numbers_compatible("Will BTC exceed $100k in 2026?",
                                           "Bitcoin above $100,000"))
        self.assertFalse(numbers_compatible("Will BTC exceed $100k in 2026?",
                                            "Bitcoin above $100,000 in 2027"))
        # Dollar-prefixed 2026 is a price threshold, not a year.
        nums, years = extract_numbers("ETH above $2026 in 2028")
        self.assertEqual(nums, {2026.0})
        self.assertEqual(years, {2028})

    def test_bps_not_misread_as_billion(self):
        nums, _years = extract_numbers("Fed cuts 25 bps")
        self.assertEqual(nums, {25.0})
        nums_nospace, _ = extract_numbers("Fed cuts 25bps")
        self.assertEqual(nums_nospace, {25.0})

    def test_normalize_strips_future_years_dynamically(self):
        norm = normalize_for_matching("Will Bitcoin hit $100k in 2029?")
        self.assertIn("btc", norm.lower())
        self.assertIn("100000", norm)
        self.assertNotIn("2029", norm)


class MatchingRecallTests(unittest.TestCase):
    def test_find_matches_pairs_100k_with_100000(self):
        end = (datetime.now(timezone.utc) + timedelta(days=30)).isoformat()
        poly = [{"id": "p1", "question": "Will BTC close above $100k in 2026?", "endDate": end}]
        kalshi = [{"ticker": "KXBTC-100K", "title": "Will Bitcoin close above $100,000?",
                   "close_time": end}]
        matches = find_matches(poly, kalshi, ScanConfig(use_llm=False), QUIET)
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0][0]["id"], "p1")
        self.assertEqual(matches[0][1]["ticker"], "KXBTC-100K")

    def test_poly_match_text_enriches_terse_questions_with_event_and_group(self):
        terse = {"question": "Brazil", "events": [{"title": "World Cup Winner"}]}
        self.assertEqual(poly_match_text(terse), "World Cup Winner [Brazil]")
        full = {"question": "Will the Federal Reserve cut rates by 25 bps in December?",
                "events": [{"title": "Fed Decision"}]}
        self.assertEqual(poly_match_text(full), full["question"])


if __name__ == "__main__":
    unittest.main()
