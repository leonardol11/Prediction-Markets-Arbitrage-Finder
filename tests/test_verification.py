"""LLM verification quality and inverted-direction arbitrage tests (Phase 3)."""

import json
import os
import tempfile
import time
import unittest
from unittest.mock import patch

import app as web
from matcher.config import ScanConfig
from matcher.core import (Reporter, ScanResult, _clip_head_tail, _strict_block,
                          find_arbitrage, pair_id, pair_quotes, run_scan,
                          verify_matches_with_llm)
from matcher.sheets import build_sheets
from matcher.verify_cache import VerifyCache

QUIET = Reporter(on_log=lambda _m: None)


def poly_market(mid="p1", question="Will Team A win?", description="", end="2026-12-31T00:00:00Z"):
    return {
        "id": mid, "conditionId": f"0x{mid}", "question": question,
        "description": description, "outcomes": '["Yes", "No"]',
        "clobTokenIds": f'["{mid}-y", "{mid}-n"]', "endDate": end,
        "volume": "50000", "orderMinSize": 5, "feesEnabled": False,
    }


def kalshi_market(ticker="KX-1", title="Will Team B win?", rules_primary="", close="2026-12-31T00:00:00Z"):
    return {
        "ticker": ticker, "event_ticker": f"EV-{ticker}", "title": title,
        "rules_primary": rules_primary, "close_time": close,
        "volume_fp": "50000", "fee_type": "quadratic", "fee_multiplier": 0.0,
    }


def make_book(yes, no, age=0.0):
    return {"yes": list(yes), "no": list(no), "ts": time.time() - age}


class FakeResponse:
    def __init__(self, status_code, body, headers=None, text=None):
        self.status_code = status_code
        self._body = body
        self.headers = headers or {}
        self.text = text if text is not None else json.dumps(body)

    def json(self):
        return self._body


class InvertedPolarityTests(unittest.TestCase):
    def test_inverted_pair_prices_same_named_sides_and_reports_in_sheets(self):
        poly = poly_market(question="Will Team A win?")
        kalshi = kalshi_market(title="Will Team B win?")
        # Poly YES (Team A) = 42c, Kalshi YES (Team B) = 48c -> 90c total -> +10c arb
        pob = {0: make_book(yes=[(0.42, 100)], no=[(0.65, 100)])}
        kob = {0: make_book(yes=[(0.48, 100)], no=[(0.60, 100)])}
        cfg = ScanConfig()
        quotes = pair_quotes(poly, kalshi, pob[0], kob[0], cfg, polarity=-1)
        sides = {(q["a_side"], q["b_side"]) for q in quotes}
        self.assertEqual(sides, {("YES", "YES"), ("NO", "NO")})

        key = pair_id(poly, kalshi)
        arbs = find_arbitrage(
            [(poly, kalshi, {"team"}, 0.95)], [poly], [kalshi], pob, kob, cfg, QUIET,
            pair_polarity={key: -1},
            pair_reason={key: "Exact 2-way complement with no draw."},
        )
        self.assertEqual(len(arbs), 1)
        self.assertEqual((arbs[0]["a_side"], arbs[0]["b_side"]), ("YES", "YES"))
        self.assertEqual(arbs[0]["polarity"], -1)
        self.assertIn("2-way complement", arbs[0]["reason"])

        res = ScanResult(cfg)
        res.poly, res.kalshi = [poly], [kalshi]
        res.matched_poly, res.matched_kalshi = [poly], [kalshi]
        res.matches = [(poly, kalshi, {"team"}, 0.95)]
        res.verified = list(res.matches)
        res.poly_ob, res.kalshi_ob = pob, kob
        res.pair_status[key] = "verified"
        res.pair_polarity[key] = -1
        res.pair_reason[key] = "Exact 2-way complement with no draw."
        res.arbs = arbs

        sheets = {s["key"]: s for s in build_sheets(res)}
        arb_cols = [c["key"] for c in sheets["arbitrage"]["columns"]]
        row = sheets["arbitrage"]["rows"][0]
        self.assertEqual(row[arb_cols.index("buy_poly")], "YES")
        self.assertEqual(row[arb_cols.index("buy_kalshi")], "YES")
        self.assertEqual(row[arb_cols.index("reason")], "Exact 2-way complement with no draw.")

        ver_cols = [c["key"] for c in sheets["verified"]["columns"]]
        vrow = sheets["verified"]["rows"][0]
        self.assertEqual(vrow[ver_cols.index("status")], "Live arb")
        self.assertEqual(vrow[ver_cols.index("reason")], "Exact 2-way complement with no draw.")

    def test_normal_polarity_preserves_opposite_side_pricing(self):
        poly, kalshi = poly_market(), kalshi_market()
        pob = make_book(yes=[(0.42, 100)], no=[(0.65, 100)])
        kob = make_book(yes=[(0.60, 100)], no=[(0.48, 100)])
        quotes = pair_quotes(poly, kalshi, pob, kob, ScanConfig(), polarity=1)
        sides = {(q["a_side"], q["b_side"]) for q in quotes}
        self.assertEqual(sides, {("YES", "NO"), ("NO", "YES")})


class RuleClippingAndCacheTests(unittest.TestCase):
    def test_long_rules_preserve_both_opening_and_closing_clauses(self):
        opening = "OPENING_CRITERIA: Resolves YES if official BLS CPI exceeds 3.0%."
        filler = " Standard methodology details repeated here." * 40
        closing = "CLOSING_VOID_CLAUSE: Market voids if delayed past 2027-01-15 UTC."
        long_desc = f"{opening}{filler} {closing}"
        self.assertGreater(len(long_desc), 1000)

        clipped = _clip_head_tail(long_desc, 700)
        self.assertLessEqual(len(clipped), 700)
        self.assertIn("OPENING_CRITERIA", clipped)
        self.assertIn("CLOSING_VOID_CLAUSE", clipped)

        block = _strict_block(0, poly_market(description=long_desc),
                              kalshi_market(rules_primary=long_desc))
        self.assertIn("OPENING_CRITERIA", block)
        self.assertIn("CLOSING_VOID_CLAUSE", block)

    def test_verify_cache_round_trips_polarity_and_reason_and_invalidates_old_prompt(self):
        poly, kalshi = poly_market(), kalshi_market()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cache.json")
            c1 = VerifyCache.load(path, 30, "model-a", "5")
            c1.put(poly, kalshi, True, 0.92, {"team"}, polarity=-1,
                   reason="Exact complement without draw.")
            self.assertTrue(c1.save())

            c2 = VerifyCache.load(path, 30, "model-a", "5")
            got = c2.get(poly, kalshi)
            self.assertIsNotNone(got)
            self.assertEqual(got["polarity"], -1)
            self.assertEqual(got["reason"], "Exact complement without draw.")

            # Prompt version change invalidates cached entry.
            c_old = VerifyCache.load(path, 30, "model-a", "4")
            self.assertIsNone(c_old.get(poly, kalshi))

            # Invalid polarity in seed is ignored.
            bad_seed = dict(c2.entries)
            k = next(iter(bad_seed))
            bad_seed[k] = {**bad_seed[k], "polarity": 0}
            c3 = VerifyCache.load("", 30, "model-a", "5", seed=bad_seed)
            self.assertIsNone(c3.get(poly, kalshi))


class LlmJsonModeAndValidationTests(unittest.TestCase):
    def test_malformed_polarity_fails_closed_and_json_mode_falls_back(self):
        poly, kalshi = poly_market(), kalshi_market()
        cfg = ScanConfig(groq_api_key="test-key", use_llm=True, llm_budget_seconds=10)
        seen_payloads = []

        def fake_post(_url, headers=None, json=None, timeout=None):
            seen_payloads.append(dict(json))
            if len(seen_payloads) == 1:
                return FakeResponse(400, {"error": "response_format json_object unsupported"},
                                    text="response_format json_object unsupported")
            return FakeResponse(200, {
                "choices": [{"message": {"content": '{"results": ['
                    '{"pair_index": 0, "match": true, "polarity": 0, "confidence": 0.99}]}'}}],
                "usage": {"total_tokens": 100},
            })

        with patch("matcher.core.requests.post", side_effect=fake_post):
            verdicts = verify_matches_with_llm([(poly, kalshi, {"team"}, 0.9)], [], cfg, QUIET)
        self.assertEqual(verdicts, {})
        self.assertEqual(seen_payloads[0].get("response_format"), {"type": "json_object"})
        self.assertNotIn("response_format", seen_payloads[1])

    def test_strict_match_missing_polarity_fails_closed_and_produces_no_arb(self):
        poly = poly_market(question="Will Team A win?")
        kalshi = kalshi_market(title="Will Team B win?")
        pbook = make_book(yes=[(0.42, 100)], no=[(0.42, 100)])
        kbook = make_book(yes=[(0.48, 100)], no=[(0.48, 100)])

        def fake_post(_url, headers=None, json=None, timeout=None):
            return FakeResponse(200, {
                "choices": [{"message": {"content": '{"results": ['
                    '{"pair_index": 0, "match": true, "confidence": 0.95}]}'}}],
                "usage": {"total_tokens": 100},
            })

        with patch("matcher.core.fetch_poly_markets", return_value=[poly]), \
             patch("matcher.core.fetch_kalshi_markets", return_value=[kalshi]), \
             patch("matcher.core.find_matches", return_value=[(poly, kalshi, {"team"}, 0.9)]), \
             patch("matcher.core.fetch_all_orderbooks",
                   return_value=({0: pbook}, {0: kbook})), \
             patch("matcher.core.fetch_kalshi_series_fees", return_value={}), \
             patch("matcher.core.requests.post", side_effect=fake_post):
            res = run_scan(ScanConfig(groq_api_key="test-key", use_llm=True,
                                      use_verify_cache=False), QUIET)
        self.assertEqual(res.verified, [])
        self.assertEqual(res.arbs, [])
        self.assertEqual(res.pair_status, {})

    def test_json_validate_failed_falls_back_and_remembers_across_batches(self):
        p1, k1 = poly_market("p1", "Team A wins?"), kalshi_market("K1", "Team B wins?")
        p2, k2 = poly_market("p2", "Team C wins?"), kalshi_market("K2", "Team D wins?")
        cfg = ScanConfig(groq_api_key="test-key", use_llm=True,
                         groq_batch_size=1, llm_budget_seconds=10)
        seen_payloads = []

        def fake_post(_url, headers=None, json=None, timeout=None):
            seen_payloads.append(dict(json))
            if len(seen_payloads) == 1:
                body = {"error": {"code": "json_validate_failed",
                                  "message": "Failed to generate JSON. Please adjust your prompt."}}
                return FakeResponse(400, body)
            return FakeResponse(200, {
                "choices": [{"message": {"content": '{"results": ['
                    '{"pair_index": 0, "match": true, "polarity": 1, '
                    '"confidence": 0.95, "reason": "Same criteria."}]}'}}],
                "usage": {"total_tokens": 100},
            })

        with patch("matcher.core.requests.post", side_effect=fake_post):
            verdicts = verify_matches_with_llm(
                [(p1, k1, {"team"}, 0.9), (p2, k2, {"team"}, 0.9)], [], cfg, QUIET)
        self.assertEqual(len(verdicts), 2)
        self.assertTrue(all(v["match"] and v["polarity"] == 1 for v in verdicts.values()))
        # First attempt sent response_format; retry and second batch both skipped it.
        self.assertEqual(len(seen_payloads), 3)
        self.assertEqual(seen_payloads[0].get("response_format"), {"type": "json_object"})
        self.assertNotIn("response_format", seen_payloads[1])
        self.assertNotIn("response_format", seen_payloads[2])


class StatelessInvertedRefreshTests(unittest.TestCase):
    def test_scan_to_refresh_preserves_inverted_polarity_and_reason(self):
        poly = poly_market(question="Will Team A win the match?")
        kalshi = kalshi_market(title="Will Team B win the match?")
        pbook = make_book(yes=[(0.42, 100)], no=[(0.65, 100)])
        kbook = make_book(yes=[(0.48, 100)], no=[(0.60, 100)])

        def fake_post(_url, headers=None, json=None, timeout=None):
            return FakeResponse(200, {
                "choices": [{"message": {"content": '{"results": ['
                    '{"pair_index": 0, "match": true, "polarity": -1, '
                    '"confidence": 0.95, "reason": "Exact 2-way complement.", '
                    '"shared_keywords": ["match"]}]}'}}],
                "usage": {"total_tokens": 120},
            })

        def fake_books(pm, km, _cfg, _rep, kalshi_only=None, step=3):
            pob = {i: pbook for i in range(len(pm))}
            kob = {j: kbook for j in range(len(km))
                   if kalshi_only is None or j in kalshi_only}
            return pob, kob

        client = web.app.test_client()
        with patch("matcher.core.fetch_poly_markets", return_value=[poly]), \
             patch("matcher.core.fetch_kalshi_markets", return_value=[kalshi]), \
             patch("matcher.core.find_matches", return_value=[(poly, kalshi, {"match"}, 0.9)]), \
             patch("matcher.core.fetch_all_orderbooks", side_effect=fake_books), \
             patch("matcher.core.fetch_kalshi_series_fees", return_value={}), \
             patch("matcher.core.requests.post", side_effect=fake_post):
            scan_resp = client.post("/api/scan", json={
                "groq_api_key": "test-key", "use_llm": True, "use_verify_cache": False,
            })
            self.assertEqual(scan_resp.status_code, 200)
            events = [json.loads(line[5:]) for line in scan_resp.get_data(as_text=True).splitlines()
                      if line.startswith("data:")]
            payload = next(e for e in events if isinstance(e, dict) and "context" in e)
            self.assertEqual(payload["context"]["polarity"], [-1])
            self.assertEqual(payload["context"]["reason"], ["Exact 2-way complement."])

            # Refresh with updated inverted books (still profitable on YES+YES).
            pbook_ref = make_book(yes=[(0.40, 100)], no=[(0.66, 100)])
            kbook_ref = make_book(yes=[(0.49, 100)], no=[(0.61, 100)])
            with patch("matcher.core.fetch_all_orderbooks",
                       return_value=({0: pbook_ref}, {0: kbook_ref})):
                ref_resp = client.post("/api/refresh", json={"context": payload["context"]})
            self.assertEqual(ref_resp.status_code, 200)
            ref = ref_resp.get_json()
            arb_sheet = next(s for s in ref["sheets"] if s["key"] == "arbitrage")
            cols = [c["key"] for c in arb_sheet["columns"]]
            self.assertEqual(len(arb_sheet["rows"]), 1)
            row = arb_sheet["rows"][0]
            self.assertEqual(row[cols.index("buy_poly")], "YES")
            self.assertEqual(row[cols.index("buy_kalshi")], "YES")
            self.assertEqual(row[cols.index("reason")], "Exact 2-way complement.")


if __name__ == "__main__":
    unittest.main()
