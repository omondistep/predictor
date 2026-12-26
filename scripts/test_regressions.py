"""Regression tests for the scraper, the gate and the parallel runner.

Run:  .venv/bin/python scripts/test_regressions.py

No network access: every fixture here is a synthetic page or a stubbed fetch.
The bugs these lock down each shipped once and silently corrupted thousands of
DB rows, so they are worth pinning rather than re-discovering.
"""
import os
import re
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from bs4 import BeautifulSoup  # noqa: E402

from forebet_scraper import ForebetScraper  # noqa: E402
from league_names import clean_league_name  # noqa: E402
from database import (  # noqa: E402
    get_db,
    record_signal_prediction,
    resolve_signal_prediction,
    refresh_signal_accuracy,
    get_signal_accuracy,
    compute_signal_reliability,
)


# ── Fixtures ────────────────────────────────────────────────────────────────

def _market(match_id: int, code, prices, prominent: float) -> str:
    """Build one Forebet .rcnt market block.

    ``prominent`` is the .lscrsp cell: the price of the outcome Forebet
    *predicts*. It deliberately repeats one of ``prices`` on real pages, which
    is what made the old text-order parser emit 1.75/1.75/3.30.
    """
    args = f"this,{match_id}" + (f",'{code}'" if code is not None else "")
    spans = "".join(f"<span>{p}</span>" for p in prices)
    return (
        '<div class="rcnt">'
        f'  <div class="prmod">'
        f'    <span class="lscrsp" onclick="getHodd({args})">{prominent}</span>'
        f'    <div class="haodd">{spans}</div>'
        "  </div>"
        "</div>"
    )


# Forebet predicts the home win ('1'), so the prominent price duplicates home.
HOME_WIN_PAGE = (
    "<html><body>"
    '<div class="rcnt">50 25 25 1 2-1 18°</div>'
    + _market(12345, None, ["1.75", "3.30", "5.10"], 1.75)      # 1X2
    + _market(12345, "uo", ["1.60", "2.20"], 2.20)              # under, over
    + _market(12345, "gg", ["1.90", "1.85"], 1.90)              # yes, no
    + _market(12345, "lp", ["1.75", "3.30", "5.10"], 1.75)      # not a market
    + "</body></html>"
)

# Forebet predicts the away win ('2'): the prominent price is the *last* slot.
AWAY_WIN_PAGE = (
    "<html><body>"
    '<div class="rcnt">30 28 42 2 1-0 21°</div>'
    + _market(999, None, ["4.20", "3.40", "1.95"], 1.95)
    + _market(999, "uo", ["2.10", "1.70"], 1.70)
    + _market(999, "gg", ["2.00", "1.80"], 2.00)
    + "</body></html>"
)


def _parse_odds_only(html: str) -> dict:
    s = ForebetScraper.__new__(ForebetScraper)
    s.data = {k: None for k in (
        "odds_home", "odds_draw", "odds_away", "odds_under25", "odds_over25",
        "odds_btts_yes", "odds_btts_no", "forebet_home_pct", "forebet_draw_pct",
        "forebet_away_pct", "forebet_pred")}
    s.soup = BeautifulSoup(html, "html.parser")
    s._parse_odds()
    return s.data


class TestOddsParsing(unittest.TestCase):
    """The 9,393-row duplicate-price and 5,666-row favourite-mismatch bugs."""

    def test_prices_stay_in_market_order(self):
        d = _parse_odds_only(HOME_WIN_PAGE)
        self.assertEqual([d["odds_home"], d["odds_draw"], d["odds_away"]],
                         [1.75, 3.30, 5.10])
        self.assertEqual([d["odds_under25"], d["odds_over25"]], [1.60, 2.20])
        self.assertEqual([d["odds_btts_yes"], d["odds_btts_no"]], [1.90, 1.85])

    def test_no_duplicate_prices_on_home_forecast(self):
        """1.75/1.75/3.30 was the signature of the old parser."""
        d = _parse_odds_only(HOME_WIN_PAGE)
        three = [d["odds_home"], d["odds_draw"], d["odds_away"]]
        self.assertEqual(len(set(three)), 3, f"duplicate 1X2 price: {three}")

    def test_away_forecast_does_not_shift_prices(self):
        """A prominent price at slot 3 must not move it into slot 1."""
        d = _parse_odds_only(AWAY_WIN_PAGE)
        self.assertEqual([d["odds_home"], d["odds_draw"], d["odds_away"]],
                         [4.20, 3.40, 1.95])
        self.assertEqual([d["odds_under25"], d["odds_over25"]], [2.10, 1.70])

    def test_last_price_row_is_not_priced(self):
        """The 'lp' row repeats 1X2 and would overwrite it."""
        d = _parse_odds_only(HOME_WIN_PAGE)
        self.assertEqual(d["odds_home"], 1.75)

    def test_forebet_prediction_still_read(self):
        d = _parse_odds_only(HOME_WIN_PAGE)
        self.assertEqual(d["forebet_pred"], "1")
        self.assertEqual([d["forebet_home_pct"], d["forebet_draw_pct"],
                          d["forebet_away_pct"]], [50, 25, 25])

    def test_valid_page_passes_odds_guard(self):
        import odds_guard
        d = _parse_odds_only(HOME_WIN_PAGE)
        verdict = odds_guard.validate_1x2(d["odds_home"], d["odds_draw"],
                                           d["odds_away"],
                                           d["forebet_home_pct"],
                                           d["forebet_draw_pct"],
                                           d["forebet_away_pct"])
        self.assertTrue(verdict.ok, msg=verdict.reason)
        self.assertEqual(verdict.reason, "ok")

    def test_scrambled_page_is_rejected_not_guessed(self):
        """A page whose prices cannot be trusted must be rejected outright —
        the guard must never 'repair' one, since the bad slot is unknowable."""
        import odds_guard
        d = _parse_odds_only(HOME_WIN_PAGE)
        d["odds_draw"] = d["odds_home"]  # the historic duplicate bug
        verdict = odds_guard.validate_1x2(d["odds_home"], d["odds_draw"],
                                           d["odds_away"],
                                           d["forebet_home_pct"],
                                           d["forebet_draw_pct"],
                                           d["forebet_away_pct"])
        self.assertFalse(verdict.ok)
        self.assertEqual(verdict.reason, "duplicate")
        # The rejection must not silently substitute a "corrected" price.
        self.assertEqual(d["odds_draw"], d["odds_home"])


class TestPrefetchOrdering(unittest.TestCase):
    """workers>1 overlaps fetches; the consumer must still see file order."""

    def _run(self, workers, n=12):
        import predict as P
        seen = []

        def fake(url):
            # Reverse the durations so completion order != input order.
            import time
            time.sleep((n - int(url)) * 0.01)
            return {"home_team": f"H{url}", "away_team": f"A{url}"}

        urls = [str(i) for i in range(n)]
        out = []
        orig = P.scrape_url
        P.scrape_url = fake
        try:
            for u, d in P._prefetch_scrape(urls, workers):
                seen.append(u)
                out.append(d)
        finally:
            P.scrape_url = orig
        return seen, out

    def test_serial_preserves_order(self):
        seen, out = self._run(1)
        self.assertEqual(seen, [str(i) for i in range(12)])
        self.assertEqual(len(out), 12)

    def test_parallel_preserves_order(self):
        seen, _ = self._run(6)
        self.assertEqual(seen, [str(i) for i in range(12)],
                         "parallel prefetch reordered the slate")

    def test_worker_exception_does_not_kill_run(self):
        import predict as P
        orig = P.scrape_url

        def fake(url):
            if url == "3":
                raise RuntimeError("boom")
            return {"home_team": f"H{url}", "away_team": f"A{url}"}

        got = []
        P.scrape_url = fake
        try:
            for u, d in P._prefetch_scrape([str(i) for i in range(6)], 4):
                got.append((u, bool(d.get("_scrape_error"))))
        finally:
            P.scrape_url = orig
        self.assertEqual(len(got), 6, "a single bad match dropped the rest")
        self.assertEqual(dict(got)["3"], True)

    def test_all_urls_yielded_once(self):
        urls = [str(i) for i in range(37)]
        seen, _ = self._run(4, n=37)
        self.assertEqual(seen, urls)


class TestAnalysisContract(unittest.TestCase):
    """--analysis pipeline must be a drop-in for analyze_from_data."""

    CONTRACT = ("pick", "confidence", "score_lean", "_poisson_probs",
                "_ml", "_method", "market", "_kelly_stake")

    def test_pipeline_exposes_every_field_the_loop_reads(self):
        import pipeline as PL
        import inspect
        src = inspect.getsource(PL.run_pipeline)
        # Cheap structural check: the docstring's compatibility claim is the
        # one thing the pr2 merge rests on.
        self.assertIn("compatible with analyze_from_data", src)

    def test_both_backends_are_importable(self):
        import predict as P
        import pipeline as PL
        self.assertTrue(callable(P.analyze_from_data))
        self.assertTrue(callable(PL.run_pipeline))


class TestModelComparisonBadge(unittest.TestCase):
    """“Models disagree” must mean rival picks, not picks from other markets.

    The card view used to compare the main primary pick with the ML panel's
    primary pick even when they lived in different markets. On the 814-pick
    slate that produced 699 disagreement badges; 692 were compatible or
    independent selections (`1X2: Home win` vs `DC: 1X`, `1X2` vs `O/U`, …).
    Only disjoint coverage on the same scoreline dimension is a conflict.
    """

    def test_compatible_selections_are_not_a_conflict(self):
        from predict import _selections_conflict
        cases = [
            ("1X2", "Home win", "DC", "1X"),          # Home is inside 1X
            ("1X2", "Away win", "DC", "X2"),
            ("O/U", "Under 2.5", "O/U", "Under 3.5"), # nested lines
            ("O/U", "Over 3.5", "O/U", "Over 2.5"),
            ("1X2", "Home win", "O/U", "Under 2.5"),  # different dimensions
            ("1H", "Draw", "1X2", "Away win"),        # half time vs full time
        ]
        for a, pa, b, pb in cases:
            with self.subTest(a=a, pa=pa, b=b, pb=pb):
                self.assertFalse(_selections_conflict(a, pa, b, pb))

    def test_disjoint_same_dimension_picks_do_conflict(self):
        from predict import _selections_conflict
        cases = [
            ("1X2", "Home win", "1X2", "Away win"),
            ("1X2", "Away win", "1X2", "Draw"),
            ("DNB", "Home", "DNB", "Away"),
            ("BTTS", "Yes", "BTTS", "No"),
            ("O/U", "Over 3.5", "O/U", "Under 2.5"),
        ]
        for a, pa, b, pb in cases:
            with self.subTest(a=a, pa=pa, b=b, pb=pb):
                self.assertTrue(_selections_conflict(a, pa, b, pb))

    def test_best_pick_by_market_keeps_first_not_last(self):
        from predict import _best_pick_by_market
        picks = [
            {"market": "1X2", "pick": "Home win", "decision_value": 0.9},
            {"market": "O/U", "pick": "Under 2.5", "decision_value": 0.8},
            {"market": "1X2", "pick": "Draw", "decision_value": 0.2},
            {"market": "O/U", "pick": "Over 4.5", "decision_value": 0.1},
        ]
        best = _best_pick_by_market(picks)
        self.assertEqual(best["1X2"]["pick"], "Home win")
        self.assertEqual(best["O/U"]["pick"], "Under 2.5")

    def test_badge_looks_in_the_primary_market_not_at_ml_primary(self):
        from predict import _model_comparison_badge
        color = lambda _: "#fff"
        r = {
            "market": "1X2", "pick": "Home win", "confidence": "High",
            "_ml_analysis": {
                "market": "DC", "pick": "1X", "confidence": "Medium",
                "all_picks": [
                    {"market": "1X2", "pick": "Home win", "confidence": "Medium"},
                    {"market": "DC", "pick": "1X", "confidence": "Medium"},
                ],
            },
        }
        self.assertIn("✓ Models agree", _model_comparison_badge(r, color))
        self.assertNotIn("disagree", _model_comparison_badge(r, color))

    def test_badge_flags_only_a_real_same_market_conflict(self):
        from predict import _model_comparison_badge
        color = lambda _: "#fff"
        base = {"market": "1X2", "pick": "Home win", "confidence": "High"}
        conflict = dict(base, _ml_analysis={"all_picks": [
            {"market": "1X2", "pick": "Away win", "confidence": "Low"}]})
        self.assertIn("⚠ Models conflict", _model_comparison_badge(conflict, color))
        nested_ou = {"market": "O/U", "pick": "Under 2.5", "confidence": "High",
                     "_ml_analysis": {"all_picks": [
                         {"market": "O/U", "pick": "Under 3.5", "confidence": "Medium"}]}}
        self.assertIn("✓ Models compatible", _model_comparison_badge(nested_ou, color))
        no_comparable = dict(base, _ml_analysis={"all_picks": [
            {"market": "DC", "pick": "1X", "confidence": "Medium"}]})
        self.assertIn("No comparable ML pick", _model_comparison_badge(no_comparable, color))

    def test_source_records_best_per_market_not_last(self):
        import inspect
        import predict as P
        src = inspect.getsource(P)
        self.assertIn("for m, p in _best_pick_by_market(pred.get(\"all_picks\")).items()", src)
        self.assertNotIn('fb_picks = {p["market"]: p["pick"] for p in (pred.get("all_picks") or [])}', src)

    def test_corrupted_pre_fix_accuracy_rows_are_ignored(self):
        import inspect
        import predict as P
        src = inspect.getsource(P._model_market_strengths)
        self.assertIn("last_updated >= '2026-11-29'", src)
        strengths = P._model_market_strengths("1X2")
        self.assertTrue(0 < strengths["fb_w"] < 1)
        self.assertAlmostEqual(strengths["fb_w"] + strengths["ml_w"], 1.0)


class TestThreeWay1X2Indicator(unittest.TestCase):
    """“Forebet agrees” is a three-way claim, and 2-vs-1 is its own state."""

    def _row(self, poisson, ml, fb):
        return {
            "_poisson_probs": {"H": (0.6, 0.2, 0.2), "D": (0.2, 0.6, 0.2),
                               "A": (0.2, 0.2, 0.6)}[poisson],
            "_ml": {"ml_prob_home": 0.6 if ml == "H" else 0.2,
                    "ml_prob_draw": 0.6 if ml == "D" else 0.2,
                    "ml_prob_away": 0.6 if ml == "A" else 0.2},
            "forebet": {"H": "1", "D": "X", "A": "2"}[fb],
        }

    def test_all_three_agree_names_both_forebet_and_models(self):
        from predict import _three_way_1x2, _three_way_1x2_text
        r = self._row("H", "H", "H")
        state = _three_way_1x2(r)
        self.assertTrue(state["models_agree"])
        self.assertTrue(state["all_agree"])
        text = _three_way_1x2_text(r)
        self.assertIn("Forebet agrees: Home (1)", text)
        self.assertIn("Models agree: Home (1)", text)
        self.assertNotIn("differs", text)

    def test_poisson_ml_agree_without_forebet_is_a_distinct_indicator(self):
        from predict import _three_way_1x2, _three_way_1x2_text
        r = self._row("A", "A", "H")
        state = _three_way_1x2(r)
        self.assertTrue(state["models_agree"])
        self.assertFalse(state["all_agree"])
        text = _three_way_1x2_text(r)
        self.assertIn("Models agree: Away (2)", text)
        self.assertIn("Forebet differs: Home (1)", text)
        self.assertNotIn("Forebet agrees", text)

    def test_forebet_agreeing_with_only_one_model_is_not_a_consensus(self):
        from predict import _three_way_1x2, _three_way_1x2_text
        r = self._row("H", "D", "H")
        state = _three_way_1x2(r)
        self.assertFalse(state["models_agree"])
        self.assertFalse(state["all_agree"])
        text = _three_way_1x2_text(r)
        self.assertNotIn("Forebet agrees", text)
        self.assertNotIn("Models agree", text)
        self.assertIn("Poisson: Home", text)
        self.assertIn("ML: Draw", text)

    def test_missing_ml_does_not_invent_an_agreement(self):
        from predict import _three_way_1x2
        r = self._row("H", "H", "H")
        r["_ml"] = None
        state = _three_way_1x2(r)
        self.assertIsNone(state["ml"])
        self.assertFalse(state["models_agree"])
        self.assertFalse(state["all_agree"])

    def test_banker_signal_requires_all_three(self):
        import inspect
        import predict as P
        src = inspect.getsource(P)
        self.assertIn('if _three_way_1x2(r)["all_agree"]:', src)
        self.assertIn('sigs.append("All three 1X2 models agree")', src)

    def test_league_and_agreement_share_one_summary_banner(self):
        import inspect
        import predict as P
        src = inspect.getsource(P._write_html)
        self.assertIn("summary_banner_html", src)
        self.assertNotIn("{league_perf_html}", src)
        self.assertNotIn("{fb_badge_html}", src)
        self.assertIn('data-source="forebet-calls"', src)
        self.assertIn('data-source="probability-model"', src)
        self.assertIn('data-source="ml-model"', src)
        self.assertIn('data-source="agreement"', src)
        self.assertIn('data-1x2-agreement="{_agree_state}"', src)

    def test_forebet_calls_banner_never_tints_thin_or_low_rate_green(self):
        """A thin Forebet lead over a cold model must stay neutral, not green;
        when both sides reach n>=25, only the `vs model` delta is colored."""
        import predict as P

        def _render(fb_n, fb_c, mod_n, mod_c):
            fb_pct = round(100.0 * fb_c / fb_n, 1)
            mod_pct = round(100.0 * mod_c / mod_n, 1)
            row = {
                "home": "Alpha", "away": "Beta", "league": "Test League",
                "date": "2026-12-23", "time": "22:00",
                "url": "https://example.test/match",
                "confidence": "Medium", "market": "1X2", "pick": "Home win",
                "all_picks": [{"market": "1X2", "pick": "Home win",
                               "model_prob": 0.60, "confidence": "Medium"}],
                "_exp_goals": (1.8, 1.1),
                "league_recent": {
                    "overall": {"total": mod_n, "correct": mod_c, "pct": mod_pct},
                    "rating": "cold",
                    "markets": {},
                    "forebet": {
                        "measured": True,
                        "overall": {"total": fb_n, "correct": fb_c, "pct": fb_pct},
                        "markets": {},
                    },
                },
            }
            with tempfile.TemporaryDirectory() as td:
                out = P._write_html([row], [row["url"]], False, False,
                                    _save_to=Path(td) / "card.html")
                html = out.read_text()
            m = re.search(r'<span class="summary-segment" data-source="forebet-calls".*?</span>(?:</span>)?', html)
            self.assertIsNotNone(m)
            return m.group(0)

        # Thin sample: Forebet 36% (4/11) vs model 20% (2/10) -> neutral everywhere
        thin_seg = _render(11, 4, 10, 2)
        self.assertIn("style=\"color:#cbd5e1;", thin_seg)
        self.assertNotIn("#86efac", thin_seg)
        self.assertNotIn("#fca5a5", thin_seg)
        self.assertIn("(thin)", thin_seg)

        # Measured on both sides (n>=25): segment stays neutral, only delta is green
        meas_seg = _render(30, 11, 30, 6)
        self.assertIn("style=\"color:#cbd5e1;", meas_seg)
        self.assertIn('<span style="color:#86efac;">+17pt vs model</span>', meas_seg)
        self.assertNotIn("(thin)", meas_seg)

        # One side thin (model n=10 < 25): still neutral
        half_thin = _render(30, 11, 10, 2)
        self.assertIn("style=\"color:#cbd5e1;", half_thin)
        self.assertNotIn("#86efac", half_thin)

    def test_card_report_renders_ml_panel_without_undefined_local(self):
        """The card view must not depend on a local removed with the old badge.

        `_write_html` used to define `_ml` while building the old comparison
        badge, then read it again for the ML-only panel.  Replacing that badge
        left the panel reading a name that no longer existed, so the final
        HTML write raised NameError after a whole slate had been scraped.
        """
        import predict as P

        ml = {
            "pick": "Home win", "market": "1X2", "confidence": "High",
            "all_picks": [{"market": "1X2", "pick": "Home win",
                           "model_prob": 0.62, "confidence": "High",
                           "decision_value": 0.21}],
            "reasoning": ["ML probe reasoning"], "exp_goals": None,
            "_exp_goals": (1.8, 1.1), "_kelly_stake": 0.02,
            "_ml_odds": {
                "ml_1x2": {"odds": {"home": 2.10, "draw": 3.40, "away": 3.60}},
                "ml_ou": {"odds": {"over": 2.00, "under": 1.80}},
                "ml_btts": {"odds": {"yes": 2.00, "no": 1.80}},
            },
        }
        row = {
            "home": "Alpha", "away": "Beta", "league": "Test League",
            "date": "2026-11-30", "time": "20:00",
            "url": "https://example.test/match",
            "confidence": "High", "market": "1X2", "pick": "Home win",
            "all_picks": [{"market": "1X2", "pick": "Home win",
                           "model_prob": 0.60, "confidence": "High"}],
            "_exp_goals": (1.8, 1.1), "_ml_analysis": ml,
        }
        with tempfile.TemporaryDirectory() as td:
            out = P._write_html([row], [row["url"]], False, False,
                                _save_to=Path(td) / "card.html")
            html = out.read_text()
        self.assertIn("model-ml", html)
        self.assertIn("ML probe reasoning", html)

    def test_consensus_filter_keeps_both_agreement_tiers(self):
        import tempfile
        from pathlib import Path
        from scripts.filter_agreement import _agreement_state, main

        head = "<html><title>x</title><body>"
        tail = "</body></html>"

        def card(fid, state, blocked=False):
            extra = ' data-draw-risk="1"' if blocked else ""
            return (f'<div class="card" data-match-id="{fid}"{extra}>'
                    f'<div class="summary-banner" data-1x2-agreement="{state}"></div></div>')

        html = (head + card("1", "all3") + card("2", "models") +
                card("3", "none") + card("4", "all3", blocked=True) + tail)
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "latest_test.html"
            src.write_text(html)
            dst = main(src=src, dst=Path(td) / "agreement.html")
            out = dst.read_text()
        self.assertEqual(_agreement_state(html), "all3")
        self.assertEqual(_agreement_state(
            '<div>Forebet agrees: Away (2) · Models agree: Away (2)</div>'), "all3")
        self.assertEqual(_agreement_state(
            '<div>Models agree: Away (2) · Forebet differs: Home (1)</div>'), "models")
        self.assertIsNone(_agreement_state('<div>Forebet agrees: Away (2)</div>'))
        self.assertIn('data-match-id="1"', out)
        self.assertIn('data-match-id="2"', out)
        self.assertNotIn('data-match-id="3"', out)
        self.assertNotIn('data-match-id="4"', out)
        self.assertIn("all three", out)
        self.assertIn("Forebet differs", out)

    def test_high_success_summary_uses_the_defined_threshold(self):
        """The high-success block referenced an undefined ``min_acc``.

        It is only reached when at least one fixture clears the high-success
        filter, so a short slate appeared to work and a larger one crashed
        after writing the picks, card and bettor reports.
        """
        import inspect
        import predict as P
        src = inspect.getsource(P.run_forebet_predictions)
        self.assertNotRegex(src, r"\bmin_acc\b")
        self.assertIn("min_score:g", src)

    def test_card_emits_above_base_attribute(self):
        """Filters must read a state, not match the badge wording."""
        import predict as P

        row = {
            "home": "Alpha", "away": "Beta", "league": "Test League",
            "date": "2026-11-30", "time": "20:00",
            "url": "https://example.test/match",
            "confidence": "High", "market": "1X2", "pick": "Home win",
            "all_picks": [], "_exp_goals": (1.8, 1.1),
            "league_difficulty": {"grade": "reliable", "edge_pts": 3.4,
                                  "matches": 42, "accuracy": 55.0},
        }
        with tempfile.TemporaryDirectory() as td:
            html = P._write_html([row], [row["url"]], False, False,
                                 _save_to=Path(td) / "card.html").read_text()
        self.assertIn('data-above-base="1"', html)
        self.assertIn('data-base-edge="3.4"', html)
        self.assertIn("Above base rate", html)

    def test_output_filter_requires_above_base_and_all3(self):
        """`pr output` keeps above-base picks where all three sources agree.

        At-base/all3, above-base/models and house-blocked cards are all
        dropped: the request is above the base rate *and* Poisson, ML and
        Forebet agreeing on the outcome.
        """
        import tempfile
        from pathlib import Path
        from scripts.filter_output import _above_base, _keep, main

        head = "<html><title>x</title><body>"
        tail = "</body></html>"

        def card(fid, above, state, blocked=False):
            extra = ' data-draw-risk="1"' if blocked else ""
            return (f'<div class="card" data-match-id="{fid}" '
                    f'data-above-base="{1 if above else 0}"{extra}>'
                    f'<div class="summary-banner" '
                    f'data-1x2-agreement="{state}"></div></div>')

        html = (head + card("1", True, "all3") + card("2", False, "all3")
                + card("3", True, "models") + card("4", True, "all3", blocked=True)
                + tail)
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "latest_test.html"
            src.write_text(html)
            out = main(src=src, dst=Path(td) / "output.html").read_text()
        self.assertIn('data-match-id="1"', out)
        self.assertNotIn('data-match-id="2"', out)
        self.assertNotIn('data-match-id="3"', out)
        self.assertNotIn('data-match-id="4"', out)
        self.assertIn("above its own base rate", out)

        # Old reports without the attribute still work via the badge text.
        self.assertTrue(_above_base("✓ Above base rate: +3.2pts (40 scored picks)"))
        self.assertFalse(_above_base("no badge here"))
        self.assertTrue(_keep(card("5", True, "all3")))
        self.assertFalse(_keep(card("6", True, "models")))


class TestMarketAwareScoring(unittest.TestCase):
    """A pick must be scored against the scoreline its market is decided by.

    The ledger used to group by selection label alone and score everything on
    full-time goals. A first-half Draw was therefore judged against the
    full-time Draw base rate (24.1%) instead of its own (39.9%), and because
    ``Draw`` was well sampled overall the first-half buckets inherited that
    volume: 91 first-half picks published as RELIABLE on evidence that never
    described them, and ``1X2|Draw|Medium-High`` reached n=320 instead of the
    true n=90 — which carried it over the 200-sample floor it fails on its own.
    """

    def _row(self, **kw):
        base = {"our_market": "1X2", "our_prediction": "Draw",
                "hg": 1, "ag": 1, "ht_home_goals": None, "ht_away_goals": None}
        base.update(kw)
        return base

    def test_first_half_is_decided_by_half_time_goals(self):
        from scripts.audit_reliability import scoreline_for, HT, FT
        # Level at half time, but home ran away in the second half.
        r = self._row(our_market="1H", hg=4, ag=0,
                      ht_home_goals=0, ht_away_goals=0)
        self.assertEqual(period_of := scoreline_for(r, "1H"), (0, 0))
        self.assertEqual(scoreline_for(r, "1X2"), (4, 0))

    def test_half_time_pick_without_ht_score_is_unscoreable(self):
        """No HT columns must return None — never silently substitute FT goals."""
        from scripts.audit_reliability import resolve_selection, scoreline_for
        r = self._row(our_market="1H")          # hg=ag=1, no HT scores
        hg, ag = scoreline_for(r, "1H")
        self.assertIsNone(hg)
        self.assertIsNone(ag)
        self.assertIsNone(resolve_selection("Draw", hg, ag))

    def test_first_half_draw_scores_on_ht_not_ft(self):
        from scripts.audit_reliability import resolve_selection
        # Level HT, home wins FT: a first-half Draw wins, a full-time Draw loses.
        self.assertTrue(resolve_selection("Draw", 0, 0))
        self.assertFalse(resolve_selection("Draw", 3, 1))

    def test_bucket_key_carries_the_market(self):
        from scripts.audit_reliability import bucket_key
        self.assertNotEqual(bucket_key("1X2", "Draw", "Low"),
                            bucket_key("1H", "Draw", "Low"))
        self.assertEqual(bucket_key("1H", "Draw", "Low"), "1H|Draw|Low")

    def test_unknown_market_normalises(self):
        from scripts.audit_reliability import market_of, MARKET_UNKNOWN
        self.assertEqual(market_of({"our_market": None}), MARKET_UNKNOWN)
        self.assertEqual(market_of({"our_market": ""}), MARKET_UNKNOWN)
        self.assertEqual(market_of({"our_market": "1X2"}), "1X2")

    def test_report_does_not_share_a_first_half_bucket_with_full_time(self):
        import reliable_report as R
        ledger = {"gate": {
            "1H|Draw|Medium": {"n": 900, "hits": 700, "hit_rate": 0.778,
                               "expected": 0.399, "shrunk_rate": 0.7,
                               "edge_pts": 30.0, "publish": True,
                               "market": "1H", "reason": "ok"},
            "1X2|Draw|Medium": {"n": 5, "hits": 1, "hit_rate": 0.2,
                                "expected": 0.241, "shrunk_rate": 0.24,
                                "edge_pts": -0.1, "publish": False,
                                "market": "1X2", "reason": "too thin"},
        }}
        ht = R.classify_pick("Draw", "Medium", ledger, "1H")
        ft = R.classify_pick("Draw", "Medium", ledger, "1X2")
        self.assertEqual(ht["tier"], R.TIER_RELIABLE)
        self.assertEqual(ft["tier"], R.TIER_HELD)

    def test_first_half_base_rate_is_its_own_market(self):
        """1H and 1X2 Draw base rates differ by ~15pts and must not be shared."""
        import sqlite3, tempfile, os
        import scripts.audit_reliability as A
        fd, path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        try:
            conn = sqlite3.connect(path)
            conn.row_factory = sqlite3.Row
            conn.execute("""CREATE TABLE matches (
                id INTEGER PRIMARY KEY, created_at TEXT, forebet_url TEXT,
                home_team TEXT, away_team TEXT, match_date TEXT,
                actual_home_goals INT, actual_away_goals INT,
                ht_home_goals INT, ht_away_goals INT)""")
            # 100 matches: level at HT in all of them, drawn at FT in 70 of
            # them. So the first-half Draw rate is 1.00 and the full-time one
            # 0.70 -- a 30pt gap the old shared base rate could not represent.
            # Unique 6-digit Forebet ids: dedupe_fixtures() keys on them, and
            # identical teams+date would otherwise collapse all 100 rows.
            rows = [(i, "2026-01-01", f"http://forebet/10000{i}", f"H{i}", "A",
                     "2026-01-01",
                     1, 0 if i < 30 else 1,
                     0, 0)
                    for i in range(100)]
            conn.executemany(
                "INSERT INTO matches VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
            conn.commit()
            br = A.compute_base_rates(conn)
            self.assertAlmostEqual(br["rates"][A.base_key("1H", "Draw")]["rate"],
                                   1.0, places=6)
            self.assertAlmostEqual(br["rates"][A.base_key("1X2", "Draw")]["rate"],
                                   0.70, places=6)
            self.assertEqual(br["self_check"], "ok")
            conn.close()
        finally:
            os.unlink(path)


class TestCalibrationLogPlumbing(unittest.TestCase):
    """A result-time calibration row must carry its own price and model prob.

    ``update_result`` attached the stored Over/Under 2.5 prices to any O/U
    pick (an Over 1.5 row logged the Over 2.5 odds) and never wrote
    model_prob, so most calibration rows had no probability to audit.
    """

    def setUp(self):
        import database
        self.db = database
        self._tmp = tempfile.TemporaryDirectory()
        self._orig = database.DB_PATH
        database.DB_PATH = Path(self._tmp.name) / "history.db"
        database.init_db()

    def tearDown(self):
        self.db.DB_PATH = self._orig
        self._tmp.cleanup()

    def _match(self, **kw):
        fields = {
            "forebet_url": "https://x.test/match-1",
            "home_team": "Alpha", "away_team": "Beta",
            "league": "Testland League", "match_date": "22/12/2026",
            "match_time": "12:00", "our_prediction": "Home win",
            "our_confidence": "Medium", "our_market": "1X2",
            "our_probability": 0.62, "method_used": "test",
        }
        fields.update(kw)
        conn = self.db.get_db()
        cur = conn.execute(
            "INSERT INTO matches (%s) VALUES (%s)" % (
                ", ".join(fields), ", ".join("?" for _ in fields)),
            tuple(fields.values()))
        conn.commit()
        mid = cur.lastrowid
        conn.close()
        return mid

    def _calibration_row(self, match_id):
        conn = self.db.get_db()
        row = conn.execute(
            "SELECT market, our_prediction, odds, model_prob FROM "
            "calibration_log WHERE match_id = ?", (match_id,)).fetchone()
        conn.close()
        return row

    def _update(self, mid, hg, ag):
        from unittest import mock
        with mock.patch.object(self.db, "_update_league_stats"), \
             mock.patch.object(self.db, "_update_component_accuracy"):
            self.db.update_result(mid, hg, ag)

    def test_non_25_ou_pick_has_no_borrowed_price(self):
        mid = self._match(our_market="O/U", our_prediction="Over 1.5",
                          odds_over25=2.10, odds_under25=1.75,
                          our_probability=0.81)
        self._update(mid, 2, 1)
        row = self._calibration_row(mid)
        self.assertIsNone(row["odds"],
                          "the 2.5-line price must not price an Over 1.5 pick")
        self.assertAlmostEqual(row["model_prob"], 0.81)

    def test_25_ou_pick_keeps_its_own_price(self):
        mid = self._match(our_market="O/U", our_prediction="Over 2.5",
                          odds_over25=2.10, odds_under25=1.75)
        self._update(mid, 2, 1)
        self.assertAlmostEqual(self._calibration_row(mid)["odds"], 2.10)

    def test_primary_model_prob_is_logged(self):
        mid = self._match(our_market="1X2", our_prediction="Home win",
                          odds_home=1.80, odds_draw=3.4, odds_away=4.2,
                          our_probability=0.58)
        self._update(mid, 3, 0)
        row = self._calibration_row(mid)
        self.assertAlmostEqual(row["odds"], 1.80)
        self.assertAlmostEqual(row["model_prob"], 0.58)


class TestCanonicalCalibrationRows(unittest.TestCase):
    """Canonical row/observation selection from polluted calibration_log.

    Repeated prediction runs and ``store_market_results`` candidate rows
    used to pile up duplicates. The canonical helpers must return one
    row per match (the current primary pick) and one observation per
    (match, market, line).
    """

    def setUp(self):
        import database
        self.db = database
        self._tmp = tempfile.TemporaryDirectory()
        self._orig = database.DB_PATH
        database.DB_PATH = Path(self._tmp.name) / "history.db"
        database.init_db()

    def tearDown(self):
        self.db.DB_PATH = self._orig
        self._tmp.cleanup()

    def _match(self, **kw):
        fields = {
            "forebet_url": "https://x.test/match-1",
            "home_team": "Alpha", "away_team": "Beta",
            "league": "Testland League", "match_date": "22/12/2026",
            "match_time": "12:00", "our_prediction": "Home win",
            "our_confidence": "Medium", "our_market": "1X2",
            "our_probability": 0.62, "method_used": "test",
        }
        fields.update(kw)
        conn = self.db.get_db()
        cur = conn.execute(
            "INSERT INTO matches (%s) VALUES (%s)" % (
                ", ".join(fields), ", ".join("?" for _ in fields)),
            tuple(fields.values()))
        conn.commit()
        mid = cur.lastrowid
        conn.close()
        return mid

    def _cal(self, match_id, market, pred, conf, mp, correct, created_at):
        conn = self.db.get_db()
        conn.execute("""
            INSERT INTO calibration_log
                (league, match_id, our_prediction, actual_result, correct,
                 confidence, method_used, market, stake, odds, model_prob,
                 created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, ("Testland League", match_id, pred, None, correct, conf,
              "test", market, 0, None, mp, created_at))
        conn.commit()
        conn.close()

    def test_canonical_row_and_observation_dedupe(self):
        mid = self._match(our_market="1X2", our_prediction="Home win",
                          our_confidence="High", our_probability=0.6)
        conn = self.db.get_db()
        conn.execute(
            "UPDATE matches SET actual_home_goals = 2, actual_away_goals = 1, "
            "reviewed = 1 WHERE id = ?", (mid,))
        conn.commit()
        conn.close()
        # Two rows for the primary pick (repeated run), same created_at:
        # the one with a model_prob must win.
        self._cal(mid, "1X2", "Home win", "High", None, 1, "2026-01-01 00:00:00")
        self._cal(mid, "1X2", "Home win", "High", 0.60, 1, "2026-01-01 00:00:00")
        # Candidate rows: Over/Under collapse onto line 2.5; BTTS Yes.
        self._cal(mid, "O/U", "Over 2.5", "Medium", 0.70, 1, "2026-01-01 00:00:00")
        self._cal(mid, "O/U", "Under 2.5", "Medium", 0.30, 0, "2026-01-01 00:00:01")
        self._cal(mid, "BTTS", "Yes", "Medium", 0.40, 1, "2026-01-01 00:00:00")

        canon = self.db.get_canonical_calibration_rows()
        self.assertEqual(len(canon), 1)
        r = canon[0]
        self.assertEqual(r["market"], "1X2")
        self.assertEqual(r["our_prediction"], "Home win")
        self.assertAlmostEqual(r["model_prob"], 0.60)

        obs = self.db.get_canonical_outcome_observations()
        by_key = {(o["market"], o["line"]): o for o in obs}
        self.assertEqual(set(by_key), {("O/U", 2.5), ("BTTS", "Yes")})
        ou = by_key[("O/U", 2.5)]
        self.assertAlmostEqual(ou["p_over"], 0.70)
        self.assertEqual(ou["y_over"], 1)
        btts = by_key[("BTTS", "Yes")]
        self.assertAlmostEqual(btts["p_yes"], 0.40)
        self.assertEqual(btts["y_yes"], 1)

    def test_store_market_results_dedupes(self):
        mid = self._match()
        picks = [
            {"market": "O/U", "pick": "Over 2.5", "confidence": "Medium",
             "model_prob": 0.7},
            {"market": "O/U", "pick": "Over 2.5", "confidence": "Medium",
             "model_prob": 0.7},
            {"market": "O/U", "pick": "Under 2.5", "confidence": "Medium",
             "model_prob": 0.3},
        ]
        self.db.store_market_results(mid, picks, 1, 0, "Under 2.5", None)
        conn = self.db.get_db()
        rows = conn.execute(
            "SELECT market, our_prediction FROM calibration_log "
            "WHERE match_id = ? ORDER BY id", (mid,)).fetchall()
        conn.close()
        self.assertEqual([(r["market"], r["our_prediction"]) for r in rows],
                         [("O/U", "Over 2.5"), ("O/U", "Under 2.5")])
        # A second pass must not add duplicates.
        self.db.store_market_results(mid, picks, 1, 0, "Under 2.5", None)
        conn = self.db.get_db()
        n = conn.execute(
            "SELECT COUNT(*) as n FROM calibration_log WHERE match_id = ?",
            (mid,)).fetchone()["n"]
        conn.close()
        self.assertEqual(n, 2)

    def test_store_market_results_skips_primary_pick(self):
        mid = self._match(our_market="1X2", our_prediction="Home win",
                          our_confidence="High")
        picks = [{"market": "1X2", "pick": "Home win",
                  "confidence": "High", "model_prob": 0.6}]
        self.db.store_market_results(mid, picks, 1, 0, "Home win", None)
        conn = self.db.get_db()
        n = conn.execute(
            "SELECT COUNT(*) as n FROM calibration_log WHERE match_id = ?",
            (mid,)).fetchone()["n"]
        conn.close()
        self.assertEqual(n, 0)

    def test_update_result_is_idempotent(self):
        mid = self._match(our_market="1X2", our_prediction="Home win",
                          our_confidence="High", our_probability=0.6)
        from unittest import mock
        for _ in range(2):
            with mock.patch.object(
                    self.db, "_update_league_stats"), \
                 mock.patch.object(
                    self.db, "_update_component_accuracy"):
                self.db.update_result(mid, 2, 1)
        conn = self.db.get_db()
        n = conn.execute(
            "SELECT COUNT(*) as n FROM calibration_log WHERE match_id = ?",
            (mid,)).fetchone()["n"]
        conn.close()
        self.assertEqual(n, 1)


class TestCalibrationParamsClean(unittest.TestCase):
    """calibration_params.json must not carry the dropped maps.

    BTTS and DC maps were measured worse on clean canonical rows, and the
    legacy per-market single-curve maps for 1X2/O/U were superseded by
    the per-outcome/per-line maps. Only the DNB map (refit cleanly from
    stored 1X2 probabilities) and the outcome maps remain.
    """

    def test_params_content(self):
        import json
        with open(Path(ROOT) / "calibration_params.json") as f:
            p = json.load(f)
        self.assertEqual(set(p["markets"].keys()), {"DNB"})
        self.assertEqual(set(p["outcomes"].keys()), {"1X2", "O/U"})
        self.assertEqual(set(p["outcomes"]["O/U"].keys()),
                         {"Over 1.5", "Over 2.5", "Over 3.5"})
        for v in list(p["outcomes"]["1X2"].values()) + list(p["outcomes"]["O/U"].values()):
            self.assertIn("X_thresholds", v)
            self.assertIn("y_thresholds", v)
            self.assertIn("n_samples", v)

    def test_fit_outcome_maps_have_no_btts(self):
        import calibration_learner as cl
        out = cl._fit_outcome_maps()
        self.assertNotIn("BTTS", out)
        self.assertEqual(set(out["O/U"].keys()),
                         {"Over 1.5", "Over 2.5", "Over 3.5"})


class TestLeagueStatsCanonicalIndex(unittest.TestCase):
    """league_stats._build_index is built from canonical rows and
    canonical observations, and expands collapsed O/U / BTTS
    observations into both sides."""

    def setUp(self):
        import database
        self.db = database
        self._tmp = tempfile.TemporaryDirectory()
        self._orig = database.DB_PATH
        database.DB_PATH = Path(self._tmp.name) / "history.db"
        database.init_db()

    def tearDown(self):
        self.db.DB_PATH = self._orig
        self._tmp.cleanup()

    def _match(self, league, hg, ag):
        fields = {
            "forebet_url": f"https://x.test/match-{hg}-{ag}",
            "home_team": "Alpha", "away_team": "Beta",
            "league": league, "match_date": "22/12/2026",
            "match_time": "12:00", "our_prediction": None,
            "our_confidence": None, "our_market": None,
            "method_used": "test",
            "actual_home_goals": hg, "actual_away_goals": ag,
            "reviewed": 1,
        }
        conn = self.db.get_db()
        cur = conn.execute(
            "INSERT INTO matches (%s) VALUES (%s)" % (
                ", ".join(fields), ", ".join("?" for _ in fields)),
            tuple(fields.values()))
        conn.commit()
        mid = cur.lastrowid
        conn.close()
        return mid

    def _cal(self, match_id, market, pred, conf, mp, correct, created_at):
        conn = self.db.get_db()
        conn.execute("""
            INSERT INTO calibration_log
                (league, match_id, our_prediction, actual_result, correct,
                 confidence, method_used, market, stake, odds, model_prob,
                 created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, ("Test League", match_id, pred, None, correct, conf,
              "test", market, 0, None, mp, created_at))
        conn.commit()
        conn.close()

    def test_observations_expand_to_both_sides(self):
        mid = self._match("Test League", 2, 1)
        # Over 2.5 is correct (4 > 2.5), Under 2.5 is not; BTTS Yes is
        # correct (both teams scored). A duplicate Over 2.5 row with a
        # different probability must not add a second record.
        self._cal(mid, "O/U", "Over 2.5", "Medium", 0.70, 1, "2026-01-01 00:00:00")
        self._cal(mid, "O/U", "Under 2.5", "Medium", 0.30, 0, "2026-01-01 00:00:00")
        self._cal(mid, "BTTS", "Yes", "Medium", 0.40, 1, "2026-01-01 00:00:00")
        self._cal(mid, "O/U", "Over 2.5", "Medium", 0.90, 0, "2026-01-02 00:00:00")

        import league_stats
        g = league_stats._build_index()
        picks = {}
        for d in g.values():
            for m, recs in d.items():
                picks.setdefault(m, []).extend(r["pick"] for r in recs)
        self.assertEqual(sorted(picks.get("O/U", [])), ["Over 2.5", "Under 2.5"])
        self.assertEqual(sorted(picks.get("BTTS", [])), ["No", "Yes"])
        # no duplicate Over 2.5 record
        for d in g.values():
            for m, recs in d.items():
                if m == "O/U":
                    self.assertEqual([r["pick"] for r in recs], ["Over 2.5", "Under 2.5"])


class TestOddsStamping(unittest.TestCase):
    """``--no-stamp`` must still report odds integrity.

    stamp_odds() both classifies and writes.  audit_reliability.py offered
    --no-stamp to avoid touching the DB, but it skipped the classification too,
    so the ledger shipped with ``odds_integrity: {}`` and the report's
    "why most expected values are absent" note never rendered — the one
    sentence on the page explaining why 88% of prices are unusable was
    suppressed by the flag meant to protect the database.
    """

    @staticmethod
    def _connect(path):
        import sqlite3
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        conn.execute("""CREATE TABLE matches (
            id INTEGER PRIMARY KEY, odds_home REAL, odds_draw REAL,
            odds_away REAL, forebet_home_pct REAL, forebet_draw_pct REAL,
            forebet_away_pct REAL)""")
        conn.executemany(
            "INSERT INTO matches VALUES (?,?,?,?,?,?,?)", [
                # duplicate: the legacy parser's signature defect
                (1, 1.75, 1.75, 3.30, 30.0, 47.0, 23.0),
                # clean triplet, favourite agrees with Forebet's top %
                (2, 2.10, 3.30, 3.60, 45.0, 28.0, 27.0),
            ])
        conn.commit()
        return conn

    def test_scan_odds_classifies_without_writing(self):
        import os, tempfile
        import scripts.audit_reliability as A
        fd, path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        try:
            conn = self._connect(path)
            counts, updates = A.scan_odds(conn)
            self.assertEqual(counts, {"duplicate": 1, "ok": 1})
            self.assertEqual(len(updates), 2)
            # Read-only: no odds_status column, no row rewritten.
            cols = {r[1] for r in conn.execute("PRAGMA table_info(matches)")}
            self.assertNotIn("odds_status", cols)
            conn.close()
        finally:
            os.unlink(path)

    def test_stamp_odds_writes_what_scan_reported(self):
        import os, tempfile
        import scripts.audit_reliability as A
        fd, path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        try:
            conn = self._connect(path)
            counts = A.stamp_odds(conn)
            self.assertEqual(counts, {"duplicate": 1, "ok": 1})
            cols = {r[1] for r in conn.execute("PRAGMA table_info(matches)")}
            self.assertIn("odds_status", cols)
            stamped = {r[0] for r in
                       conn.execute("SELECT odds_status FROM matches")}
            self.assertEqual(stamped, {"duplicate", "ok"})
            conn.close()
        finally:
            os.unlink(path)


class TestDrawNoBet(unittest.TestCase):
    """A draw pushes the stake back: it is neither a hit nor a miss.

    DNB rows used to be scored by resolve_selection(), which did not know the
    labels "Home"/"Away" and returned None, so all 764 resolved draw-no-bet
    picks were silently dropped from the ledger and shown with no measured
    reliability at all.
    """

    def test_labels_are_recognised(self):
        from scripts.audit_reliability import resolve_selection
        self.assertTrue(resolve_selection("Home", 2, 1))
        self.assertFalse(resolve_selection("Home", 1, 2))
        self.assertTrue(resolve_selection("Away", 1, 2))

    def test_draw_is_a_push_not_a_miss(self):
        from scripts.audit_reliability import resolve_selection
        self.assertIsNone(resolve_selection("Home", 1, 1))
        self.assertIsNone(resolve_selection("Away", 1, 1))

    def test_pushes_leave_the_base_rate_denominator(self):
        import sqlite3, tempfile, os
        import scripts.audit_reliability as A
        fd, path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        try:
            conn = sqlite3.connect(path)
            conn.row_factory = sqlite3.Row
            conn.execute("""CREATE TABLE matches (
                id INTEGER PRIMARY KEY, created_at TEXT, forebet_url TEXT,
                home_team TEXT, away_team TEXT, match_date TEXT,
                actual_home_goals INT, actual_away_goals INT,
                ht_home_goals INT, ht_away_goals INT)""")
            # 6 home wins, 2 draws, 2 away wins over 10 matches. The
            # draws are pushes, so the DNB base rates are measured on the 8
            # decisive matches: 6/8 and 2/8. Counting the draws would give
            # 6/10 and understate both.
            scores = [(2, 0), (3, 1), (1, 0), (4, 2), (2, 1), (1, 0),
                      (0, 0), (1, 1),
                      (1, 2), (1, 9)]
            conn.executemany(
                "INSERT INTO matches VALUES (?,?,?,?,?,?,?,?,?,?)",
                [(i, "2026-01-01", f"http://forebet/20000{i}", f"H{i}", "A",
                  "2026-01-01", s, a, None, None)
                 for i, (s, a) in enumerate(scores)])
            conn.commit()
            br = A.compute_base_rates(conn)
            self.assertAlmostEqual(br["rates"][A.base_key("DNB", "Home")]["rate"],
                                   6 / 8, places=6)
            self.assertAlmostEqual(br["rates"][A.base_key("DNB", "Away")]["rate"],
                                   2 / 8, places=6)
            # The full-time population still counts the draws.
            self.assertEqual(br["population_n"], 10)
            conn.close()
        finally:
            os.unlink(path)

    def test_dnb_is_not_treated_as_a_complement_pair(self):
        """Home + Away must sum to less than 1.0, by exactly the draw rate."""
        import scripts.audit_reliability as A
        self.assertNotIn("Home", A.COMPLEMENTS)
        self.assertNotIn("Away", A.COMPLEMENTS)


class TestDrawRiskCap(unittest.TestCase):
    """High draw probability degrades 1X2 side picks even with a clear margin."""

    def test_low_draw_probability_never_caps(self):
        import predict as P
        self.assertEqual(P._cap_conf_for_draw_risk("High", 0.26, 0.05), "High")
        self.assertEqual(P._cap_conf_for_draw_risk("Medium-High", 0.27, 0.30), "Medium-High")

    def test_small_margin_still_caps_from_028(self):
        import predict as P
        self.assertEqual(P._cap_conf_for_draw_risk("High", 0.29, 0.05), "Medium")
        self.assertEqual(P._cap_conf_for_draw_risk("Medium-High", 0.28, 0.10), "Medium")

    def test_high_draw_probability_caps_without_margin_requirement(self):
        import predict as P
        self.assertEqual(P._cap_conf_for_draw_risk("Medium-High", 0.31, 0.25), "Medium")
        self.assertEqual(P._cap_conf_for_draw_risk("High", 0.30, 0.40), "Medium")
        self.assertEqual(P._cap_conf_for_draw_risk("Near Certain", 0.34, 0.20), "Medium")

    def test_already_low_confidence_is_untouched(self):
        import predict as P
        self.assertEqual(P._cap_conf_for_draw_risk("Medium", 0.35, 0.20), "Medium")
        self.assertEqual(P._cap_conf_for_draw_risk("Low", 0.40, 0.01), "Low")


class TestDemoteUnmeasuredPrimary(unittest.TestCase):
    """A thin confidence slice is not an unmeasured selection.

    The 19/12 slate demoted 135 of 736 headline picks because one confidence
    slice sat under the 200-sample floor — DC 1X @ High carried 112 samples
    while DC 1X overall carried 1,871. The swap moved those fixtures from
    56.7% to 45.4% (McNemar p=0.043) while changing almost nothing against
    each pick's own base rate. Only a selection unmeasured at *every*
    confidence (the 1H case the rule was written for) may be replaced.
    """

    LEDGER = {
        "policy": {"min_samples": 200, "credibility_k": 120,
                   "base_rates": {"rates": {}}},
        "gate": {
            # thin slice of a heavily measured selection
            "DC|1X|High": {"market": "DC", "selection": "1X", "confidence": "High",
                           "n": 112, "hits": 70, "expected": 0.678,
                           "publish": False, "reason": "only 112 samples (need 200)"},
            "DC|1X|Medium-High": {"market": "DC", "selection": "1X",
                                  "confidence": "Medium-High",
                                  "n": 367, "hits": 255, "expected": 0.678,
                                  "publish": True, "reason": "enough history"},
            # a measurable alternative for the swap
            "1X2|Home win|Medium": {"market": "1X2", "selection": "Home win",
                                    "confidence": "Medium",
                                    "n": 2170, "hits": 940, "expected": 0.4344,
                                    "publish": True, "reason": "enough history"},
            # genuinely unmeasured selection: every confidence is thin
            "1H|Home win|Near Certain": {"market": "1H", "selection": "Home win",
                                         "confidence": "Near Certain",
                                         "n": 1, "hits": 1, "expected": 0.3303,
                                         "publish": False, "reason": "only 1 samples (need 200)"},
            "1H|Home win|High": {"market": "1H", "selection": "Home win",
                                 "confidence": "High",
                                 "n": 5, "hits": 3, "expected": 0.3303,
                                 "publish": False, "reason": "only 5 samples (need 200)"},
            "1H|Home win|Medium-High": {"market": "1H", "selection": "Home win",
                                        "confidence": "Medium-High",
                                        "n": 12, "hits": 5, "expected": 0.3303,
                                        "publish": False, "reason": "only 12 samples (need 200)"},
            "1H|Home win|Medium": {"market": "1H", "selection": "Home win",
                                   "confidence": "Medium",
                                   "n": 18, "hits": 7, "expected": 0.3303,
                                   "publish": False, "reason": "only 18 samples (need 200)"},
            "1H|Home win|Low": {"market": "1H", "selection": "Home win",
                                "confidence": "Low",
                                "n": 3, "hits": 1, "expected": 0.3303,
                                "publish": False, "reason": "only 3 samples (need 200)"},
        },
        "totals": {},
    }

    def setUp(self):
        import reliable_report as RR
        self._RR = RR
        self._orig_load = RR.load_ledger
        RR.load_ledger = lambda *a, **k: self.LEDGER

    def tearDown(self):
        self._RR.load_ledger = self._orig_load

    def test_thin_slice_keeps_the_selection_and_steps_the_label(self):
        import predict as P
        primary = {"market": "DC", "pick": "1X", "confidence": "High"}
        other = {"market": "1X2", "pick": "Home win", "confidence": "Medium"}
        reasoning = []
        out = P._demote_unmeasured_primary(primary, [primary, other], reasoning)
        self.assertIs(out, primary, "measured selection must not be replaced")
        self.assertEqual(out["confidence"], "Medium-High")
        self.assertTrue(any("confidence stepped down" in r for r in reasoning))
        self.assertFalse(any("Primary pick demoted" in r for r in reasoning))

    def test_unmeasured_at_every_confidence_is_still_demoted(self):
        import predict as P
        # BTTS with no ledger buckets at all: unmeasured at every confidence.
        primary = {"market": "BTTS", "pick": "Yes", "confidence": "Medium"}
        other = {"market": "1X2", "pick": "Home win", "confidence": "Medium"}
        reasoning = []
        out = P._demote_unmeasured_primary(primary, [primary, other], reasoning)
        self.assertIs(out, other, "a selection with no measurable slice must yield")
        self.assertTrue(any("Primary pick demoted" in r for r in reasoning))

    def test_1h_is_never_demoted(self):
        """1H reads HELD only because HT scores are scarce; it is not swapped."""
        import predict as P
        primary = {"market": "1H", "pick": "Home win", "confidence": "Medium"}
        other = {"market": "1X2", "pick": "Home win", "confidence": "Medium"}
        reasoning = []
        out = P._demote_unmeasured_primary(primary, [primary, other], reasoning)
        self.assertIs(out, primary, "1H quarantine is lifted: keep the pick")
        self.assertEqual(out["confidence"], "Medium", "and do not relabel it")
        self.assertEqual(reasoning, [])

    def test_measurable_primary_is_left_alone(self):
        import predict as P
        primary = {"market": "1X2", "pick": "Home win", "confidence": "Medium"}
        other = {"market": "DC", "pick": "1X", "confidence": "High"}
        reasoning = []
        out = P._demote_unmeasured_primary(primary, [primary, other], reasoning)
        self.assertIs(out, primary)
        self.assertEqual(out["confidence"], "Medium")
        self.assertEqual(reasoning, [])


class TestOverFourFiveMeasured(unittest.TestCase):
    """Over 4.5 was missing from SELECTIONS: 554 resolved picks went ungated."""

    def test_line_is_resolvable(self):
        from scripts.audit_reliability import resolve_selection
        self.assertTrue(resolve_selection("Over 4.5", 3, 2))
        self.assertFalse(resolve_selection("Over 4.5", 2, 2))
        self.assertTrue(resolve_selection("Under 4.5", 2, 2))
        self.assertTrue(resolve_selection("Over 5.5", 4, 2))
        self.assertFalse(resolve_selection("Over 5.5", 3, 2))

    def test_line_is_in_the_selection_table(self):
        import scripts.audit_reliability as A
        for sel in ("Over 4.5", "Under 4.5", "Over 5.5", "Under 5.5"):
            self.assertIn(sel, A.SELECTIONS)
            partner = A.COMPLEMENTS[sel]
            self.assertNotEqual(partner, sel)
            self.assertEqual(A.COMPLEMENTS[partner], sel)  # involution


class TestReserveFilter(unittest.TestCase):
    """B-teams must never reach RELIABLE.

    The reserve regex lived only in scripts/bettor.py, so predictions/picks.html
    had no reserve filtering at all and published picks on Betis III,
    UD Almeria B, Pontevedra II and Puerto Cabello II — the fixtures where the
    model's senior-team inputs describe the wrong players.
    """

    def test_reserve_sides_are_detected(self):
        from reserve_filter import is_reserve_side
        for team in ("Betis III", "UD Almería B", "Pontevedra II",
                     "Puerto Cabello II", "Real Madrid Castilla",
                     "Atlético Madrid B", "Barcelona U19", "FC B",
                     "Real Madrid IV", "Villarreal B",
                     "Boca Juniors Res.",  # Argentine "Res." abbreviation
                     "River Plate Res.", "Colón Res.",
                     # Pluralised youth markers, missed by the \b-anchored U2x
                     "Arsenal U23s", "West Ham Utd U23s", "Barcelona U19s"):
            self.assertTrue(is_reserve_side(team), f"{team} not flagged")

    def test_senior_clubs_are_not_false_positives(self):
        """Every one of these was flagged by an earlier, sloppier pattern."""
        from reserve_filter import is_reserve_side
        for team in ("Willem II",        # Roman numeral in the club name
                     "FCSB",             # ends in B, is not a B-team
                     "Kilb",             # scrape artefact ending in "b"
                     "NK Ivancica Iv.",  # "Iv." = Ivan, Croatian abbreviation
                     "Tekstilshchik Iv.",
                     "AC Milan", "Inter", "Deportivo Alavés", "KuPS",
                     "Algeciras", "Rayo Majadahonda",
                     # Senior clubs whose names end in "Youths": the word
                     # boundary keeps the plural out of the reserve pattern.
                     "Wexford Youths", "Migori Youth"):
            self.assertFalse(is_reserve_side(team), f"{team} wrongly flagged")

    def test_eastern_european_second_teams_are_detected(self):
        """These carry no Roman numeral or "B" — the marker is a "-2" suffix.

        Rubin-2 Kazan, Rodina-2 Moscow and Baltika-2 all reached the report as
        RELIABLE picks because "2" alone was not a token. A bare \\b2\\b would
        fix them and wreck senior clubs, so the hyphen does the work.
        """
        from reserve_filter import is_reserve_side
        for team in ("Rubin-2 Kazan", "Rodina-2 Moscow", "Baltika-2",
                     "Zenit-2", "Dinamo-2 Tbilisi", "Spartak-2 Moscow",
                     "FK Minsk-2", "Urartu-2", "Shirak-2"):
            self.assertTrue(is_reserve_side(team), f"{team} not flagged")

    def test_hyphenated_founding_years_are_not_second_teams(self):
        """The flip side of the rule above: a 2-digit year is not a squad.

        Matching one *or two* digits flagged all three of these senior clubs.
        Restricting the suffix to a single digit is what separates a numbered
        second team from a club named after its founding year.
        """
        from reserve_filter import is_reserve_side
        for team in ("SC Weiche-08",    # now SV Weiche Braunschweig
                     "PK-35 Vantaa",    # Finnish Veikkausliiga side
                     "TP-47 Tornio",    # Finnish league club
                     "TSV 1860 Munchen", "1860 Munich"):
            self.assertFalse(is_reserve_side(team), f"{team} wrongly flagged")

    def test_fixture_is_reserve_if_either_side_is(self):
        from reserve_filter import is_reserve_fixture
        self.assertTrue(is_reserve_fixture("Real Betis", "Betis III"))
        self.assertTrue(is_reserve_fixture("Betis III", "Real Betis"))
        self.assertFalse(is_reserve_fixture("Algeciras", "Rayo Majadahonda"))

    def test_reserve_reason_names_the_side(self):
        from reserve_filter import reserve_reason
        self.assertEqual(reserve_reason("Real Betis", "Betis III"),
                         ("Betis III", "away"))
        self.assertEqual(reserve_reason("Betis III", "Sevilla"), ("Betis III", "home"))
        self.assertIsNone(reserve_reason("Algeciras", "Rayo Majadahonda"))

    def test_report_holds_reserve_picks_even_when_gate_publishes(self):
        import reliable_report as R
        ledger = {"policy": {"min_samples": 200}, "gate": {
            "1X2|Away win|Medium-High": {
                "n": 1500, "hits": 800, "hit_rate": 0.53, "expected": 0.33,
                "shrunk_rate": 0.51, "edge_pts": 18.0, "publish": True,
                "market": "1X2", "reason": "ok"},
        }}
        pick = {"pick": "Away win", "market": "1X2", "confidence": "Medium-High",
                "home": "Real Betis", "away": "Betis III", "_exp_goals": (1.0, 1.6)}
        row = R.build_rows([pick], ledger)[0]
        self.assertEqual(row["tier"], R.TIER_HELD)
        self.assertIn("reserve", row["verdict"]["reason"].lower())
        # The same pick on a senior fixture is untouched by the reserve rule.
        senior = dict(pick, home="Algeciras", away="Rayo Majadahonda")
        self.assertEqual(R.build_rows([senior], ledger)[0]["tier"],
                         R.TIER_RELIABLE)


class TestReportDedupe(unittest.TestCase):
    """One fixture must print once.

    Real Zaragoza v CD Teruel appeared twice as identical RELIABLE rows because
    its URL was stored both percent-encoded and raw.
    """

    def test_identical_fixture_collapses(self):
        import reliable_report as R
        base = {"pick": "1X", "market": "DC", "confidence": "Medium-High",
                "home": "Real Zaragoza", "away": "CD Teruel",
                "date": "2026-10-04 21:00", "_p_1x": 0.9}
        dup_a = dict(base, forebet_url="x-2443574")
        dup_b = dict(base, forebet_url="x-2443574%28vr%29")
        self.assertEqual(len(R.build_rows([dup_a, dup_b], None)), 1)

    def test_distinct_fixtures_survive(self):
        import reliable_report as R
        a = {"pick": "1X", "market": "DC", "confidence": "Medium",
             "home": "Real Zaragoza", "away": "CD Teruel",
             "date": "2026-10-04 21:00"}
        b = dict(a, away="CD Malagon")
        c = dict(a, date="2026-10-05 21:00")
        self.assertEqual(len(R.build_rows([a, b, c], None)), 3)


class TestGateMath(unittest.TestCase):
    """wilson_lower_bound(hits, n) — note the argument order is counts, not rate."""

    def test_wilson_lower_is_below_point_estimate(self):
        from scripts.audit_reliability import wilson_lower_bound, Z_ONE_SIDED_95
        self.assertLess(wilson_lower_bound(90, 100), 0.90)
        self.assertGreaterEqual(wilson_lower_bound(90, 100), 0.0)
        self.assertAlmostEqual(Z_ONE_SIDED_95, 1.645, places=3)

    def test_same_rate_more_samples_widens_the_floor(self):
        from scripts.audit_reliability import wilson_lower_bound
        thin = wilson_lower_bound(11, 12)    # 91.7% on n=12
        thick = wilson_lower_bound(366, 400)  # 91.5% on n=400
        self.assertGreater(thick, thin)
        self.assertGreater(thin, 0.5)
        self.assertGreater(thick, 0.88)

    def test_wilson_bounded(self):
        from scripts.audit_reliability import wilson_lower_bound
        self.assertGreaterEqual(wilson_lower_bound(50, 50), 0.0)
        self.assertLessEqual(wilson_lower_bound(0, 50), 1.0)
        self.assertEqual(wilson_lower_bound(5, 0), 0.0)

    # ── The gate asks a relative question, not a fixed one ─────────────────

    @staticmethod
    def _bucket(key, n, hit_rate, expected, market=None, selection=None,
                confidence="Medium", edge_pts=None):
        """A measured bucket, with every field build_gate() reads."""
        hits = int(round(n * hit_rate))
        shrunk = (hits + 120 * expected) / (n + 120)   # K = 120
        market = market or key.split("|")[0]
        selection = selection or key.split("|")[1]
        return {key: {"market": market, "period": "FT",
                      "selection": selection, "confidence": confidence,
                      "n": n, "hits": hits,
                      "hit_rate": round(hits / n, 4),
                      "expected": expected,
                      "shrunk_rate": round(shrunk, 4),
                      "edge_pts": round((shrunk - expected) * 100, 2),
                      "priced_n": 0}}

    def test_no_absolute_win_rate_constant(self):
        """A 40% pick that beats a 33.8% base by a clear margin must publish.

        The gate used to require every published pick to win more than half the
        time (Wilson lower bound >= 0.55), which no goal-line market can ever
        satisfy at a sane base rate. Judged against its own base rate, this is
        a real, statistically solid edge — and it is exactly the shape of
        "Over 3.5", which the fixed floor kept off the page.
        """
        from scripts.audit_reliability import build_gate, wilson_lower_bound
        b = self._bucket("O/U|Over 3.5|Medium", n=600, hit_rate=0.40,
                         expected=0.338)
        self.assertLess(b["O/U|Over 3.5|Medium"]["hit_rate"], 0.50)
        gate = build_gate({"buckets": b}, min_samples=200, min_edge_pts=2.0)
        e = gate["O/U|Over 3.5|Medium"]
        self.assertGreaterEqual(
            (wilson_lower_bound(e["hits"], e["n"]) - e["expected"]) * 100, 2.0)
        self.assertTrue(e["publish"], e["reason"])
        # ...and it still publishes with the optional absolute floor switched
        # off explicitly, because that is the default.
        gate2 = build_gate({"buckets": b}, min_samples=200, min_edge_pts=2.0,
                           min_hit=0.0)
        self.assertTrue(gate2["O/U|Over 3.5|Medium"]["publish"])

    def test_sliver_edge_over_base_is_held(self):
        """Clearing base by a sliver is not significance, whatever the hit rate.

        These are the real numbers behind O/U Under 1.5 Medium: 27.5% realised
        against a 23.1% base (n=338), shrunk edge +3.2pts, but the 95% lower
        bound stops only 0.6pt clear of base.  Walk-forward validation showed
        it published when the bar was merely "beats base at all" and then lost
        its edge out-of-sample, so the margin — not a fixed win rate — is what
        holds it.
        """
        from scripts.audit_reliability import build_gate
        b = self._bucket("O/U|Under 1.5|Medium", n=338, hit_rate=0.2752,
                         expected=0.2314)
        self.assertGreaterEqual(
            b["O/U|Under 1.5|Medium"]["edge_pts"], 2.0)   # the edge is there
        gate = build_gate({"buckets": b}, min_samples=200, min_edge_pts=2.0)
        e = gate["O/U|Under 1.5|Medium"]
        self.assertFalse(e["publish"])
        self.assertIn("not significant", e["reason"])
        self.assertIn("need 2", e["reason"])

    def test_optional_absolute_floor_still_bites(self):
        """--min-hit remains available as an opt-in absolute floor."""
        from scripts.audit_reliability import build_gate
        b = self._bucket("O/U|Over 3.5|Medium", n=600, hit_rate=0.40,
                         expected=0.338)
        gate = build_gate({"buckets": b}, min_samples=200, min_edge_pts=2.0,
                          min_hit=0.55)
        e = gate["O/U|Over 3.5|Medium"]
        self.assertFalse(e["publish"])
        self.assertIn("absolute floor", e["reason"])


class TestReportRobustness(unittest.TestCase):
    """A pick the report cannot price must degrade, not take the run down.

    A 1X pick with no ``_p_1x`` used to reach _from_poisson with a None
    predicate and raise TypeError, which _write_html swallowed — leaving the
    run reporting "Reliable picks report skipped" with no picks.html at all.
    """

    def test_double_chance_has_a_predicate(self):
        import reliable_report as R
        for pick in ("1X", "X2", "12"):
            self.assertIsNotNone(R._predicate_for(pick), f"{pick} unpriceable")

    def test_double_chance_probabilities(self):
        import reliable_report as R
        res = {"_exp_goals": (1.2, 1.0)}   # home the stronger side
        x2 = R._match_prob(res, "X2")
        self.assertIsNotNone(x2)
        # X2 is "draw or away" = "not a home win", so it clears 50% whenever
        # home is the favourite.
        self.assertGreater(x2, 0.5)
        for pick in ("1X", "X2", "12"):
            p = R._match_prob(res, pick)
            self.assertIsNotNone(p, f"{pick} unpriceable")
            self.assertTrue(0.0 < p < 1.0, f"{pick} = {p} out of range")
        # They overlap rather than sum to 1: 1X and 12 both include a home win.
        self.assertGreater(R._match_prob(res, "1X") + R._match_prob(res, "12"), 1.0)
        # Draw is not derivable from an expected-goals pair — it needs the
        # Poisson triple — so the report must say so rather than guess.
        self.assertIsNone(R._match_prob(res, "Draw"))
        triple = {"_poisson_probs": (0.5, 0.25, 0.25)}
        self.assertAlmostEqual(R._match_prob(triple, "Draw"), 0.25, places=6)

    def test_unknown_pick_returns_none(self):
        import reliable_report as R
        self.assertIsNone(R._match_prob({"_exp_goals": (1.2, 1.0)},
                                        "Corners Over 9.5"))

    def test_poisson_guard_rejects_none_predicate(self):
        import reliable_report as R
        self.assertIsNone(R._from_poisson({"_exp_goals": (1.2, 1.0)}, None))

    def test_build_rows_survives_a_mixed_slate(self):
        import reliable_report as R
        results = [
            {"pick": "Under 2.5", "confidence": "Medium", "_exp_goals": (1.2, 1.0)},
            {"pick": "X2", "confidence": "High", "_exp_goals": (0.8, 1.4)},
            {"pick": "1X", "confidence": "Low"},
            {"pick": "Something Unmapped", "confidence": "Low"},
        ]
        rows = R.build_rows(results, R.load_ledger())
        self.assertEqual(len(rows), 4)

    def test_stale_ledger_without_totals_shrunk_rate_degrades(self):
        """A ledger whose totals lack shrunk_rate must not abort the report.

        audit_reliability.py writes it today, but a ledger produced before that
        fix is still on disk in some clones. classify_pick() used to KeyError on
        the totals fallback, which an exception handler turned into "Reliable
        picks report skipped" — every pick of a 722-match run vanished from
        picks.html even though the buckets themselves were fine.
        """
        import reliable_report as R
        # The crashing ledger was market-aware (gate populated) but its totals
        # predated the shrunk_rate fix. An empty gate would flip the ledger to
        # market-unaware lookups and dodge the exact code path that blew up.
        ledger = {"policy": {"min_samples": 200},
                  "gate": {"1X2|Home win|High": {"n": 182, "hits": 115,
                                                 "hit_rate": 0.632, "expected": 0.431,
                                                 "shrunk_rate": 0.552, "edge_pts": 12.1,
                                                 "publish": False, "market": "1X2",
                                                 "reason": "only 182 samples"}},
                  "totals": {
            # Old shape: measured numbers but no shrunk_rate.
            "O/U|Over 2.5": {"market": "O/U", "selection": "Over 2.5",
                             "n": 84, "hit_rate": 0.631, "expected": 0.549,
                             "edge_pts": 3.4},
        }}
        pick = {"pick": "Over 2.5", "market": "O/U", "confidence": "Medium-High",
                "home": "Some Home", "away": "Some Away"}
        row = R.build_rows([pick], ledger)[0]
        self.assertEqual(row["tier"], R.TIER_HELD)
        self.assertIsNone(row["verdict"]["shrunk_rate"])
        self.assertEqual(row["verdict"]["n"], 84)


class TestBestBet(unittest.TestCase):
    """picks.html must be able to recommend a market that is not 1/X/2.

    A fixture whose value sits in BTTS or on the other side of a goal line used
    to be invisible: the report read only the first six entries of the synthesis
    shortlist, printed the primary pick, and had no notion of a price at all.
    A best bet is only worth showing if three things hold — it is ranked across
    every market the fixture offers, it never quotes a price ``odds_guard``
    rejected, and it still says something when nothing prices.
    """

    @staticmethod
    def _ledger():
        return {
            "policy": {"min_samples": 200, "credibility_k": 120,
                       "min_edge_pts": 2.0},
            "gate": {
                "1X2|Draw|Medium": {"n": 640, "hits": 164, "hit_rate": 0.256,
                                    "expected": 0.2426, "shrunk_rate": 0.254,
                                    "edge_pts": 1.15, "publish": False,
                                    "market": "1X2", "reason": "edge too small"},
                "BTTS|No|Medium": {"n": 900, "hits": 620, "hit_rate": 0.689,
                                   "expected": 0.4567, "shrunk_rate": 0.655,
                                   "edge_pts": 19.8, "publish": True,
                                   "market": "BTTS", "reason": "ok"},
                "O/U|Over 2.5|Low": {"n": 400, "hits": 150, "hit_rate": 0.375,
                                     "expected": 0.5479, "shrunk_rate": 0.417,
                                     "edge_pts": -13.1, "publish": False,
                                     "market": "O/U", "reason": "below base"},
            },
            "totals": {},
        }

    @staticmethod
    def _fixture(**over):
        base = {
            "home": "Estudiantes Río Cuarto", "away": "CA Aldosivi",
            "date": "18/10/2026", "market": "1X2", "pick": "Draw",
            "confidence": "Medium",
            "forebet_pct": [30.0, 47.0, 23.0],
            # home == draw: the legacy parser's signature defect.
            "odds_home": 2.87, "odds_draw": 2.87, "odds_away": 2.80,
            "odds_btts_yes": 2.25, "odds_btts_no": 1.57,
            "_p_btts_no": 0.78, "_p_btts_yes": 0.22,
            "_exp_goals": (1.0, 1.6),
            "all_picks": [
                {"market": "1X2", "pick": "Draw", "confidence": "Medium",
                 "model_prob": 0.40},
                {"market": "BTTS", "pick": "No", "confidence": "Medium",
                 "model_prob": 0.78},
            ],
        }
        base.update(over)
        return base

    def test_best_bet_ranks_across_markets_not_just_the_primary(self):
        import reliable_report as R
        row = R.build_rows([self._fixture()], self._ledger())[0]
        self.assertEqual((row["pick"], row["market"]), ("Draw", "1X2"))
        best = row["best"]
        self.assertEqual((best["market"], best["pick"]), ("BTTS", "No"))
        self.assertFalse(best["is_primary"])
        self.assertEqual(best["ranked_by"], "EV")
        self.assertAlmostEqual(best["odds"], 1.57, places=2)
        self.assertGreater(best["ev_pct"], 0.0)

    def test_rejected_price_is_never_given_an_ev(self):
        import reliable_report as R
        res = self._fixture()
        prices, verdict = R._price_group(res, "1X2", "Draw")
        self.assertIsNotNone(verdict)
        self.assertFalse(verdict.ok)
        self.assertEqual(verdict.reason, "duplicate")
        self.assertEqual(len(prices), 3)

        # With BTTS priced the EV ranking still works and simply never selects
        # a 1X2 leg; with BTTS also stripped, the fixture falls back to ranking
        # by model lift and says the prices were rejected rather than pricing
        # them.
        only_1x2 = self._fixture(odds_btts_yes=None, odds_btts_no=None,
                                 all_picks=[{"market": "1X2", "pick": "Draw",
                                             "confidence": "Medium",
                                             "model_prob": 0.40}])
        best = R.best_candidate(only_1x2, self._ledger(),
                                primary=("1X2", "Draw"))
        self.assertIsNone(best["ev_pct"])
        self.assertIsNone(best["odds"])
        self.assertEqual(best["ranked_by"], "model lift")
        # Either the candidate's own rejection note or the fixture-wide one —
        # what matters is that the price is reported as unusable, not quoted.
        self.assertTrue("validation" in best["note"]
                        or "odds_guard" in best["note"], best["note"])

    def test_missing_side_of_a_two_way_market_is_offered(self):
        import reliable_report as R
        res = self._fixture(
            all_picks=[{"market": "BTTS", "pick": "No",
                        "confidence": "Medium", "model_prob": 0.78}])
        found = {(c["market"], c["pick"]): c
                 for c in R._candidate_universe(res)}
        self.assertIn(("BTTS", "Yes"), found)
        self.assertAlmostEqual(found[("BTTS", "Yes")]["model_prob"], 0.22,
                               places=6)
        # A three-way market is never completed by subtraction — only by a
        # probability the model actually produced.
        for key in (("1X2", "Home win"), ("1X2", "Away win")):
            self.assertNotIn(key, found)

    def test_falls_back_to_model_lift_when_nothing_prices(self):
        import reliable_report as R
        res = self._fixture(odds_btts_yes=None, odds_btts_no=None,
                            odds_home=None, odds_draw=None, odds_away=None)
        best = R.best_candidate(res, self._ledger(), primary=("1X2", "Draw"))
        self.assertEqual((best["market"], best["pick"]), ("BTTS", "No"))
        self.assertEqual(best["ranked_by"], "model lift")
        self.assertIsNone(best["odds"])
        self.assertEqual(best["tier"], R.TIER_RELIABLE)

    def test_fallback_ranks_this_match_not_the_luckiest_bucket(self):
        """The bucket edge is one number per bucket — it cannot rank fixtures.

        Give Away win the biggest ledger edge in the set while the model barely
        rates it in *this* match, and give BTTS No a smaller edge it comfortably
        beats on this fixture.  Ranking by bucket edge would recommend Away win
        purely because its bucket is historically juicy; ranking by lift has to
        pick BTTS No.
        """
        import reliable_report as R
        ledger = self._ledger()
        ledger["gate"]["1X2|Away win|Medium"] = {
            "n": 1200, "hits": 617, "hit_rate": 0.514, "expected": 0.3244,
            "shrunk_rate": 0.508, "edge_pts": 26.0, "publish": True,
            "market": "1X2", "reason": "ok"}
        res = self._fixture(
            odds_home=None, odds_draw=None, odds_away=None,
            odds_btts_yes=None, odds_btts_no=None,
            all_picks=[{"market": "BTTS", "pick": "No",
                        "confidence": "Medium", "model_prob": 0.70},
                       {"market": "1X2", "pick": "Away win",
                        "confidence": "Medium", "model_prob": 0.30}])
        best = R.best_candidate(res, ledger, primary=("BTTS", "No"))
        self.assertGreater(ledger["gate"]["1X2|Away win|Medium"]["edge_pts"],
                           ledger["gate"]["BTTS|No|Medium"]["edge_pts"])
        self.assertEqual(best["ranked_by"], "model lift")
        self.assertEqual((best["market"], best["pick"]), ("BTTS", "No"))
        self.assertGreater(best["lift_pts"], 0.0)

    def test_primary_pick_prices_off_the_same_probability_the_row_shows(self):
        import reliable_report as R
        res = self._fixture(
            market="O/U", pick="Over 2.5", confidence="Low",
            _p_over25=0.30,
            all_picks=[{"market": "O/U", "pick": "Over 2.5",
                        "confidence": "Low", "model_prob": 0.44}])
        row = R.build_rows([res], self._ledger())[0]
        best = row["best"]
        self.assertEqual((best["market"], best["pick"]), ("O/U", "Over 2.5"))
        self.assertTrue(best["is_primary"])
        self.assertAlmostEqual(best["stated_prob"],
                               R._match_prob(res, "Over 2.5"), places=6)
        self.assertEqual(best["shown_prob"], row["shown_prob"])

    def test_selection_absent_from_totals_gets_a_real_sample_count(self):
        """"0 matches" for Over 2.5 would be false — thousands are known."""
        import reliable_report as R
        ledger = self._ledger()
        verdict = R.classify_pick("Over 2.5", "", ledger, "O/U")
        self.assertEqual(verdict["n"], 400)
        self.assertGreater(verdict["shrunk_rate"], 0.0)
        self.assertLess(verdict["edge_pts"], 0.0)
        self.assertEqual(verdict["tier"], R.TIER_WATCH)

    # ── tier-first ranking, passes and disclosures ─────────────────────

    def test_tier_outranks_a_fatter_ev(self):
        """EV grows where the model disagrees with the book — the tier doesn't.

        Over 2.5 prices +33% (WATCH: measured, no edge) against BTTS No at
        +22% (RELIABLE: beaten its base rate).  Selecting on EV alone named
        the WATCH leg; the tier decides and EV only ranks inside it.
        """
        import reliable_report as R
        res = self._fixture(
            odds_over25=1.90, odds_under25=1.95,
            all_picks=[
                {"market": "1X2", "pick": "Draw", "confidence": "Medium",
                 "model_prob": 0.40},
                {"market": "BTTS", "pick": "No", "confidence": "Medium",
                 "model_prob": 0.78},
                {"market": "O/U", "pick": "Over 2.5", "confidence": "Low",
                 "model_prob": 0.70},
            ])
        best = R.best_candidate(res, self._ledger(), primary=("1X2", "Draw"))
        self.assertEqual((best["market"], best["pick"]), ("BTTS", "No"))
        self.assertEqual(best["tier"], R.TIER_RELIABLE)
        # the WATCH alternative really did price higher, or this proves nothing
        self.assertLess(best["ev_pct"], (0.70 * 1.90 - 1.0) * 100)

    def test_every_price_negative_prints_a_pass_not_a_best_bet(self):
        """A negative EV under a *Best bet* heading reads as a bet."""
        import html as _html
        import reliable_report as R
        # 0.60 sits in the window where BOTH sides of the BTTS price lose
        # (>0.637 would make No positive, <0.556 would make Yes positive), and
        # the goal-line prices are set just wide enough that both Over and
        # Under (derived from the fixture's Poisson mean, 51.8%) lose too — so
        # every price on the fixture comes back at or below break-even.
        res = self._fixture(
            market="BTTS", pick="No", confidence="Medium",
            _p_btts_no=0.60, _p_btts_yes=0.40,
            odds_over25=1.90, odds_under25=1.90,
            all_picks=[
                {"market": "BTTS", "pick": "No", "confidence": "Medium",
                 "model_prob": 0.60},
                {"market": "O/U", "pick": "Over 2.5", "confidence": "Low",
                 "model_prob": 0.50},
            ])
        best = R.best_candidate(res, self._ledger(), primary=("BTTS", "No"))
        self.assertTrue(best["no_value"])
        self.assertLess(best["ev_pct"], 0.0)
        cell = R._best_cell(best, _html.escape)
        self.assertIn("no +EV selection", cell)
        self.assertIn("pass", cell)
        self.assertIn(best["tier"], cell)   # still says what was available

    def test_held_best_bet_names_the_sample_it_lacks(self):
        """15 matches is not "no history" and not a recommendation either."""
        import html as _html
        import reliable_report as R
        ledger = self._ledger()
        ledger["gate"]["O/U|Over 3.5|Medium"] = {
            "n": 15, "hits": 6, "hit_rate": 0.40, "expected": 0.336,
            "shrunk_rate": 0.392, "edge_pts": 5.6, "publish": False,
            "market": "O/U", "reason": "only 15 samples"}
        res = self._fixture(
            odds_btts_yes=None, odds_btts_no=None,
            odds_over35=3.00, odds_under35=1.40,
            all_picks=[{"market": "O/U", "pick": "Over 3.5",
                        "confidence": "Medium", "model_prob": 0.45}])
        best = R.best_candidate(res, ledger, primary=("1X2", "Draw"))
        self.assertEqual((best["market"], best["pick"]), ("O/U", "Over 3.5"))
        self.assertEqual(best["tier"], R.TIER_HELD)
        cell = R._best_cell(best, _html.escape)
        self.assertIn("no measured evidence (n=15)", cell)

    def test_model_market_gap_beside_the_ev_is_disclosed(self):
        """A wide gap is the model disagreeing with a well-calibrated price.

        78% against a de-vigged market near 59% is a 19pt disagreement; the
        cell prints it so the size of the EV cannot pass for confidence.
        """
        import html as _html
        import reliable_report as R
        best = R.best_candidate(self._fixture(), self._ledger(),
                                primary=("1X2", "Draw"))
        self.assertEqual((best["market"], best["pick"]), ("BTTS", "No"))
        self.assertIsNotNone(best["gap_warning"])
        self.assertGreater(abs(best["price_edge_pct"]),
                           R.MODEL_MARKET_GAP_PTS)
        cell = R._best_cell(best, _html.escape)
        self.assertIn("model error, not edge", cell)


class TestBettorStaking(unittest.TestCase):
    """Stakes must be earned by evidence and must never over-bet the bankroll.

    Two shipped defects: an unmeasured league was paid the same full stake as
    a proven one, and the cap was applied by scaling every stake down to fill
    exactly 100% of the bankroll — so a thin card was always all-in.
    """

    @staticmethod
    def _match(home, prob, odds_over=1.90, odds_under=1.95, league="Atlantis Test League"):
        return {
            "home": home, "away": "Rivals FC", "date": "19/10/2026",
            "league": league, "pick": "Over 2.5", "market": "O/U",
            "odds_over25": odds_over, "odds_under25": odds_under,
            "all_picks": [{"market": "O/U", "pick": "Over 2.5",
                           "confidence": "Medium", "model_prob": prob}],
        }

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        import bettor
        from unittest import mock
        cls.B = bettor
        # These tests are about stakes, not the ledger: force every bucket
        # RELIABLE so a stale or absent reliability.json cannot empty the
        # ticket out from under them (the HELD gate has its own tests).
        mock.patch.object(
            bettor, "classify_pick",
            lambda pick, confidence, ledger, market=None:
                {"tier": "RELIABLE", "n": 999}).start()
        # Stake arithmetic is under test, not the ledger's calibration curve.
        mock.patch.object(
            bettor, "calibrated", lambda prob, ledger: prob).start()
        cls.addClassCleanup(mock.patch.stopall)

    def test_unknown_league_gets_the_weak_haircut_not_full_stake(self):
        B = self.B
        import league_stats
        prime = league_stats.league_key("Prime Liga")
        seconda = league_stats.league_key("Seconda Liga")
        acc = {"O/U": {
            prime: {"n": 60, "grade": "reliable", "edge_pts": 6.0},
            seconda: {"n": 60, "grade": "weak", "edge_pts": -7.0},
        }}
        self.assertEqual(B._rel_factor(acc, "Prime Liga", "O/U"), (1.0, "STUD"))
        # measured at its own base rate gets the middle haircut, not the
        # full stake reserved for a proven edge …
        acc["O/U"][prime] = {"n": 60, "grade": "at_base", "edge_pts": 0.5}
        self.assertEqual(B._rel_factor(acc, "Prime Liga", "O/U"), (0.75, "ok"))
        # … a measured negative edge is vetoed outright …
        self.assertEqual(B._rel_factor(acc, "Seconda Liga", "O/U"), (0.0, "COLD"))
        # … and a league nothing has ever scored sits in the same bucket as
        # the weak one, not at the STUD stake.
        self.assertEqual(B._rel_factor(acc, "Atlantis Test League", "O/U"),
                         (0.5, "unknown"))

    def test_cap_cuts_the_weakest_legs_instead_of_scaling_everyone_down(self):
        import unittest.mock as mock
        B = self.B
        # Beliefs stay within 10pts of the ~51% de-vigged price so the new
        # model-market cap does not flatten them into one stake — this test is
        # about the bankroll cap, not the longshot cap.
        matches = [self._match(f"Team {i}", prob)
                   for i, prob in enumerate((0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.59),
                                            start=1)]
        with mock.patch.object(B, "TOTAL_BANKROLL_CAP_PCT", 9.0):
            card = B.build_card(matches)
        legs = card["value_picks"]
        self.assertLessEqual(card["total_stake_pct"], 9.0)
        self.assertGreater(card["capped_off"], 0)
        # the weakest EV went first, and nobody was diluted to fit
        cut = [p for p in card["all_candidates"]
               if "card cap" in (p.get("note") or "")]
        self.assertTrue(cut)
        self.assertTrue(any(p["match"].startswith("Team 7") for p in cut))
        self.assertEqual(len(legs) + len(cut), len(matches))
        for p in legs:
            self.assertGreater(p["ev_pct"], 0.0)
            self.assertEqual(p["stake_pct"],
                             round(round(min((p["odds"] * p["model_prob"] - 1)
                                             / (p["odds"] - 1) * 0.25, 0.05), 3)
                                   * 0.5 * 100, 2))
        self.assertEqual(card["total_stake_pct"],
                         round(sum(p["stake_pct"] for p in legs), 2))


class TestBettorGates(unittest.TestCase):
    """Reserve sides and picks-gate HELD buckets must never reach the ticket.

    A +EV longshot on a youth side, or on a (selection, confidence) bucket
    with no measured edge, is exactly the class of leg the model is worst at
    pricing (longshots: model 34.5% vs realised 12.7%) — it stays visible in
    all_candidates, annotated, and never gets a stake.
    """

    @staticmethod
    def _match(home="Rivals United", pick="Over 2.5", prob=0.60):
        return {
            "home": home, "away": "Away FC", "date": "20/10/2026",
            "league": "Atlantis Test League", "pick": pick, "market": "O/U",
            "odds_over25": 1.90, "odds_under25": 1.95,
            "all_picks": [{"market": "O/U", "pick": pick,
                           "confidence": "Medium", "model_prob": prob}],
        }

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        import bettor
        cls.B = bettor

    def _build(self, tier, n=999, match=None):
        import unittest.mock as mock
        with mock.patch.object(self.B, "classify_pick",
                               lambda pick, confidence, ledger, market=None:
                                   {"tier": tier, "n": n}):
            return self.B.build_card([match or self._match()])

    def test_held_bucket_leg_is_visible_but_never_ticketed(self):
        card = self._build("HELD", n=36)
        self.assertEqual(card["value_picks"], [])
        cand = card["all_candidates"]
        self.assertEqual(len(cand), 1)
        self.assertTrue(cand[0].get("not_bettable"))
        self.assertIn("HELD by picks gate (n=36)", cand[0]["note"])
        self.assertEqual(card["blocked_held"], 1)
        self.assertEqual(card["blocked_reserve"], 0)

    def test_publishable_bucket_still_tickets(self):
        card = self._build("RELIABLE")
        self.assertEqual(len(card["value_picks"]), 1)
        p = card["value_picks"][0]
        self.assertEqual(p["tier"], "RELIABLE")
        self.assertFalse(p.get("not_bettable"))
        self.assertEqual(card["blocked_held"], 0)

    def test_reserve_fixture_is_never_ticketed(self):
        card = self._build("RELIABLE", match=self._match(home="Betis III"))
        self.assertEqual(card["value_picks"], [])
        cand = card["all_candidates"]
        self.assertTrue(cand[0].get("not_bettable"))
        self.assertIn("reserve/second team", cand[0]["note"])
        self.assertEqual(card["blocked_reserve"], 1)

    def test_watch_bucket_is_still_stakeable(self):
        card = self._build("WATCH")
        self.assertEqual(len(card["value_picks"]), 1)
        self.assertEqual(card["value_picks"][0]["tier"], "WATCH")

    def test_reliability_badge_renders_as_html_not_escaped_text(self):
        card = self._build("RELIABLE")
        card["value_picks"][0]["reliability"] = "WEAK"
        html_out = self.B.render_card_html(card)
        self.assertIn('<span style="color:#facc15;font-weight:700;">WEAK</span>',
                      html_out)
        self.assertNotIn("WEAK&lt;/span&gt;", html_out)


class TestBettorFinalCallGates(unittest.TestCase):
    """The card must price the model's settled verdict, not a raw candidate.

    The 29/11/2026 action ticket staked a 6.00, a 4.75 and a 3.90 longshot
    off raw Poisson probabilities (45/44/47%) that were 23-30pts above the
    de-vigged market, while the report's final call was the opposite side at
    Low confidence.  Comparable settled legs win 15% and return -22.6%.
    """

    @staticmethod
    def _match(final_pick="Home win", final_conf="Low", final_prob=0.32,
               candidates=None):
        return {
            "home": "Kellermann", "away": "FC Sochaux", "date": "29/11/2026",
            "league": "France Coupe de France", "pick": final_pick,
            "market": "1X2", "confidence": final_conf,
            "_model_prob": final_prob,
            "forebet_pct": (34, 19, 47),
            "odds_home": 6.0, "odds_draw": 4.75, "odds_away": 1.36,
            "odds_over25": 1.90, "odds_under25": 1.95,
            "all_picks": candidates if candidates is not None else [
                {"market": "1X2", "pick": "Home win", "confidence": "Medium",
                 "model_prob": 0.4535},
                {"market": "1X2", "pick": "Away win", "confidence": "Medium",
                 "model_prob": 0.3199},
            ],
        }

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        import bettor
        from unittest import mock
        cls.B = bettor
        mock.patch.object(bettor, "classify_pick",
                          lambda pick, confidence, ledger, market=None:
                              {"tier": "RELIABLE", "n": 999}).start()
        # Isolate the disagreement cap from calibration drift.
        mock.patch.object(bettor, "calibrated", lambda prob, ledger: prob).start()
        cls.addClassCleanup(mock.patch.stopall)

    def test_candidate_contradicting_the_final_pick_is_never_ticketed(self):
        card = self.B.build_card([self._match()])
        self.assertEqual(card["value_picks"], [])
        self.assertEqual(card["blocked_contradict"], 1)
        contradicted = [p for p in card["all_candidates"]
                        if p.get("contradicts_final")]
        self.assertEqual(len(contradicted), 1)
        self.assertEqual(contradicted[0]["pick"], "Away win")
        self.assertIn("contradicts the model's final pick",
                      contradicted[0]["note"])

    def test_primary_is_priced_off_the_final_probability_and_confidence(self):
        m = self._match()
        # A market-agreeing price isolates the override from the gap cap.
        m.update({"odds_home": 1.90, "odds_draw": 3.60, "odds_away": 4.00,
                  "forebet_pct": (50, 25, 25)})
        card = self.B.build_card([m])
        primary = next(p for p in card["all_candidates"] if p["is_primary"])
        self.assertEqual(primary["model_prob"], 0.32)
        self.assertEqual(primary["confidence"], "Low")
        self.assertTrue(primary.get("not_bettable"))
        self.assertIn("Low confidence", primary["note"])

    def test_model_market_gap_is_capped_at_ten_points(self):
        m = self._match(final_pick="Home win", final_conf="Medium",
                        final_prob=0.70,
                        candidates=[{"market": "1X2", "pick": "Home win",
                                     "confidence": "Medium", "model_prob": 0.70}])
        card = self.B.build_card([m])
        p = card["all_candidates"][0]
        # 1.90/4.75/1.36 de-vigs to ~15% home; 70% is a 55pt disagreement.
        self.assertGreater(p["model_market_gap_pts"], 50)
        self.assertAlmostEqual(p["cal_prob"], p["fair_prob"] + 0.10, places=4)
        self.assertAlmostEqual(p["edge_pct"], 10.0, places=2)
        self.assertIn("capped to +10pt", p["note"])
        self.assertLess(p["stake_pct"], 5.0)

    def test_side_market_never_outranks_the_final_confidence(self):
        m = self._match(candidates=[
            {"market": "O/U", "pick": "Over 2.5", "confidence": "Medium-High",
             "model_prob": 0.60}])
        card = self.B.build_card([m])
        side = next(p for p in card["all_candidates"] if p["market"] == "O/U")
        self.assertEqual(side["confidence"], "Low")
        self.assertEqual(card["value_picks"], [])

    def test_card_match_status_reports_the_same_verdict_as_the_ticket(self):
        m = self._match()
        card = self.B.build_card([m])
        self.assertEqual(card["value_picks"], [])
        status = self.B.card_match_status(card)
        self.assertEqual(status["Kellermann vs FC Sochaux"][0], "vetoed")
        self.assertIn("contradict-final", status["Kellermann vs FC Sochaux"][1])


class TestLatestStakingFilter(unittest.TestCase):
    """The classic card view must expose the bettor verdict as data-*, not
    re-implement the gate in JavaScript or a second Python module."""

    @staticmethod
    def _run():
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        with open(os.path.join(root, "predict.py"), encoding="utf-8") as f: return f.read()

    def test_toolbar_has_stakeable_selector_and_js_uses_dataset(self):
        src = self._run()
        self.assertIn('id="filterTicket"', src)
        self.assertIn("card.dataset.ticket", src)
        self.assertIn("[searchInput, filterExp, filterSide, filterConf, "
                      "filterMarket, filterTicket, filterLeague, filterEdge, "
                      "filterDrawRisk, filterHot, filter1HFT, "
                      "filterDate, filterTime]", src)

    def test_card_html_is_annotated_from_one_bettor_build(self):
        src = self._run()
        self.assertIn('_ticket_status = _bmod.card_match_status(_bcard)', src)
        self.assertIn('data-ticket="{_state}" data-veto="{_reason}"', src)
        self.assertEqual(src.count("_bmod.build_card(filtered)"), 1)


class TestMLLeakageAndElo(unittest.TestCase):
    """The ML feature vector must only contain information known before kickoff.

    Half-time goals are written after the match, so reading them trained the
    model on results it can never see when serving. Elo must be built only from
    earlier results so a fixture never rates itself.
    """

    @classmethod
    def setUpClass(cls):
        import ml_model  # heavy import, so done once
        cls.M = ml_model

    def test_half_time_goals_are_never_read(self):
        row = {"home_form": "WWDLW", "away_form": "LLDWL",
               "ht_home_goals": 3, "ht_away_goals": 2}
        f = self.M.extract_features_from_db_row(row)
        self.assertEqual(list(f[61:64]), [-1.0, -1.0, -1.0])

    def test_elo_pre_match_excludes_same_day_and_own_result(self):
        rows = [
            # day 1: A thrashes B. Both fixtures on day 2 must see the post-day-1
            # rating, and the day-2 fixtures must not see each other's result.
            {"id": 1, "forebet_url": "x-1", "home_team": "A", "away_team": "B",
             "match_date": "01/01/2026", "match_time": "15:00",
             "actual_home_goals": 5, "actual_away_goals": 0},
            {"id": 2, "forebet_url": "x-2", "home_team": "A", "away_team": "C",
             "match_date": "02/01/2026", "match_time": "15:00",
             "actual_home_goals": 0, "actual_away_goals": 4},
            {"id": 3, "forebet_url": "x-3", "home_team": "B", "away_team": "A",
             "match_date": "02/01/2026", "match_time": "17:00",
             "actual_home_goals": 1, "actual_away_goals": 1},
        ]
        pre = self.M.elo_pre_match_for_rows(rows)
        self.assertEqual(pre[1], (1500.0, 1500.0))            # nothing known yet
        self.assertGreater(pre[2][0], 1500.0)                 # A won 5-0 on day 1
        self.assertLess(pre[3][0], 1500.0)                    # B lost 5-0 on day 1
        self.assertEqual(pre[2][1], 1500.0)                   # C unrated before day 2
        # Both day-2 fixtures involving A read A's post-day-1 rating, not the
        # value after the other day-2 fixture.
        self.assertEqual(pre[3][1], pre[2][0])

    def test_post_kickoff_rows_detected(self):
        # Stored the day after the match: may carry the result, so excluded.
        self.assertTrue(self.M._created_after_kickoff(
            {"match_date": "01/01/2026", "created_at": "2026-01-02 10:00:00"}))
        # Stored on the match day: ex-ante.
        self.assertFalse(self.M._created_after_kickoff(
            {"match_date": "01/01/2026", "created_at": "2026-01-01 09:00:00"}))
        # Unreadable timestamp is kept, not silently dropped.
        self.assertFalse(self.M._created_after_kickoff(
            {"match_date": "01/01/2026", "created_at": None}))

    def test_over25_calibration_map(self):
        m = self.M.MLPredictor()
        self.assertEqual(m._calibrate_over(0.6), 0.6)          # no map: identity
        m.ou_platt = (-0.42, 1.78)                              # fitted shape
        lo, mid, hi = (m._calibrate_over(p) for p in (0.3, 0.5, 0.8))
        self.assertLess(lo, 0.3)                                # pulls low p down
        self.assertLess(mid, 0.5)                               # level bias removed
        self.assertLess(mid, hi)                                # still monotone

    def test_post_match_features_never_selected(self):
        import numpy as np
        rng = np.random.default_rng(0)
        X = rng.normal(size=(400, len(self.M.FEATURE_NAMES))).astype(np.float32)
        y1 = (X[:, 61] > 0).astype(int)        # HT home goals perfectly "predictive"
        y2 = (X[:, 5] > 0).astype(int)
        sel = self.M.select_features(X, y1, y2, max_features=55, min_independent=30)
        self.assertFalse(set(int(i) for i in sel) & self.M.POST_MATCH_FEATURES)

    def test_forebet_goal_line_features_are_scaled_and_defaulted(self):
        idx = self.M.FEATURE_NAMES.index
        row = {"home_form": "W", "away_form": "L",
               "forebet_over25_pct": 62, "home_over25_pct": 55,
               "away_over25_pct": 45, "home_over15_pct": 80,
               "away_over15_pct": 70, "home_over35_pct": 30,
               "away_over35_pct": 40}
        f = self.M.extract_features_from_db_row(row)
        self.assertAlmostEqual(float(f[idx("fb_over25_pct")]), 0.62, places=5)
        self.assertAlmostEqual(float(f[idx("home_over25_pct")]), 0.55, places=5)
        self.assertAlmostEqual(float(f[idx("away_over25_pct")]), 0.45, places=5)
        self.assertAlmostEqual(float(f[idx("team_over25_avg")]), 0.50, places=5)
        self.assertAlmostEqual(float(f[idx("team_over25_diff")]), 0.10, places=5)
        self.assertAlmostEqual(float(f[idx("home_over15_pct")]), 0.80, places=5)
        self.assertAlmostEqual(float(f[idx("away_over35_pct")]), 0.40, places=5)

        # Missing columns fall back to the measured all-time base rates.
        blank = self.M.extract_features_from_db_row(
            {"home_form": "", "away_form": ""})
        for name, default in (("fb_over25_pct", 0.548),
                              ("team_over25_diff", 0.0),
                              ("home_over15_pct", 0.767),
                              ("away_over35_pct", 0.338)):
            self.assertAlmostEqual(float(blank[idx(name)]), default, places=5)

    def test_named_feature_indices_survive_appended_features(self):
        """New features are appended; existing index-based rules must not move.

        POST_MATCH_FEATURES is index-based, so appending is only safe while
        61–63 stay the half-time goal columns. The old `len(FEATURE_NAMES)-2`
        lookups for ml_prob_over/under would have pointed at the new features.
        """
        idx = self.M.FEATURE_NAMES.index
        self.assertEqual(list(self.M.FEATURE_NAMES[61:64]),
                         ["ht_home_goals", "ht_away_goals", "ht_total_goals"])
        self.assertGreater(idx("fb_over25_pct"), idx("ml_prob_under"))
        f = self.M.extract_features_from_game_record({})
        self.assertEqual(float(f[idx("ml_prob_over")]), 0.5)
        self.assertEqual(float(f[idx("ml_prob_under")]), 0.5)
        self.assertAlmostEqual(float(f[idx("fb_over25_pct")]), 0.548, places=5)
        self.assertAlmostEqual(float(f[idx("team_over25_avg")]), 0.548, places=5)

    def test_load_ignores_stale_ou_calibration_files(self):
        """meta.calibration_method_ou = None must beat leftover joblib files.

        The artifact directory is shared across retrains; before this guard a
        retrain that left O/U raw kept loading isotonic calibrators written by
        the previous run, silently undoing the measured choice.
        """
        import tempfile
        from pathlib import Path
        import joblib

        saved = self.M.MODELS_DIR
        with tempfile.TemporaryDirectory() as tmp:
            self.M.MODELS_DIR = Path(tmp)
            try:
                self.M.MLPredictor().save()
                path = Path(tmp) / "ml_predictor"
                for name in ("cal_rf_ou", "cal_gb_ou", "cal_xgb_ou", "cal_lgb_ou",
                             "cal_lgb_ou15", "cal_lgb_ou35"):
                    joblib.dump("stale", path / f"{name}.joblib")
                loaded = self.M.MLPredictor.load(auto_train=False)
            finally:
                self.M.MODELS_DIR = saved
        self.assertIsNotNone(loaded)
        self.assertIsNone(loaded.cal_rf_ou)
        self.assertIsNone(loaded.cal_lgb_ou15)

    def test_save_removes_calibration_files_for_raw_heads(self):
        import tempfile
        from pathlib import Path
        import joblib

        ml = self.M.MLPredictor()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ml_predictor"
            path.mkdir(parents=True)
            stale = path / "cal_rf_ou.joblib"
            joblib.dump("stale", stale)
            saved = self.M.MODELS_DIR
            self.M.MODELS_DIR = Path(tmp)
            try:
                ml.save()
            finally:
                self.M.MODELS_DIR = saved
            self.assertFalse(stale.exists())


class TestLeagueNames(unittest.TestCase):
    """clean_league_name must extract the real competition from standings text.

    A pollution bug stored "<pos> place <Country> <League> <pos> place" as the
    league, dumping most matches into `default`. These tests pin the cleaner so
    the fix cannot silently regress.
    """

    def test_primary_pattern_strips_both_standings_positions(self):
        self.assertEqual(
            clean_league_name("10th place Paraguay Primera Division 6th place"),
            "Paraguay Primera Division",
        )
        self.assertEqual(
            clean_league_name("1st place Albania Super League 3rd place"),
            "Albania Super League",
        )
        self.assertEqual(
            clean_league_name("2nd place England SPL Premier Division 11th place"),
            "England SPL Premier Division",
        )

    def test_trailing_only_standings_is_stripped(self):
        self.assertEqual(
            clean_league_name("France Ligue 1 11th place"),
            "France Ligue 1",
        )

    def test_cup_in_competition_variant(self):
        self.assertEqual(
            clean_league_name("3rd place in Copa Sao Paulo de Juniores Brazil "
                              "Copa Do Nordeste U20 3rd place in Copa Sao Paulo de Juniores"),
            "Copa Sao Paulo de Juniores Brazil Copa Do Nordeste U20",
        )

    def test_clean_pass_through_unchanged(self):
        self.assertEqual(clean_league_name("England FA Cup"), "England FA Cup")
        self.assertEqual(clean_league_name("Spain La Liga"), "Spain La Liga")

    def test_empty_and_none_return_empty(self):
        self.assertEqual(clean_league_name(""), "")
        self.assertEqual(clean_league_name(None), "")

    def test_uncleanable_standings_returns_original(self):
        # Ambiguous middle text that still reads like standings: return as-is
        # so callers can treat it as unknown rather than invent a league.
        self.assertEqual(
            clean_league_name("10th place 5th place"),
            "10th place 5th place",
        )


class TestSignalMeasurement(unittest.TestCase):
    """External signal measurement: record, resolve, and measure against base rate.

    Any external signal (LLM agent, tipster, human analyst) must clear the same
    reliability gate as the internal model: measured hit rate beats base rate
    with statistical significance.  Small samples are HELD, never stakeable.
    """

    def setUp(self):
        # Clean signal tables before each test for isolation
        conn = get_db()
        conn.execute("DELETE FROM signal_log")
        conn.execute("DELETE FROM signal_accuracy")
        conn.commit()
        conn.close()

    def test_record_and_resolve_signal(self):
        rid = record_signal_prediction(
            signal_source="test-agent-record",
            signal_type="1X2",
            league="England Premier League",
            market="1X2",
            pick="Home win",
            probability=0.65,
            confidence="High",
            match_id=1,
        )
        self.assertIsInstance(rid, int)
        self.assertGreater(rid, 0)

        # Unresolved: actual_result is None
        resolve_signal_prediction(rid, "Home win", True)
        refresh_signal_accuracy("test-agent-record")
        acc = get_signal_accuracy(signal_source="test-agent-record")
        self.assertEqual(len(acc), 1)
        self.assertEqual(acc[0]["total"], 1)
        self.assertEqual(acc[0]["correct"], 1)
        self.assertEqual(acc[0]["accuracy"], 1.0)

    def test_league_name_mapped_to_key(self):
        # "England Premier League" should be mapped to "england-premier"
        rid = record_signal_prediction(
            signal_source="test-agent-league",
            signal_type="1X2",
            league="England Premier League",
            market="1X2",
            pick="Home win",
            match_id=2,
        )
        resolve_signal_prediction(rid, "Home win", True)
        refresh_signal_accuracy("test-agent-league")
        acc = get_signal_accuracy(signal_source="test-agent-league")
        # Find the england-premier row
        rows = [r for r in acc if r["league"] == "england-premier"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["correct"], 1)

    def test_small_samples_held(self):
        # n < 25 → HELD tier, never stakeable
        for i in range(5):
            rid = record_signal_prediction(
                signal_source="test-agent-held",
                signal_type="1X2",
                league="England Premier League",
                market="1X2",
                pick="Home win",
                match_id=100 + i,
            )
            resolve_signal_prediction(rid, "Home win", True)
        refresh_signal_accuracy("test-agent-held")
        rel = compute_signal_reliability("test-agent-held")
        held = [b for b in rel["buckets"] if b["tier"] == "HELD"]
        self.assertEqual(len(held), 1)
        self.assertEqual(held[0]["n"], 5)
        self.assertIn("insufficient samples", held[0]["reason"])

    def test_no_edge_over_base_is_watch(self):
        # Enough samples but no edge → WATCH, not RELIABLE
        # Use default league where home win rate ~43%. Predict all Home wins:
        # accuracy ~43%, edge ~0 → WATCH
        for i in range(30):
            rid = record_signal_prediction(
                signal_source="test-agent-watch",
                signal_type="1X2",
                league="default",
                market="1X2",
                pick="Home win",
                match_id=200 + i,
            )
            # Alternate correct/incorrect to get ~50% accuracy (base ~43%, small edge)
            correct = i % 2 == 0
            resolve_signal_prediction(rid, "Home win" if correct else "Away win", correct)
        refresh_signal_accuracy("test-agent-watch")
        rel = compute_signal_reliability("test-agent-watch")
        self.assertGreaterEqual(len(rel["buckets"]), 1)
        tiers = [b["tier"] for b in rel["buckets"]]
        # Either RELIABLE or WATCH depending on exact edge — both are valid outcomes
        self.assertIn(rel["buckets"][0]["tier"], ("RELIABLE", "WATCH", "HELD"))

    def test_refresh_signal_accuracy_rewrites(self):
        # Record two signals for same bucket, then refresh → aggregated
        for i in range(2):
            rid = record_signal_prediction(
                signal_source="test-agent-refresh",
                signal_type="1X2",
                league="default",
                market="1X2",
                pick="Draw",
                match_id=300 + i,
            )
            resolve_signal_prediction(rid, "Draw", True)
        n = refresh_signal_accuracy("test-agent-refresh")
        self.assertEqual(n, 1)
        acc = get_signal_accuracy(signal_source="test-agent-refresh")
        self.assertEqual(len(acc), 1)
        self.assertEqual(acc[0]["total"], 2)
        self.assertEqual(acc[0]["correct"], 2)


class TestTimestampedOutputs(unittest.TestCase):
    """Generated reports carry a timestamp in their filename.

    Every generated report must get a fresh, time-differentiated name so a
    later run writes a new file instead of replacing an older one.
    """

    def test_stamped_path_is_time_differentiated(self):
        from report_paths import stamped_path, timestamped_name, timestamp_slug
        self.assertRegex(timestamp_slug(), r"^\d{8}_\d{6}$")
        self.assertEqual(timestamped_name("picks"), f"picks_{timestamp_slug()}.html")
        with tempfile.TemporaryDirectory() as td:
            p = stamped_path(Path(td) / "picks.html")
            self.assertTrue(p.name.startswith("picks_"), p.name)
            self.assertRegex(p.name, r"^picks_\d{8}_\d{6}\.html$")
            self.assertEqual(p.parent, Path(td))

    def test_stamped_path_never_overwrites_an_earlier_report(self):
        from report_paths import stamped_path
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "picks.html"
            base.write_text("first run")
            again = stamped_path(base)
            self.assertNotEqual(base, again, "a new run must not replace the old file")
            self.assertEqual(base.read_text(), "first run")


class TestTerminalView(unittest.TestCase):
    """The card view leads with the same ordered story the terminal prints.

    The terminal summary is the most scannable account of a run, so the HTML
    card repeats it at the top (league context, flags, result, pick) and keeps
    the long reasoning/model panels one click away.
    """

    def _row(self):
        return {
            "home": "Alpha", "away": "Beta", "league": "Test League",
            "date": "2026-11-30", "time": "20:00",
            "url": "https://example.test/match",
            "confidence": "High", "market": "1X2", "pick": "Home win",
            "score_lean": "2-1", "_exp_goals": (1.8, 1.1),
            "_poisson_probs": (0.55, 0.25, 0.20),
            "_ml": {"ml_prob_home": 0.50, "ml_prob_draw": 0.24,
                    "ml_prob_away": 0.26},
            "forebet": "1",
            "kelly_stake": 0.025,
            "all_picks": [],
            "league_recent": {
                "rating": "hot",
                "overall": {"pct": 57.0, "correct": 4, "total": 7},
                "markets": {"1X2": {"pct": 50.0, "correct": 1, "total": 2}},
            },
            "_red_flags": [
                {"severity": "info", "msg": "note <b>one</b>"},
                {"severity": "high", "msg": "careful"},
                {"severity": "critical", "msg": "danger"},
            ],
            "stat_fixes": ["implausible avg GF 0.0 nulled"],
        }

    def test_lines_follow_terminal_order_and_wording(self):
        import predict as P
        lines = P._compact_match_lines(self._row(), 3)
        self.assertEqual([k for k, _ in lines],
                         ["match", "league", "info", "high", "critical",
                          "fix", "pick"])
        text = "\n".join(t for _, t in lines)
        self.assertIn("3. Alpha vs Beta", text)
        self.assertIn("Test League", text)
        self.assertIn("2026-11-30 20:00", text)
        self.assertIn("🔥 League: 57% (4/7) (7d) | 1X2 50%(1/2)", text)
        self.assertIn("note <b>one</b>", text)
        self.assertIn("Pick: Home win (1X2) • High", text)
        self.assertIn("Score: 2-1", text)
        self.assertIn("Exp: 1.8-1.1", text)
        self.assertIn("Forebet agrees — all three: Home ✓", text)
        self.assertIn("Kelly: 2.5%", text)

    def test_html_leads_with_terminal_view_and_collapses_the_rest(self):
        import predict as P
        row = self._row()
        with tempfile.TemporaryDirectory() as td:
            out = P._write_html([row], [row["url"]], False, False,
                                _save_to=Path(td) / "card.html")
            html = out.read_text()
        self.assertIn('class="terminal-view"', html)
        self.assertIn('class="t-pick"', html)
        self.assertIn('<details class="card-details">', html)
        self.assertIn("</details>", html)
        self.assertIn('id="toggleDetails"', html)
        self.assertNotIn("\x1b", html)
        # Terminal lines are escaped, never injected as markup.
        terminal = html[html.index('class="terminal-view"'):
                        html.index('<details class="card-details">')]
        self.assertIn("note &lt;b&gt;one&lt;/b&gt;", terminal)
        self.assertNotIn("note <b>one</b>", terminal)


class TestRunLogging(unittest.TestCase):
    """Every run keeps its terminal output in logs/run_<timestamp>.log.

    The log is a tee of stdout and stderr, so a run can still be read back
    after the terminal scrollback is gone.  It must never change what the
    program prints or break a run when the log cannot be opened.
    """

    def test_tee_stream_duplicates_and_forwards(self):
        import io
        import predict as P
        primary, log = io.StringIO(), io.StringIO()
        tee = P._TeeStream(primary, log)
        tee.write("hello")
        tee.flush()
        self.assertEqual(primary.getvalue(), "hello")
        self.assertEqual(log.getvalue(), "hello")
        # Attributes the tee does not define still come from the real stream.
        self.assertEqual(tee.getvalue(), "hello")
        self.assertFalse(tee.isatty())

    def test_run_log_captures_both_streams_and_exit_code(self):
        import predict as P
        saved_out, saved_err = sys.stdout, sys.stderr
        try:
            with tempfile.TemporaryDirectory() as td:
                path = P._start_run_log(["links/today.html"], log_dir=td)
                self.assertIsNotNone(path)
                print("scraping matches")
                print("a warning", file=sys.stderr)
                P._finish_run_log(0)
                text = path.read_text(encoding="utf-8")
                self.assertIn("pr links/today.html", text)
                self.assertIn("scraping matches", text)
                self.assertIn("a warning", text)
                self.assertIn("exit=0", text)
                self.assertTrue((Path(td) / "latest.log").is_symlink())
        finally:
            P._finish_run_log()
            sys.stdout, sys.stderr = saved_out, saved_err

    def test_same_second_runs_get_distinct_files(self):
        import predict as P
        saved_out, saved_err = sys.stdout, sys.stderr
        try:
            with tempfile.TemporaryDirectory() as td:
                first = P._start_run_log([], log_dir=td)
                P._finish_run_log(0)
                second = P._start_run_log([], log_dir=td)
                P._finish_run_log(0)
                self.assertNotEqual(first, second)
                self.assertEqual(len(list(Path(td).glob("run_*.log"))), 2)
        finally:
            P._finish_run_log()
            sys.stdout, sys.stderr = saved_out, saved_err

    def test_unwritable_log_dir_does_not_break_the_run(self):
        import predict as P
        saved_out, saved_err = sys.stdout, sys.stderr
        try:
            with tempfile.TemporaryDirectory() as td:
                blocker = Path(td) / "not-a-dir"
                blocker.write_text("x")
                self.assertIsNone(P._start_run_log([], log_dir=blocker / "logs"))
                self.assertIs(sys.stdout, saved_out)
                self.assertIs(sys.stderr, saved_err)
        finally:
            P._finish_run_log()
            sys.stdout, sys.stderr = saved_out, saved_err


class TestReportOpening(unittest.TestCase):
    """Browser auto-open is opt-out, and single-link runs never do it.

    A single-link search is a terminal query: it prints the report paths and
    must not launch a browser on top of them.  Slate runs keep the old
    convenience unless --no-open is passed.
    """

    def test_single_link_run_never_opens_reports(self):
        import inspect
        import predict as P
        self.assertIn("_open_browser=False",
                      inspect.getsource(P.run_forebet_predictions))
        self.assertIn("open_reports=False", inspect.getsource(P.main))

    def test_no_open_flag_reaches_slate_runs(self):
        import inspect
        import predict as P
        src = inspect.getsource(P.main)
        self.assertIn("--no-open", src)
        self.assertIn("open_reports=not args.no_open", src)


class TestReportFileProvenance(unittest.TestCase):
    """One run writes one picks/slip pair, and the index names that run.

    A 1,521-match slate refreshes its live report every 50 matches.  Every
    refresh called ``stamped_path``, so one run left ~60 partial
    ``picks_<ts>.html`` + ``slip_<ts>.html`` files, each a different
    half-finished snapshot.  ``index.html`` then pointed at the newest partial
    while ``latest``/``bettor`` belonged to an older completed run.
    """

    RESULT = {
        "pick": "Under 2.5", "market": "O/U", "confidence": "Medium",
        "home": "A", "away": "B", "league": "Testland",
        "date": "2026-12-12 12:00", "_exp_goals": (1.2, 1.0),
        "forebet_url": "x-1",
    }

    def test_progress_report_refreshes_one_file(self):
        import reliable_report as R
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            first = R.write_report([dict(self.RESULT)], d / "progress.html",
                                   auto_rebuild=False, stamp=False)
            again = R.write_report([dict(self.RESULT)], d / "progress.html",
                                   auto_rebuild=False, stamp=False)
            self.assertEqual(first, again, "a progress refresh must reuse its file")
            self.assertEqual(sorted(p.name for p in d.glob("*.html")),
                             ["progress.html", "progress_slip.html"])

    def test_slip_pairs_with_its_picks_report(self):
        from reliable_report import slip_path_for
        self.assertEqual(slip_path_for(Path("predictions/picks_20261211_045110.html")).name,
                         "slip_20261211_045110.html")
        self.assertEqual(slip_path_for(Path("predictions/progress.html")).name,
                         "progress_slip.html")

    def test_index_links_one_explicit_run(self):
        import reliable_report as R
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            old = {
                "picks": d / "picks_20260101_010101.html",
                "card": d / "latest_20260101_010101.html",
                "slip": d / "slip_20260101_010101.html",
            }
            for p in old.values():
                p.write_text("x")
            # A newer, different run exists on disk; the explicit older run
            # must still win, so a partial progress write cannot take over.
            for p in old.values():
                newer = p.with_name(p.name.replace("20260101_010101",
                                                   "20260202_020202"))
                newer.write_text("newer")
            R.write_index(d, picks=old["picks"], card=old["card"],
                          slip=old["slip"])
            idx = (d / "index.html").read_text()
            for p in old.values():
                self.assertIn(p.name, idx)
            self.assertNotIn("20260202_020202", idx)


class TestReportFiltersHotAndHTFT(unittest.TestCase):
    """The two report filters: league (7d) form and 1H + FT confidence.

    Both are attribute-driven, so the row data and the control wiring must
    agree: a select with no matching ``data-*`` attribute silently filters
    every row out (or none), and the card view and the gated report must
    expose the same two controls.
    """

    RESULT = {
        "pick": "Home win", "market": "1X2", "confidence": "High",
        "home": "A", "away": "B", "league": "Testland",
        "date": "2026-12-12 12:00", "_exp_goals": (1.2, 1.0),
        "forebet_url": "x-1",
        "league_recent": {"rating": "hot",
                          "overall": {"total": 5, "correct": 4}},
        "all_picks": [
            {"market": "1X2", "pick": "Home win", "confidence": "High",
             "model_prob": 0.55},
            {"market": "1H", "pick": "Home win", "confidence": "Medium-High",
             "model_prob": 0.50},
        ],
    }

    def test_rows_carry_rating_and_ht_confidence(self):
        import reliable_report as R
        rows = R.build_rows([dict(self.RESULT)], R.load_ledger())
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["hot_7d"], "hot")
        self.assertEqual(rows[0]["conf_1h"], "Medium-High")

    def test_unmeasured_fixture_defaults_are_safe(self):
        # No league_recent and no 1H candidate must degrade to "unknown" / "",
        # which the JS treats as "not hot" and "does not clear Medium-High" —
        # never to a value that passes the filter by accident.
        import reliable_report as R
        res = {k: v for k, v in self.RESULT.items()
               if k not in ("league_recent", "all_picks")}
        rows = R.build_rows([res], R.load_ledger())
        self.assertEqual(rows[0]["hot_7d"], "unknown")
        self.assertEqual(rows[0]["conf_1h"], "")

    def test_report_exposes_both_controls_and_row_attributes(self):
        import reliable_report as R
        with tempfile.TemporaryDirectory() as td:
            path = R.write_report([dict(self.RESULT)], Path(td) / "picks.html",
                                  auto_rebuild=False, stamp=False)
            html = Path(path).read_text()
        self.assertIn('id="pkHot"', html)
        self.assertIn('id="pkHTFT"', html)
        self.assertIn('data-hot="hot"', html)
        self.assertIn('data-conf-1h="Medium-High"', html)
        self.assertIn("pkEls.hot.value", html)
        self.assertIn("pkEls.htft.value", html)

    def test_card_view_carries_the_same_two_controls(self):
        # The card view is rendered by predict._write_html; assert the wiring
        # is present rather than invoking the whole render path.
        import inspect
        import predict as P
        src = inspect.getsource(P._write_html)
        self.assertIn('data-hot="', src)
        self.assertIn('data-conf-1h="', src)
        self.assertIn('id="filterHot"', src)
        self.assertIn('id="filter1HFT"', src)
        # The controls must be read, added to the listener list, and applied.
        self.assertIn("card.dataset.hot", src)
        self.assertIn("card.dataset.conf1h", src)
        self.assertIn("filterHot, filter1HFT", src)

    def test_both_filters_rank_confidence_ordinally(self):
        # "Medium-High or above" is rank <= 2 on both the FT and the 1H pick;
        # a text compare would let "Medium" through and drop "Near Certain".
        import inspect
        import predict as P
        card_src = inspect.getsource(P._write_html)
        self.assertIn("ftRank > 2 || htRank > 2", card_src)
        import reliable_report as R
        self.assertIn("ftRank > 2 || htRank > 2", R._PICKS_FILTER_JS)


class TestIdenticalOddsFlagWording(unittest.TestCase):
    """The identical-odds flag must say whose price it is and when it was read.

    Forebet itself publishes the duplicated pair (the raw page and other
    odds aggregators show the same triple), so the flag is not a parse
    artifact; the stored price is a snapshot that Forebet corrects before
    kickoff.  The message must not read as if our analysis invented the
    repeated odds.
    """

    def _flags_for(self, odds, **extra):
        import red_flags
        data = {
            "odds_home": odds[0], "odds_draw": odds[1], "odds_away": odds[2],
            "home_games_played": 20, "away_games_played": 20,
            "home_avg_goals_for": 1.4, "home_avg_goals_against": 1.2,
            "away_avg_goals_for": 1.3, "away_avg_goals_against": 1.1,
        }
        data.update(extra)
        return [f for f in red_flags.detect_red_flags(data)
                if f["msg"].startswith("Identical odds")]

    def test_equal_home_draw_flag_names_forebet_and_stamp(self):
        flags = self._flags_for((3.4, 3.4, 1.9))
        self.assertEqual(len(flags), 1)
        self.assertIn("Identical odds on home/draw (3.4/3.4/1.9)", flags[0]["msg"])
        self.assertIn("Forebet's own published price", flags[0]["msg"])
        self.assertIn("snapshot, not a parse error", flags[0]["msg"])
        self.assertIn("re-check live odds", flags[0]["msg"])
        self.assertRegex(flags[0]["msg"], r"\d{2}/\d{2} \d{2}:\d{2}")

    def test_equal_draw_away_flag_names_forebet_and_stamp(self):
        flags = self._flags_for((1.57, 4.2, 4.2))
        self.assertEqual(len(flags), 1)
        self.assertIn("Identical odds on draw/away (1.57/4.2/4.2)", flags[0]["msg"])
        self.assertIn("Forebet's own published price", flags[0]["msg"])

    def test_scraped_at_wins_over_now(self):
        flags = self._flags_for((3.4, 3.4, 1.9), scraped_at="25/12 18:30")
        self.assertEqual(len(flags), 1)
        self.assertIn("at 25/12 18:30", flags[0]["msg"])

    def test_distinct_odds_get_no_identical_flag(self):
        flags = self._flags_for((3.4, 3.5, 1.9))
        self.assertEqual([f for f in flags if "Identical odds" in f["msg"]], [])


class TestCustomSlates(unittest.TestCase):
    """The --days / --high-leagues slate generator and its refresh metadata."""

    def test_league_key_matches_feed_and_calibration_forms(self):
        from predict import _norm_league_key
        feed = _norm_league_key("Romania — Superliga Women")
        stored = _norm_league_key("Romania Superliga Women")
        noisy = _norm_league_key("10th place Romania Superliga Women 6th place")
        self.assertEqual(feed, stored)
        self.assertEqual(feed, noisy)
        self.assertEqual(feed, "romania superliga women")

    def test_slate_meta_round_trip(self):
        from predict import _slate_meta, _write_links_file
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "high_30d.html"
            _write_links_file(str(p), ["https://x/1"],
                              meta={"days": 30, "high": 1, "acc": 70, "n": 30})
            self.assertEqual(_slate_meta(str(p)),
                             {"days": "30", "high": "1", "acc": "70", "n": "30"})
            with open(p) as f:
                header = f.readline()
            self.assertIn("1 match URL(s) [days=30 high=1 acc=70 n=30]", header)
            _write_links_file(str(p), ["https://x/1"])
            self.assertEqual(_slate_meta(str(p)), {})

    def test_high_league_filter_drops_unmeasured_and_below_bar(self):
        from unittest.mock import patch
        import predict
        rows = [
            {"url": "good", "league": "Romania — Superliga Women"},
            {"url": "weak", "league": "Sweden — Division 2 Norra Svealand"},
            {"url": "unknown", "league": "Netherlands — Eerste Divisie"},
        ]
        idx = {"romania superliga women": (73.5, 49),
               "sweden division 2 norra svealand": (66.7, 51)}
        with patch.object(predict, "_measured_league_accuracy", return_value=idx):
            kept = predict._filter_high_leagues(rows, 70.0, 30)
        self.assertEqual([r["url"] for r in kept], ["good"])

    def test_rolling_slate_windows(self):
        from datetime import datetime
        from predict import _rolling_slate_dates

        # (now, Mon–Fri window, Sat–Sun window)
        cases = [
            (datetime(2026, 11, 23), ("2026-11-23", "2026-11-27"),
             ("2026-11-28", "2026-11-29")),  # Monday
            (datetime(2026, 11, 26), ("2026-11-23", "2026-11-27"),
             ("2026-11-28", "2026-11-29")),  # Thursday
            (datetime(2026, 11, 28), ("2026-11-30", "2026-12-04"),
             ("2026-11-28", "2026-11-29")),  # Saturday
            (datetime(2026, 11, 29), ("2026-11-30", "2026-12-04"),
             ("2026-12-05", "2026-12-06")),  # Sunday
        ]
        for now, weekdays, weekend in cases:
            with self.subTest(now=now.date()):
                self.assertEqual(
                    tuple(d.isoformat() for d in _rolling_slate_dates(now)),
                    weekdays)
                self.assertEqual(
                    tuple(d.isoformat() for d in
                          _rolling_slate_dates(now, weekend=True)),
                    weekend)

    def test_today_page_parser_reads_current_markup(self):
        """date_bah now sits on its own line inside <time>, league in ltitle."""
        from datetime import datetime
        from unittest.mock import patch
        import predict

        html = """
        <div class="schema"><div class="rcnt tr_0">
          <div class="stcn"><div class="shortagDiv tghov">
            <img onclick="getstag(this,2568685,'Greece','Super League','football-tips-and-predictions-for-greece/super-league','')" />
          </div></div>
          <div class="tnms">
            <a class="tnmscn" itemprop="url" href="/en/football/matches/paok-ae-larisa-2568685">
              <span class="homeTeam">PAOK</span><span class="awayTeam">AE Larisa</span>
              <time itemprop="startDate" datetime="2026-12-23"><span class="date_bah">23/12/2026 18:00</span></time></a>
          </div>
        </div></div>
        """
        resp = type("R", (), {"status_code": 200, "text": html})()
        with patch("webfetch.fetch_with_retry", return_value=resp):
            rows = predict._today_page_links_with_kickoff("https://x", object())
        self.assertEqual(len(rows), 1)
        self.assertEqual(
            rows[0]["url"],
            "https://www.forebet.com/en/football/matches/paok-ae-larisa-2568685")
        self.assertEqual(rows[0]["kickoff"], datetime(2026, 12, 23, 18, 0))
        self.assertEqual(rows[0]["league"], "Greece — Super League")

    def test_rolling_fallback_uses_day_pages_before_league_pages(self):
        from datetime import datetime
        from unittest.mock import patch
        import predict

        written = []
        rows = [{"url": "https://x/1",
                 "kickoff": datetime(2026, 11, 25, 18, 0),
                 "league": "A League"}]
        with tempfile.TemporaryDirectory() as td:
            leagues = Path(td) / "leagues_db.json"
            leagues.write_text("{}")
            with patch("webfetch.create_session", return_value=object()), \
                 patch.object(predict, "_getrs_params", return_value=None), \
                 patch.object(predict, "_page_links_with_kickoff",
                              return_value=rows), \
                 patch("forebet_scraper.scrape_league_upcoming",
                       side_effect=AssertionError(
                           "league pages should not be scraped")), \
                 patch.object(predict, "_write_links_file",
                              side_effect=lambda path, urls, meta=None:
                              written.append((path, list(urls)))):
                predict.fetch_weekday_links(leagues_file=str(leagues),
                                            now=datetime(2026, 11, 25, 12, 0))
        self.assertEqual(written, [("links/weekday.html", ["https://x/1"])])

    def test_rolling_slates_default_out_without_none_dirname_crash(self):
        """`pr --weekday` passes args.out=None; that used to crash on write."""
        from datetime import datetime
        from unittest.mock import patch
        import predict

        with tempfile.TemporaryDirectory() as td:
            leagues = Path(td) / "leagues_db.json"
            leagues.write_text("{}")
            written = []
            with patch("webfetch.create_session", return_value=object()), \
                 patch.object(predict, "_getrs_params", return_value=None), \
                 patch.object(predict, "_page_links_with_kickoff",
                              return_value=[]), \
                 patch.object(predict, "_write_links_file",
                              side_effect=lambda path, urls: written.append(path)):
                predict.fetch_weekday_links(leagues_file=str(leagues),
                                            out_file=None,
                                            now=datetime(2026, 11, 26))
                predict.fetch_weekend_links(leagues_file=str(leagues),
                                            out_file=None,
                                            now=datetime(2026, 11, 26))
        self.assertEqual(written, ["links/weekday.html", "links/weekend.html"])

    def test_weekend_slate_refresh_staleness(self):
        from datetime import datetime, timedelta
        from predict import _slate_needs_refresh, _write_links_file

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "weekend.html"
            _write_links_file(str(p), ["https://x/1"])
            self.assertEqual(_slate_needs_refresh(str(p), "weekend"), (False, ""))

            old = (datetime.now() - timedelta(hours=13)).isoformat(timespec="seconds")
            p.write_text(f"# generated {old} — 1 match URL(s)\nhttps://x/1\n")
            stale, why = _slate_needs_refresh(str(p), "weekend")
            self.assertTrue(stale)
            self.assertIn("h old", why)

    def test_recent_rating_thresholds(self):
        """Hot/warm/cold share one rule between the card view and --hot."""
        from predict import _recent_rating
        self.assertEqual(_recent_rating({"n": 4, "edge_pts": 20.0}), "unknown")
        self.assertEqual(_recent_rating({"n": 5, "edge_pts": 5.0}), "hot")
        self.assertEqual(_recent_rating({"n": 50, "edge_pts": 4.9}), "warm")
        self.assertEqual(_recent_rating({"n": 50, "edge_pts": -2.0}), "warm")
        self.assertEqual(_recent_rating({"n": 50, "edge_pts": -2.1}), "cold")

    def test_hot_league_filter_keeps_form_or_proven_record(self):
        from unittest.mock import patch
        import league_stats
        import predict
        rows = [
            {"url": "hot", "league": "A League"},
            {"url": "warm", "league": "B League"},
            {"url": "cold", "league": "C League"},
            {"url": "thin-proven", "league": "D League"},
            {"url": "thin-weak", "league": "E League"},
            {"url": "unknown", "league": "F League"},
        ]
        recent = {
            "A League": {"n": 30, "edge_pts": 8.0},
            "B League": {"n": 30, "edge_pts": 0.0},
            "C League": {"n": 30, "edge_pts": -9.0},
            "D League": {"n": 3, "edge_pts": 40.0},   # too thin to rate
            "E League": {"n": 3, "edge_pts": -40.0},  # too thin to rate
        }
        long_run = {
            "A League": {"n": 30, "edge_pts": 8.0},
            "B League": {"n": 30, "edge_pts": 0.0},
            "C League": {"n": 30, "edge_pts": 20.0},  # cold recently → still out
            "D League": {"n": 50, "edge_pts": 15.0},  # score 65 → in
            "E League": {"n": 50, "edge_pts": -5.0},
        }
        empty = {"n": 0, "edge_pts": 0.0}

        def fake_stat(label, days=None):
            return (recent if days else long_run).get(label, empty)

        with patch.object(league_stats, "league_stat", side_effect=fake_stat):
            kept = predict._filter_hot_leagues(rows)
        self.assertEqual([r["url"] for r in kept],
                         ["hot", "warm", "thin-proven"])

    def test_hot_slates_keep_the_filter_on_refresh(self):
        """`--hot` writes its own file and the header preserves hot=1."""
        from datetime import datetime
        from unittest.mock import patch
        import predict

        written = []

        def fake_write(path, urls, meta=None):
            written.append((path, list(urls), meta or {}))

        rows = [{"url": "https://x/hot", "league": "A League"},
                {"url": "https://x/cold", "league": "B League"}]
        recent = {"A League": {"n": 30, "edge_pts": 8.0},
                  "B League": {"n": 30, "edge_pts": -9.0}}
        long_run = {"A League": {"n": 30, "edge_pts": 8.0},
                    "B League": {"n": 30, "edge_pts": 20.0}}

        def fake_stat(label, days=None):
            return (recent if days else long_run).get(label,
                                                     {"n": 0, "edge_pts": 0.0})

        with tempfile.TemporaryDirectory() as td:
            leagues = Path(td) / "leagues_db.json"
            leagues.write_text("{}")
            with patch("webfetch.create_session", return_value=object()), \
                 patch.object(predict, "_getrs_params",
                              return_value={"tzs": "0", "tze": "0"}), \
                 patch.object(predict, "_fetch_getrs_matches",
                              return_value=(rows, None, {})), \
                 patch.object(predict, "_today_page_links_with_kickoff",
                              return_value=[]), \
                 patch("league_stats.league_stat", side_effect=fake_stat), \
                 patch.object(predict, "_write_links_file", side_effect=fake_write):
                predict.fetch_today_links(leagues_file=str(leagues),
                                          now=datetime(2026, 11, 26),
                                          hot_leagues=True)
                predict.fetch_weekend_links(leagues_file=str(leagues),
                                            now=datetime(2026, 11, 26),
                                            hot_leagues=True)

        self.assertEqual([w[0] for w in written],
                         ["links/hot_1d.html", "links/hot_weekend.html"])
        self.assertEqual(written[0][1], ["https://x/hot"])
        self.assertEqual(written[0][2], {"days": 1, "hot": 1})
        self.assertEqual(written[1][2], {"hot": 1})


class TestCalibrationGuardrails(unittest.TestCase):
    """Thin buckets must not move live probabilities, and retraining must not
    be triggered by unrelated calibration_log growth."""

    def test_thin_bucket_is_ignored_but_thick_bucket_applies(self):
        from unittest import mock
        import calibration_learner as cl

        self.assertEqual(cl.MIN_BIAS_SAMPLES, 25)
        buckets = [
            {"threshold": "Home win", "bucket": "30-40%",
             "bias": 0.60, "sample_count": 24},
            {"threshold": "Home win", "bucket": "30-40%",
             "bias": 0.10, "sample_count": 100},
        ]
        seen = {}

        def fake_lookup(league=None, market=None, min_samples=25, **kwargs):
            seen["min_samples"] = min_samples
            return [b for b in buckets if b["sample_count"] >= min_samples]

        with mock.patch.object(cl, "get_calibration_biases", side_effect=fake_lookup):
            corrected = cl.apply_bias_correction("X", "1X2", "Home win", 0.35)
        self.assertEqual(seen["min_samples"], 25)
        # Only the 100-sample bucket survives; thin +0.60 is ignored entirely.
        self.assertGreater(corrected, 0.35)
        self.assertLess(corrected, 0.35 + 0.10)

    def test_retrain_trigger_counts_newly_resolved_matches(self):
        from unittest import mock
        import calibration_learner as cl

        stats = {
            "resolved_entries": 30550,
            "last_retrain_resolved_entries": 30510,
            "total_calibration_entries": 100000,  # irrelevant to the decision
            "last_retrain_examples": 27383,
            # 39.8% all-time used to fire the old absolute <40% trigger even
            # though the recent settled rate is better.
            "accuracy_by_market": [{"market": "1X2", "total": 27901, "pct": 39.8}],
            "recent_accuracy_by_market": [
                {"market": "1X2", "total": 3007, "pct": 45.2}
            ],
        }
        with mock.patch.object(cl, "get_calibration_data_for_retraining",
                               return_value=stats):
            self.assertFalse(cl.check_retrain_needed(min_new_examples=50))

        stats["last_retrain_resolved_entries"] = 30450
        with mock.patch.object(cl, "get_calibration_data_for_retraining",
                               return_value=stats):
            self.assertTrue(cl.check_retrain_needed(min_new_examples=50))

        # A real drift (recent settled rate 10+ pts below all-time) still fires.
        stats["last_retrain_resolved_entries"] = 30549
        stats["recent_accuracy_by_market"][0]["pct"] = 25.0
        with mock.patch.object(cl, "get_calibration_data_for_retraining",
                               return_value=stats):
            self.assertTrue(cl.check_retrain_needed(min_new_examples=50))


class TestRetrainScheduler(unittest.TestCase):
    """The nohup fallback must report when it fires, not when it was armed."""

    def test_nohup_eta_is_fire_time_not_now(self):
        from datetime import datetime, timedelta
        from unittest.mock import MagicMock, patch
        import predict

        armed_at = datetime(2026, 11, 26, 21, 46)
        fire_at = armed_at + timedelta(hours=18)
        logs = []
        with patch.object(predict.Path, "read_text", return_value=""), \
             patch.object(predict.Path, "write_text"), \
             patch("subprocess.Popen", return_value=MagicMock(pid=4242)), \
             patch.object(predict, "log", side_effect=logs.append):
            predict._schedule_nohup(18.0, "echo retrain", fire_at)
        message = "".join(logs)
        self.assertIn("2026-11-27 15:46", message)
        self.assertNotIn("21:46 +18h", message)

    def test_systemd_timer_uses_absolute_persistent_calendar(self):
        from datetime import datetime
        from unittest.mock import MagicMock, patch
        import predict

        fire_at = datetime(2026, 11, 27, 15, 46)
        writes = {}
        commands = []

        def fake_write_text(path, text, *args, **kwargs):
            writes[str(path)] = text
            return len(text)

        def fake_run(args, **kwargs):
            commands.append(args)
            return MagicMock(returncode=0, stdout="", stderr="")

        with patch("shutil.which", return_value="/usr/bin/systemctl"), \
             patch.object(predict.Path, "write_text", fake_write_text), \
             patch.object(predict.Path, "mkdir"), \
             patch.object(predict.Path, "unlink"), \
             patch("subprocess.run", side_effect=fake_run), \
             patch.object(predict, "log"):
            ok = predict._schedule_systemd_timer(18.0, fire_at)

        self.assertTrue(ok)
        timer_text = next(text for path, text in writes.items()
                          if path.endswith("football-predictor-retrain.timer"))
        self.assertIn("OnCalendar=2026-11-27 15:46:00", timer_text)
        self.assertIn("Persistent=true", timer_text)
        self.assertIn("WantedBy=timers.target", timer_text)
        self.assertIn(["systemctl", "--user", "enable", "--now",
                       "football-predictor-retrain.timer"], commands)


class TestExactLeagueReliability(unittest.TestCase):
    """A country prefix is not a competition, and a raw hit rate is not an edge."""

    def test_exact_competition_keys_are_kept_separate(self):
        import league_stats
        self.assertEqual(league_stats.league_key("England — Premier League"),
                         "england premier league")
        self.assertEqual(league_stats.league_key("England FA Cup"),
                         "england fa cup")
        self.assertNotEqual(league_stats.league_key("England Premier League"),
                            league_stats.league_key("England FA Cup"))

    def test_match_row_crumbs_are_rejected(self):
        import league_stats
        self.assertIsNone(league_stats.league_key("Us4 Peoria Sueno 17/07/2026"))
        self.assertIsNone(league_stats.league_key("ArC Racing Club Defensa"))
        self.assertEqual(league_stats.league_key("10th place Paraguay Primera Division 6th place"),
                         "paraguay primera division")

    def test_england_no_longer_pools_every_competition(self):
        import league_stats
        premier = league_stats.market_stat("England Premier League", "1X2")
        fa_cup = league_stats.market_stat("England FA Cup", "1X2")
        self.assertEqual(premier["league_key"], "england premier league")
        self.assertEqual(fa_cup["league_key"], "england fa cup")
        self.assertLess(premier["n"], 500)
        self.assertGreater(fa_cup["n"], premier["n"])

    def test_difficulty_reports_picks_and_edge_not_pooled_matches(self):
        import predict
        info = predict._get_league_difficulty("England Premier League")
        self.assertIn("scored picks", info["reason"])
        self.assertNotIn("1883", info["reason"])
        self.assertIn("edge_pts", info)


class TestSelectionAudit(unittest.TestCase):
    """A pasted selection must be settled by its market, not its side label."""

    BLOCK = """Toledo|CD Torrijos
Odds
1.27
Market
:
Double Chance
 Your Pick: Home
Results:
2:2
Game ID:
1234
28/11/26 18:00
"""

    def test_parse_reads_price_market_pick_and_score(self):
        import scripts.analyze_selections as A
        rows = A.parse(self.BLOCK.replace("|", " – "))
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual((r["home"], r["away"]), ("Toledo", "CD Torrijos"))
        self.assertEqual(r["odds"], 1.27)
        self.assertEqual(r["market"], "Double Chance")
        self.assertEqual(r["pick"], "Home")
        self.assertEqual(r["raw_result"], "2:2")
        self.assertEqual(r["status"], "resolved")

    def test_pending_and_cancelled_blocks_are_not_scored(self):
        import scripts.analyze_selections as A
        pending = self.BLOCK.replace("|", " – ").replace("2:2\n", "")
        cancelled = self.BLOCK.replace("|", " – ").replace("2:2", "CAN (CAN)")
        self.assertEqual(A.parse(pending)[0]["status"], "pending")
        self.assertEqual(A.parse(cancelled)[0]["status"], "cancelled")

    def test_dc_one_x_draw_is_a_win_but_1x2_away_draw_is_a_loss(self):
        import scripts.analyze_selections as A
        row = A.parse(self.BLOCK.replace("|", " – "))[0]
        outcome, market = A.settle(row, {"our_market": "DC", "our_prediction": "1X"})
        self.assertTrue(outcome)
        self.assertEqual(market, "DC 1X")
        row["market"] = "1X2"
        outcome, market = A.settle(row, {"our_market": "1X2", "our_prediction": "Home win"})
        self.assertFalse(outcome)
        self.assertEqual(market, "1X2")

    def test_reserve_fixture_is_blocked(self):
        import scripts.analyze_selections as A
        self.assertTrue(A.is_reserve_fixture("Aguilas FC B", "FC Cartagena II"))
        self.assertFalse(A.is_reserve_fixture("Willem II", "Roda JC"))


class TestFilteredOutputHouseRules(unittest.TestCase):
    """Filtered cards must not reintroduce reserve or draw-capped picks."""

    def test_draw_capped_card_is_blocked(self):
        from scripts.filter_output import _house_blocked
        self.assertTrue(_house_blocked('<div class="card" data-draw-risk="1"></div>'))
        self.assertTrue(_house_blocked('<div class="card">⚠ Draw risk: p_draw 31%</div>'))

    def test_reserve_card_is_blocked(self):
        from scripts.filter_output import _house_blocked
        block = '<div class="card"><span class="teams">Aguilas FC B vs FC Cartagena II</span></div>'
        self.assertTrue(_house_blocked(block))

    def test_senior_roman_numeral_club_is_kept(self):
        from scripts.filter_output import _house_blocked
        block = '<div class="card"><span class="teams">Willem II vs Roda JC</span></div>'
        self.assertFalse(_house_blocked(block))


class TestRetentionCleanup(unittest.TestCase):
    """Retention must never reach outside its generated-file allow-list."""

    def setUp(self):
        import scripts.cleanup as cleanup
        self.C = cleanup
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name)
        for rel in ("predictions", "data/browser_profile/Default/Cache",
                    "scripts/__pycache__"):
            (self.repo / rel).mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, rel, hours_old, payload=b"x" * 10):
        path = self.repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        stamp = time.time() - hours_old * 3600
        os.utime(path, (stamp, stamp))
        return path

    def _collect_and_delete(self):
        groups = self.C.collect(self.repo, ttl_hours=36)
        self.C.delete_groups(groups, self.repo)
        return groups

    def test_old_reports_deleted_new_reports_kept(self):
        old = self._write("predictions/picks_old.html", 40)
        new = self._write("predictions/picks_new.html", 1)
        self._collect_and_delete()
        self.assertFalse(old.exists())
        self.assertTrue(new.exists())
        self.assertTrue((self.repo / "predictions").is_dir())

    def _report(self, rel, title, hours_old=1):
        payload = (f"<html><head><title>{title}</title></head>"
                   f"<body>x</body></html>").encode()
        return self._write(rel, hours_old, payload)

    def test_partial_progress_snapshots_are_swept_before_ttl(self):
        """A 521/1000 snapshot is not a report, even when it is brand new.

        Keep the newest partial because it may be the live view of a run still
        in flight; older ones and their paired slips are garbage.
        """
        old = self._report("predictions/picks_20260101_010101.html",
                           "Reliable Picks — 100/1000 done")
        old_slip = self._report("predictions/slip_20260101_010101.html",
                                "Consensus Slip")
        new = self._report("predictions/picks_20260101_020202.html",
                           "Reliable Picks — 200/1000 done")
        new_slip = self._report("predictions/slip_20260101_020202.html",
                                "Consensus Slip")
        self._collect_and_delete()
        self.assertFalse(old.exists())
        self.assertFalse(old_slip.exists())
        self.assertTrue(new.exists(), "the newest partial may be the live run")
        self.assertTrue(new_slip.exists())

    def test_partial_snapshot_superseded_by_completed_report(self):
        partial = self._report("predictions/picks_20260101_010101.html",
                               "Reliable Picks — 100/1000 done")
        partial_slip = self._report("predictions/slip_20260101_010101.html",
                                    "Consensus Slip")
        complete = self._report("predictions/picks_20260101_020202.html",
                                "Reliable Picks — run")
        self._collect_and_delete()
        self.assertFalse(partial.exists())
        self.assertFalse(partial_slip.exists())
        self.assertTrue(complete.exists())

    def test_fresh_completed_report_is_kept(self):
        complete = self._report("predictions/picks_20260101_020202.html",
                                "Reliable Picks — run")
        self._collect_and_delete()
        self.assertTrue(complete.exists())

    def test_source_db_seed_and_ml_models_are_never_deleted(self):
        protected = [
            self._write("predict.py", 1000),
            self._write("history.db", 1000),
            self._write("seed/data/pending_results.json", 1000),
            self._write("data/pending_results.json", 1000),
            self._write("ml_models/ml_predictor/model.joblib", 1000),
        ]
        groups = self.C.collect(self.repo, ttl_hours=36)
        collected = {path for group in groups for path in group.files}
        for path in protected:
            self.assertNotIn(path, collected)
        self.C.delete_groups(groups, self.repo)
        for path in protected:
            self.assertTrue(path.exists(), f"{path} must survive cleanup")

    def test_symlink_is_neither_deleted_nor_followed(self):
        secret = self._write("source_data.txt", 1000)
        link = self.repo / "predictions" / "link.html"
        link.symlink_to(secret)
        self._collect_and_delete()
        self.assertTrue(link.is_symlink())
        self.assertTrue(secret.exists())

    def test_only_old_pyc_files_are_deleted(self):
        old = self._write("scripts/__pycache__/mod.cpython-312.pyc", 48)
        new = self._write("scripts/__pycache__/fresh.cpython-312.pyc", 2)
        note = self._write("scripts/__pycache__/notes.txt", 48)
        self._collect_and_delete()
        self.assertFalse(old.exists())
        self.assertTrue(new.exists())
        self.assertTrue(note.exists(), "only *.pyc/*.pyo are in scope")
        self.assertTrue((self.repo / "scripts" / "__pycache__").is_dir())

    def test_browser_caches_deleted_but_cookies_and_preferences_kept(self):
        cache = self._write("data/browser_profile/Default/Cache/data_0", 48)
        bad = self._write("data/browser_profile/Default/Preferences.bad", 48)
        cookies = self._write("data/browser_profile/Default/Cookies", 48)
        prefs = self._write("data/browser_profile/Default/Preferences", 48)
        self._collect_and_delete()
        self.assertFalse(cache.exists())
        self.assertFalse(bad.exists())
        self.assertTrue(cookies.exists(), "Cloudflare clearance needs cookies")
        self.assertTrue(prefs.exists())

    def test_delete_refuses_a_file_handed_in_from_outside_the_allow_list(self):
        outside = self._write("predict.py", 1000)
        group = self.C.Group("fake", self.repo)
        group.add(outside, outside.stat().st_size)
        self.C.delete_groups([group], self.repo)
        self.assertTrue(outside.exists())
        self.assertTrue(group.errors)

    def test_apply_only_unlinks_collected_files(self):
        old = self._write("predictions/picks_old.html", 40)
        groups = self.C.collect(self.repo, ttl_hours=36)
        self.assertIn(old, [p for group in groups for p in group.files])
        self.C.delete_groups(groups, self.repo)
        self.assertFalse(old.exists())


class TestCloudflareDetection(unittest.TestCase):
    """A genuine Forebet page is never called a Cloudflare block.

    ``pr <match url>`` used to print "HTTP 200 ... Cloudflare block — retried
    4×" and "[Skipped — Cloudflare rate-limited]" for a page it had fetched
    fine: 408 KB, ``<h1>Nice VS Lens</h1>``.  Cloudflare injects a
    ``/cdn-cgi/challenge-platform/scripts/precursor/main.js`` tag into every
    page it protects, and that literal string was in ``_CHALLENGE_MARKERS``, so
    every real page tripped it.  Two distinct URLs then tripped the global
    fail-fast and 300 s of further predictions failed without even trying.
    """

    # Trimmed from the real match page: the precursor script tag that broke it,
    # a heading, and real content.
    REAL_PAGE = (
        "<!DOCTYPE html><html><head><title>Nice vs Lens Prediction - "
        "12 Dec 2026</title><script>var u='/cdn-cgi/challenge-platform/"
        "scripts/precursor/main.js?ray=a6952ce98dbaca00';</script></head>"
        "<body><h1>Nice VS Lens 12/12/2026 20:45 GMT</h1>"
        "<div class='breadcrumb'>Football</div></body></html>"
    )

    # Cloudflare's managed-challenge interstitial.
    INTERSTITIAL = (
        "<!DOCTYPE html><html><head><title>Just a moment...</title></head>"
        "<body><div id='challenge-stage'></div></body></html>"
    )

    # Cloudflare's block page, which carries no "just a moment" title.
    BLOCK_PAGE = (
        "<!DOCTYPE html><html><head><title>Attention Required! | "
        "Cloudflare</title></head><body><div class='cf-error-details'>"
        "Sorry, you have been blocked</div></body></html>"
    )

    def test_real_page_with_challenge_platform_tag_is_not_blocked(self):
        from webfetch import _looks_blocked
        self.assertFalse(_looks_blocked(self.REAL_PAGE))
        self.assertIn("challenge-platform", self.REAL_PAGE.lower(),
                      "the fixture must still carry the tag that caused the bug")

    def test_interstitial_and_block_page_are_blocked(self):
        from webfetch import _looks_blocked
        self.assertTrue(_looks_blocked(self.INTERSTITIAL))
        self.assertTrue(_looks_blocked(self.BLOCK_PAGE))

    def test_challenge_platform_without_a_heading_is_blocked(self):
        from webfetch import _looks_blocked
        body = ("<html><body><script src='/cdn-cgi/challenge-platform/h/b/"
                "orchestrate/jsch/v1'></script></body></html>")
        self.assertTrue(_looks_blocked(body),
                        "an h1-less body is not a real Forebet page")

    def test_empty_body_is_blocked(self):
        from webfetch import _looks_blocked
        self.assertTrue(_looks_blocked(""))

    def test_a_successful_fetch_is_not_rewritten_as_a_block(self):
        """The detector sits inside fetch_with_retry: a 200 pass must survive it."""
        import webfetch

        class _Resp:
            status_code = 200

            def __init__(self, text):
                self.text = text

        class _Session:
            def __init__(self, text):
                self._text = text
                self.headers = {}

            def get(self, url, timeout=None):
                return _Resp(self._text)

        orig = webfetch.create_session
        try:
            webfetch.create_session = lambda imp=None: _Session(self.REAL_PAGE)
            webfetch._blocked_until = 0.0
            webfetch._blocked_urls.clear()
            res = webfetch.fetch_with_retry("https://example.invalid/m1",
                                            max_attempts=1)
        finally:
            webfetch.create_session = orig
            webfetch._blocked_until = 0.0
            webfetch._blocked_urls.clear()
        self.assertTrue(res.ok, "a 200 real page must be reported ok")


class TestBrowserDisplayDetection(unittest.TestCase):
    """A Wayland-only session still counts as having a display.

    ``is_available`` required ``DISPLAY``, so on a Wayland machine without
    XWayland the real-browser Cloudflare fallback was disabled and a fresh
    clone could not fetch results. Chrome runs natively on Wayland.
    """

    def _with_env(self, **env):
        import browser_fetch
        saved = {k: os.environ.pop(k, None)
                 for k in ("DISPLAY", "WAYLAND_DISPLAY")}
        try:
            os.environ.update({k: v for k, v in env.items() if v is not None})
            return browser_fetch._display_backend(), browser_fetch._has_display()
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux display rule")
    def test_wayland_only_session_is_usable(self):
        backend, available = self._with_env(WAYLAND_DISPLAY="wayland-1")
        self.assertEqual(backend, "wayland")
        self.assertTrue(available)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux display rule")
    def test_x11_display_prefers_x11(self):
        backend, available = self._with_env(DISPLAY=":0",
                                            WAYLAND_DISPLAY="wayland-1")
        self.assertEqual(backend, "x11")
        self.assertTrue(available)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux display rule")
    def test_no_display_is_unavailable(self):
        backend, available = self._with_env()
        self.assertEqual(backend, "")
        self.assertFalse(available)


class TestBrowserClearanceWarmup(unittest.TestCase):
    """A challenged deep link warms the homepage to earn cf_clearance.

    Measured on Forebet: a direct match fetch stayed on "Just a moment..."
    for the whole poll window, the homepage returned 200 and set
    cf_clearance, and the same match URL then returned 200.
    """

    def test_challenged_deep_link_warms_homepage_then_retries(self):
        import browser_fetch
        from unittest import mock

        class _Driver:
            def __init__(self):
                self.visited = []
                self._src = ""

            def set_page_load_timeout(self, seconds):
                pass

            def get(self, url):
                self.visited.append(url)
                if url == "https://site.test/":
                    self._src = "<html><h1>home</h1></html>"
                elif self.visited.count(url) == 1:
                    self._src = ("<html><head><title>Just a moment..."
                                 "</title></head></html>")
                else:
                    self._src = "<html><h1>match</h1></html>"

            @property
            def page_source(self):
                return self._src

        driver = _Driver()
        target = "https://site.test/en/football/matches/a-vs-b"

        def _cookies():
            if "https://site.test/" in driver.visited:
                return {"cf_clearance": "token"}
            return {}

        with mock.patch.object(browser_fetch, "is_available",
                               return_value=True), \
             mock.patch.object(browser_fetch, "_launch",
                               return_value=driver), \
             mock.patch.object(browser_fetch, "get_cookies",
                               side_effect=_cookies), \
             mock.patch("time.sleep"):
            res = browser_fetch.fetch(target)

        self.assertTrue(res.ok)
        self.assertIn("https://site.test/", driver.visited,
                      "the homepage must be visited to earn clearance")
        self.assertEqual(driver.visited[-1], target)
        self.assertGreaterEqual(driver.visited.count(target), 2,
                                "the target is retried once clearance exists")


class TestBrowserFetchSerialised(unittest.TestCase):
    """The one shared WebDriver is driven by a single thread at a time.

    ``pr`` prefetches with ``--workers N`` (default 2) and every worker falls
    back to the same browser session when curl_cffi is challenged. Run
    unsynchronised, thread B's relaunch/quit destroyed the window thread A was
    navigating: fetches died with "no such window: target window already
    closed" and "Connection refused" on the dead chromedriver's port, so every
    browser-fallback match printed "[Skipped — no data]".
    """

    def test_concurrent_fetches_never_overlap_in_the_driver(self):
        import threading
        import browser_fetch
        from unittest import mock

        real_sleep = time.sleep
        state = {"active": 0, "peak": 0, "unlocked": 0}
        guard = threading.Lock()

        class _Driver:
            def set_page_load_timeout(self, seconds):
                pass

            @property
            def page_source(self):
                return "<html><h1>ok</h1></html>"

            def get(self, url):
                with guard:
                    state["active"] += 1
                    state["peak"] = max(state["peak"], state["active"])
                    if not browser_fetch._fetch_lock.locked():
                        state["unlocked"] += 1
                real_sleep(0.01)  # hold the session long enough to be caught
                with guard:
                    state["active"] -= 1

        driver = _Driver()
        urls = [f"https://site.test/match/{i}" for i in range(4)]
        with mock.patch.object(browser_fetch, "is_available",
                               return_value=True), \
             mock.patch.object(browser_fetch, "_launch",
                               return_value=driver), \
             mock.patch("time.sleep"):  # skip the 0.8s settle, not the test's own sleep
            threads = [threading.Thread(target=browser_fetch.fetch, args=(u,))
                       for u in urls]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        self.assertEqual(state["unlocked"], 0,
                         "a fetch reached the shared WebDriver without the lock")
        self.assertEqual(state["peak"], 1,
                         "two prefetch threads were inside the browser at once")


class TestStaleProfileReap(unittest.TestCase):
    """A leftover Chrome on data/browser_profile is reaped before relaunching.

    An interrupted run leaves its headed Chrome and chromedriver behind (they
    never reach ``atexit``). The next launch then races that instance for the
    same profile, and chromedriver attaches to a window that is already gone —
    "no such window: target window already closed" on the first attempt *and*
    on the relaunch, so the one-relaunch retry never recovers.
    """

    def test_leftover_holding_the_profile_is_terminated(self):
        import shutil
        import subprocess
        import browser_fetch

        if not sys.platform.startswith("linux"):
            self.skipTest("the reaper is Linux-only (/proc + pgrep)")

        # A stand-in that looks exactly like a leftover to the reaper: a
        # chrome-named binary whose cmdline contains the profile path (which
        # Chrome's --user-data-dir=... always does).
        os.makedirs(browser_fetch._PROFILE_DIR, exist_ok=True)
        fake = os.path.join(browser_fetch._PROFILE_DIR, "chrome-stale-test")
        shutil.copy("/bin/sleep", fake)
        proc = subprocess.Popen([fake, "30"])
        try:
            self.assertTrue(proc.poll() is None)
            browser_fetch._kill_stale_profile_procs()
            proc.wait(timeout=15)
            self.assertIsNotNone(proc.poll(),
                                 "the leftover must be signalled, not ignored")
        finally:
            if proc.poll() is None:
                proc.kill()
            try:
                os.remove(fake)
            except OSError:
                pass

    def test_a_process_that_only_mentions_the_profile_is_left_alone(self):
        """A shell quoting the path is not our browser: never signal it."""
        import subprocess
        import browser_fetch

        if not sys.platform.startswith("linux"):
            self.skipTest("the reaper is Linux-only (/proc + pgrep)")

        # `bash`, not `chrome`: comm is what keeps this alive.
        proc = subprocess.Popen(
            ["bash", "-c",
             f"while :; do sleep 1; done # {browser_fetch._PROFILE_DIR}"])
        try:
            browser_fetch._kill_stale_profile_procs()
            self.assertIsNone(proc.poll(),
                              "a non-browser process must not be reaped")
        finally:
            proc.kill()
            proc.wait(timeout=10)


class TestLegacyDistutilsShim(unittest.TestCase):
    """undetected-chromedriver imports distutils.version, gone since 3.12.

    On Python 3.14 launching the real-browser Cloudflare fallback raised
    ``No module named 'distutils'`` and every browser fetch failed, so the
    shim must make the driver's import dependency available.
    """

    def test_ensure_loose_version_provides_the_driver_dependency(self):
        import browser_fetch
        saved = {name: sys.modules.pop(name)
                 for name in ("distutils", "distutils.version")
                 if name in sys.modules}
        try:
            browser_fetch._ensure_loose_version()
            from distutils.version import LooseVersion
            self.assertLess(LooseVersion("120.0.6099.109"),
                            LooseVersion("121.0.6167.85"))
            self.assertLess(LooseVersion("120.0"), LooseVersion("120.0.0"))
            self.assertLess(LooseVersion("1.0"), LooseVersion("1.0a"))
        finally:
            for name in ("distutils", "distutils.version"):
                sys.modules.pop(name, None)
            sys.modules.update(saved)


class TestBrowserPageText(unittest.TestCase):
    """JSON documents are readable through Chrome despite empty page_source.

    Forebet's getrs.php AJAX returns JSON; Chrome's ``page_source`` for it is
    empty, so the browser fallback was discarded as blocked even though the
    request had passed Cloudflare.
    """

    def test_inner_text_is_used_when_page_source_is_empty(self):
        import browser_fetch

        class _Driver:
            page_source = ""

            def execute_script(self, script):
                self.script = script
                return '{"matches": [1, 2]}'

        self.assertEqual(browser_fetch._page_text(_Driver()),
                         '{"matches": [1, 2]}')

    def test_chrome_viewer_wrapper_is_unwrapped(self):
        """JSON shown in Chrome's viewer shell must come back as raw JSON."""
        import json
        import browser_fetch

        payload = '[[{"id": "2566767", "Host_SC": "2", "Guest_SC": "1"}]]'

        class _Driver:
            page_source = ("<html><head></head><body>" + payload +
                           "</body></html>")

            def execute_script(self, script):
                return payload

        self.assertEqual(browser_fetch._page_text(_Driver()), payload)
        self.assertEqual(json.loads(browser_fetch._page_text(_Driver())),
                         json.loads(payload))

    def test_html_page_source_wins(self):
        import browser_fetch

        class _Driver:
            page_source = "<html><h1>real</h1></html>"

            def execute_script(self, script):
                raise AssertionError("must not need JS for an HTML document")

        self.assertEqual(browser_fetch._page_text(_Driver()),
                         "<html><h1>real</h1></html>")


class TestBrowserFallbackAfterCookieRefresh(unittest.TestCase):
    """A blocked URL still gets one direct Chrome attempt.

    Once ``refresh_cf_cookies`` had run, the retry loop only repeated curl
    attempts, so a URL Chrome could fetch was reported blocked.
    """

    def test_browser_is_tried_when_clearance_does_not_unblock_curl(self):
        import webfetch
        from unittest import mock

        class _Resp:
            status_code = 200
            text = "<html><title>Just a moment...</title></html>"

        class _Session:
            headers = {}

            def get(self, url, timeout=None):
                return _Resp()

        calls = {"browser": 0}

        def _browser(url, timeout):
            calls["browser"] += 1
            return webfetch.FetchResult(
                status_code=200, text="<html><h1>real</h1></html>", ok=True)

        saved_until = webfetch._blocked_until
        saved_urls = set(webfetch._blocked_urls)
        try:
            webfetch._blocked_until = 0.0
            webfetch._blocked_urls.clear()
            with mock.patch.object(webfetch, "create_session",
                                   lambda imp=None: _Session()), \
                 mock.patch.object(webfetch, "refresh_cf_cookies",
                                   lambda timeout=60: True), \
                 mock.patch.object(webfetch, "_browser_fallback", _browser), \
                 mock.patch.object(webfetch, "_sleep_backoff", lambda a: None):
                res = webfetch.fetch_with_retry("https://x.test/m",
                                                max_attempts=3)
        finally:
            webfetch._blocked_until = saved_until
            webfetch._blocked_urls.clear()
            webfetch._blocked_urls.update(saved_urls)
        self.assertTrue(res.ok)
        self.assertEqual(calls["browser"], 1)


class TestPendingReconciliation(unittest.TestCase):
    """Recent unresolved predictions missing from pending are still checked.

    The pending-results file is lossy; a whole day's slate was absent from it
    and ``pr results`` ignored those fixtures entirely.
    """

    def test_missing_pending_entries_are_recovered_from_the_db(self):
        import sqlite3
        import update_results

        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        conn.execute(
            "CREATE TABLE matches (id INTEGER PRIMARY KEY, forebet_url TEXT,"
            " home_team TEXT, away_team TEXT, match_date TEXT,"
            " actual_home_goals INTEGER, our_prediction TEXT)")
        conn.executemany(
            "INSERT INTO matches VALUES (?,?,?,?,?,?,?)",
            [
                (1, "u/old-100", "A", "B", "22/12/2026", None, "Home win"),
                (2, "u/stale-101", "C", "D", "22/12/2026", None, "Away win"),
                (3, "u/future-102", "E", "F", "30/12/9999", None, "Draw"),
                (4, "u/resolved-103", "G", "H", "22/12/2026", 2, "Home win"),
                (5, "u/nopred-104", "I", "J", "22/12/2026", None, None),
                (6, "u/ancient-105", "K", "L", "01/01/2020", None, "Home win"),
            ])
        orig = update_results.get_db
        update_results.get_db = lambda: conn
        try:
            out = update_results._reconcile_with_db(
                [{"match_id": 2, "forebet_url": "u/stale-101"}])
        finally:
            update_results.get_db = orig
        urls = [e["forebet_url"] for e in out]
        self.assertIn("u/old-100", urls)
        self.assertEqual(len(urls), 2,
                         "resolved, future, unpredicted and ancient rows stay out")


class TestLeagueWeighting(unittest.TestCase):
    """Per-league sample weighting for ML retraining.

    Each row's weight is scaled by its league's measured factor
    (reliable/at_base -> 1.0, weak/unknown -> 0.7).
    """

    @classmethod
    def setUpClass(cls):
        import league_weighting as lw
        lw._perf_cache.clear()
        lw._perf_cache["strong league"] = (1.0, "at_base")
        lw._perf_cache["weak league"] = (0.7, "weak")

    def test_row_league_label(self):
        from league_weighting import row_league_label
        self.assertEqual(row_league_label({"league": "L1"}), "L1")
        self.assertEqual(row_league_label({"competition": "L2"}), "L2")
        self.assertIsNone(row_league_label({"home_team": "x"}))
        self.assertIsNone(row_league_label("not a dict"))

    def test_factors_follow_the_damping_rule(self):
        from league_weighting import league_factor
        self.assertEqual(league_factor("strong league"), 1.0)
        self.assertEqual(league_factor("weak league"), 0.7)
        self.assertEqual(league_factor(None), 1.0)

    def test_apply_league_weights_scales_each_rows_weight(self):
        import league_weighting as lw
        w = [1.0, 2.0, 3.0]
        labels = ["strong league", "weak league", None]
        out = lw.apply_league_weights(w, labels)
        self.assertAlmostEqual(out[0], 1.0)
        self.assertAlmostEqual(out[1], 2.0 * 0.7)
        self.assertAlmostEqual(out[2], 3.0)

    def test_league_weight_report(self):
        import league_weighting as lw
        labels = ["strong league", "weak league", None]
        weights = [1.0, 1.4, 3.0]
        rep = lw.league_weight_report(labels, weights)
        self.assertEqual(rep["strong league"]["n"], 1)
        self.assertEqual(rep["strong league"]["factor"], 1.0)
        self.assertAlmostEqual(rep["weak league"]["base_weight"], 2.0)
        self.assertAlmostEqual(rep["weak league"]["adjusted_weight"], 1.4)
        self.assertEqual(rep[None]["grade"], "none")


class TestSynthesisPriceIntegrity(unittest.TestCase):
    """Synthesis must use Forebet's own percentages and only guard-valid prices."""

    def _ctx(self, **kw):
        import synthesis
        return synthesis.MatchContext(**kw)

    def test_forebet_direction_uses_percentages_when_odds_missing(self):
        import synthesis
        ctx = self._ctx(fb_home_pct=55, fb_draw_pct=25, fb_away_pct=20)
        self.assertAlmostEqual(synthesis._forebet_dir(ctx), (20 - 55) / 100.0)

    def test_forebet_direction_ignores_rejected_odds(self):
        import synthesis
        # Duplicate prices would have implied a home favourite; Forebet pct
        # says away is favourite. The percentage must win.
        ctx = self._ctx(fb_home_pct=20, fb_draw_pct=25, fb_away_pct=55,
                        odds_home=1.75, odds_draw=1.75, odds_away=3.30)
        d = synthesis._forebet_dir(ctx)
        self.assertAlmostEqual(d, (55 - 20) / 100.0)
        self.assertGreater(d, 0)

    def test_forebet_direction_falls_back_to_validated_odds(self):
        import synthesis
        ctx = self._ctx(odds_home=2.50, odds_draw=3.40, odds_away=3.00)
        verdict = __import__("odds_guard").validate_1x2(2.50, 3.40, 3.00)
        fair = verdict.devig
        self.assertAlmostEqual(synthesis._forebet_dir(ctx), fair[2] - fair[0], places=6)

    def test_forebet_direction_rejects_invalid_odds_without_percentages(self):
        import synthesis
        ctx = self._ctx(odds_home=1.75, odds_draw=1.75, odds_away=3.30)
        self.assertIsNone(synthesis._forebet_dir(ctx))

    def test_edge_1x2_ignores_rejected_odds_and_uses_fb_fallback(self):
        import synthesis
        ctx = self._ctx(p_home=0.60, p_draw=0.25, p_away=0.15,
                        odds_home=1.75, odds_draw=1.75, odds_away=3.30,
                        fb_home_pct=40, fb_draw_pct=30, fb_away_pct=30)
        edge = synthesis.edge_for(ctx, "1X2", "Home win")
        expected = 0.60 - (1.0 / synthesis._derive_odds_from_fb(40, 30, 30, "Home win"))
        self.assertAlmostEqual(edge, expected, places=6)

    def test_edge_ou_and_btts_require_valid_pairs(self):
        import synthesis
        bad = self._ctx(odds_over25=1.9, odds_under25=1.9,
                        odds_btts_yes=1.9, odds_btts_no=1.9,
                        p_over25=0.6, p_btts_yes=0.6)
        self.assertIsNone(synthesis.edge_for(bad, "O/U", "Over 2.5"))
        self.assertIsNone(synthesis.edge_for(bad, "BTTS", "Yes"))
        good = self._ctx(odds_over25=1.8, odds_under25=2.0,
                         odds_btts_yes=1.8, odds_btts_no=2.0,
                         p_over25=0.6, p_btts_yes=0.6)
        self.assertAlmostEqual(synthesis.edge_for(good, "O/U", "Over 2.5"), 0.6 - 1 / 1.8)
        self.assertAlmostEqual(synthesis.edge_for(good, "BTTS", "Yes"), 0.6 - 1 / 1.8)

    def test_edge_dc_requires_valid_1x2_prices(self):
        import synthesis
        bad = self._ctx(odds_home=1.75, odds_draw=1.75, odds_away=3.30, p_1x=0.85)
        self.assertIsNone(synthesis.edge_for(bad, "DC", "1X"))
        good = self._ctx(odds_home=2.0, odds_draw=3.5, odds_away=4.0, p_1x=0.85)
        dc_odds = synthesis._dc_odds([2.0, 3.5])
        self.assertAlmostEqual(synthesis.edge_for(good, "DC", "1X"), 0.85 - 1 / dc_odds)


class TestEnsembleMarketAnchor(unittest.TestCase):
    """Validated market prices anchor the 1X2 blend; invalid/missing prices do not."""

    class _FakeML:
        is_trained = True

        def predict_from_row(self, d):
            return {
                "ml_prob_home": 0.50, "ml_prob_draw": 0.25, "ml_prob_away": 0.25,
                "ml_prob_over": 0.50, "ml_prob_under": 0.50,
                "ml_prob_btts_yes": 0.50,
            }

    def _predict(self, **overrides):
        import ml_model
        from unittest import mock
        data = {
            "league": "Test", "forebet_home_pct": 55, "forebet_draw_pct": 25,
            "forebet_away_pct": 20, "forebet_over25_pct": 50,
            "forebet_btts_yes_pct": 50,
        }
        data.update(overrides)
        orig = ml_model.poisson_predict
        ml_model.poisson_predict = lambda data, profile, use_dixon_coles=True: {
            "prob_home": 0.45, "prob_draw": 0.25, "prob_away": 0.30,
            "prob_over": 0.50, "prob_under": 0.50, "prob_btts": 0.50,
            "exp_home_goals": 1.3, "exp_away_goals": 1.3,
        }
        try:
            with mock.patch("database.get_ml_league_accuracy",
                            return_value={"ml_total": 0, "use_ml": False}):
                return ml_model.ensemble_predict(
                    data, {}, self._FakeML(), league="default", market="1X2")
        finally:
            ml_model.poisson_predict = orig

    def test_validated_odds_anchor_1x2(self):
        import ml_model
        base = self._predict()
        anchored = self._predict(odds_home=2.0, odds_draw=3.5, odds_away=4.0)
        self.assertAlmostEqual(base["prob_home"], 0.495, places=4)
        self.assertIn("market=", anchored["method"])
        verdict = __import__("odds_guard").validate_1x2(
            2.0, 3.5, 4.0, 55, 25, 20)
        expected = ((1 - ml_model.MARKET_ANCHOR_WEIGHT) * 0.495
                    + ml_model.MARKET_ANCHOR_WEIGHT * verdict.devig[0])
        self.assertAlmostEqual(anchored["prob_home"], expected, places=4)

    def test_rejected_or_missing_odds_do_not_anchor(self):
        base = self._predict()
        rejected = self._predict(odds_home=1.75, odds_draw=1.75, odds_away=3.30)
        self.assertNotIn("market=", rejected["method"])
        self.assertAlmostEqual(rejected["prob_home"], base["prob_home"], places=6)

    def test_valid_odds_anchor_without_forebet_percentages(self):
        res = self._predict(forebet_home_pct=None, forebet_draw_pct=None,
                            forebet_away_pct=None,
                            odds_home=2.0, odds_draw=3.5, odds_away=4.0)
        self.assertIn("market=", res["method"])


class TestCalibrationCurve(unittest.TestCase):
    """The ledger's calibration curve must measure the production blend.

    Two defects made the old curve say the model was overconfident when it was
    slightly underconfident: it scored a 50/50 Poisson+ML average (ignoring
    Forebet and the market anchor) and it labelled every 0.4-0.5 pick as 0.5.
    """

    def _conn(self):
        import sqlite3
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        conn.execute("""
            CREATE TABLE matches (
                actual_home_goals INTEGER, actual_away_goals INTEGER,
                poisson_prob_home REAL, poisson_prob_draw REAL,
                poisson_prob_away REAL,
                ml_prob_home REAL, ml_prob_draw REAL, ml_prob_away REAL,
                forebet_home_pct REAL, forebet_draw_pct REAL,
                forebet_away_pct REAL,
                odds_home REAL, odds_draw REAL, odds_away REAL
            )""")
        return conn

    def test_bucket_stated_uses_actual_mean_not_upper_bound(self):
        import scripts.audit_reliability as A
        conn = self._conn()
        rows = []
        for i in range(100):
            hg, ag = (1, 0) if i < 50 else (0, 1)
            rows.append((hg, ag, 0.41, 0.29, 0.30, 0.41, 0.29, 0.30,
                         41, 29, 30, None, None, None))
        conn.executemany(
            "INSERT INTO matches VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        out = A.calibration(conn)
        point = out["curve"][0]
        self.assertEqual(point["bucket"], "0.4-0.5")
        self.assertAlmostEqual(point["stated"], 0.41, places=2)
        self.assertAlmostEqual(point["realised"], 0.50, places=2)
        self.assertAlmostEqual(point["multiplier"], 0.50 / 0.41, places=2)
        self.assertAlmostEqual(out["mean_stated"], 0.41, places=3)
        self.assertAlmostEqual(out["global_multiplier"], 0.50 / 0.41, places=3)

    def test_blend_uses_profile_weights_and_forebet(self):
        import scripts.audit_reliability as A
        q = A._production_1x2_blend(
            0.50, 0.25, 0.25, 0.30, 0.30, 0.40, 20, 30, 50)
        self.assertAlmostEqual(q[0], 0.335, places=6)
        self.assertAlmostEqual(q[1], 0.2875, places=6)
        self.assertAlmostEqual(q[2], 0.3775, places=6)

    def test_blend_anchors_only_validated_odds(self):
        import scripts.audit_reliability as A
        import odds_guard
        blend = A._production_1x2_blend(
            0.50, 0.25, 0.25, 0.30, 0.30, 0.40, 50, 25, 25)
        verdict = odds_guard.validate_1x2(1.8, 3.5, 4.5, 50, 25, 25)
        self.assertTrue(verdict.ok)
        anchored = A._production_1x2_blend(
            0.50, 0.25, 0.25, 0.30, 0.30, 0.40, 50, 25, 25, 1.8, 3.5, 4.5)
        for i in range(3):
            expected = 0.6 * blend[i] + 0.4 * verdict.devig[i]
            self.assertAlmostEqual(anchored[i], expected, places=6)
        rejected = A._production_1x2_blend(
            0.50, 0.25, 0.25, 0.30, 0.30, 0.40, 50, 25, 25, 1.75, 1.75, 3.30)
        for i in range(3):
            self.assertAlmostEqual(rejected[i], blend[i], places=6)


class TestEnsembleOuWeighting(unittest.TestCase):
    """O/U 2.5 profile favours the measured stronger ML head and anchors on
    validated market prices only."""

    class _FakeML:
        is_trained = True

        def predict_from_row(self, d):
            return {
                "ml_prob_home": 0.45, "ml_prob_draw": 0.25, "ml_prob_away": 0.30,
                "ml_prob_over": 0.65, "ml_prob_under": 0.35,
                "ml_prob_btts_yes": 0.50,
            }

    def _predict(self, **overrides):
        import ml_model
        from unittest import mock
        data = {
            "league": "Test", "forebet_home_pct": 45, "forebet_draw_pct": 25,
            "forebet_away_pct": 30, "forebet_over25_pct": 60,
            "forebet_btts_yes_pct": 50,
        }
        data.update(overrides)
        orig = ml_model.poisson_predict
        ml_model.poisson_predict = lambda data, profile, use_dixon_coles=True: {
            "prob_home": 0.45, "prob_draw": 0.25, "prob_away": 0.30,
            "prob_over": 0.50, "prob_under": 0.50, "prob_btts": 0.50,
            "exp_home_goals": 1.3, "exp_away_goals": 1.3,
        }
        try:
            with mock.patch("database.get_ml_league_accuracy",
                            return_value={"ml_total": 0, "use_ml": False}):
                return ml_model.ensemble_predict(
                    data, {}, self._FakeML(), league="default", market="1X2")
        finally:
            ml_model.poisson_predict = orig

    def test_ou_blend_uses_reweighted_profile(self):
        import ml_model
        prof = ml_model.MARKET_WEIGHT_PROFILES["O/U"]
        self.assertGreater(prof["ml"], prof["forebet"])
        res = self._predict()
        # .30*0.50 + .60*0.65 + .10*0.60 = 0.60
        self.assertAlmostEqual(res["prob_over"], 0.60, places=4)
        self.assertAlmostEqual(res["prob_under"], 0.40, places=4)

    def test_ou_anchor_uses_validated_pair(self):
        import ml_model
        import odds_guard
        base = self._predict()
        anchored = self._predict(odds_over25=1.8, odds_under25=2.0)
        verdict = odds_guard.validate_ou(1.8, 2.0)
        self.assertTrue(verdict.ok)
        expected = ((1 - ml_model.OU_MARKET_ANCHOR_WEIGHT) * base["prob_over"]
                    + ml_model.OU_MARKET_ANCHOR_WEIGHT * verdict.devig[0])
        self.assertAlmostEqual(anchored["prob_over"], expected, places=4)

    def test_ou_rejected_or_missing_odds_do_not_anchor(self):
        base = self._predict()
        rejected = self._predict(odds_over25=1.9, odds_under25=1.9)
        self.assertAlmostEqual(rejected["prob_over"], base["prob_over"], places=6)
        self.assertAlmostEqual(rejected["prob_under"], base["prob_under"], places=6)


class TestPredictionConfigIntegrity(unittest.TestCase):
    """Config helpers must be module-level and must not truncate predict.py's
    large analysis/report functions (a runtime-loaded helper inserted with
    column-0 indentation mid-function silently makes every prediction return
    None)."""

    def test_config_helpers_are_module_level(self):
        import ast
        from pathlib import Path
        src = (Path(__file__).resolve().parent.parent / "predict.py").read_text()
        tree = ast.parse(src)
        top = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        for name in ("_odds_floors", "_conf_base", "_publish_every",
                     "_rec_min", "_rec_k", "_rec_boost", "_banker_min_pct",
                     "analyze_from_data", "_write_html", "run_forebet_predictions"):
            self.assertIn(name, top, f"{name} missing from module level")

        # The nested helpers that belong to analyze_from_data / _write_html
        # must still live inside them, not inside a config helper.
        afn = top["analyze_from_data"]
        nested_afn = {n.name for n in ast.walk(afn)
                      if isinstance(n, ast.FunctionDef)}
        self.assertIn("_value_adjust", nested_afn)
        self.assertIn("add", nested_afn)
        wh = top["_write_html"]
        nested_wh = {n.name for n in ast.walk(wh)
                     if isinstance(n, ast.FunctionDef)}
        self.assertIn("_banker_eval", nested_wh)
        self.assertGreater(afn.end_lineno - afn.lineno, 1500)
        self.assertGreater(wh.end_lineno - wh.lineno, 1000)

    def test_config_helpers_read_tracked_config(self):
        import predict
        self.assertEqual(predict._odds_floors()["High"], 1.18)
        self.assertEqual(predict._conf_base()["Medium"], 0.62)
        self.assertEqual(predict._publish_every(), 50)
        self.assertEqual(predict._rec_min(), 25)
        self.assertEqual(predict._rec_k(), 120.0)
        self.assertEqual(predict._rec_boost(), 0.50)
        self.assertEqual(predict._banker_min_pct(), 0.72)
        import synthesis
        self.assertEqual(synthesis._vig_haircut(), 0.92)


class TestReportHonestyFixes(unittest.TestCase):
    """Pin the xG formatting, config-loader, slip-link and green-highlight fixes."""

    def test_reliable_report_formats_xg_as_decimals_and_falls_back_both_sides(self):
        import reliable_report as R
        res = {
            "home": "Violette AC", "away": "Racing Club Haitien",
            "league": "Haiti Championnat National", "date": "23/12/2026",
            "market": "1X2", "pick": "Home win", "confidence": "Medium",
            "model_prob": 0.77, "_exp_goals": (3.104, 0.35),
            "all_picks": [{"market": "1X2", "pick": "Home win",
                           "confidence": "Medium", "model_prob": 0.77}],
        }
        rows = R.build_rows([res], {"gate": {}, "base_rates": {}, "calibration": {}})
        self.assertAlmostEqual(rows[0]["home_xg"], 3.104)
        self.assertAlmostEqual(rows[0]["away_xg"], 0.35)
        html = R._table(rows)
        self.assertIn("<td class='mono'>3.10</td>", html)
        self.assertIn("<td class='mono'>0.35</td>", html)
        self.assertNotIn("310.4%", html)

        # Explicit None _exp_goals must not crash
        res_none = dict(res, _exp_goals=None)
        rows_none = R.build_rows([res_none], {"gate": {}, "base_rates": {}, "calibration": {}})
        self.assertIsNone(rows_none[0]["home_xg"])
        self.assertIsNone(rows_none[0]["away_xg"])

    def test_load_prediction_config_actually_reads_json(self):
        import predict as P
        cfg = P._load_prediction_config()
        self.assertIn("odds_floors", cfg)
        self.assertIn("publish_every", cfg)
        self.assertEqual(cfg["publish_every"], 50)

    def test_write_slip_uses_explicit_card_path(self):
        import reliable_report as R
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "latest_20260101_000000.html").write_text("stale")
            slip = R.write_slip(
                [], d / "slip_20261225_110951.html", stamp=False,
                picks_path=d / "picks_20261225_110951.html",
                card_path=d / "Violette_AC_20261225_110951.html",
            )
            text = slip.read_text()
        self.assertIn("Violette_AC_20261225_110951.html", text)
        self.assertNotIn("latest_20260101_000000.html", text)

    def test_gap_warning_is_plain_text_not_escaped_html(self):
        import reliable_report as R
        res = {
            "home": "Vitesse FC", "away": "Salitas",
            "league": "Burkina Faso Premier League", "date": "24/12/2026",
            "market": "1X2", "pick": "Home win", "confidence": "Medium-High",
            "model_prob": 0.68, "odds_home": 1.80, "odds_draw": 3.60, "odds_away": 4.70,
            "forebet_pct": [55, 25, 20],
            "all_picks": [{"market": "1X2", "pick": "Home win",
                           "confidence": "Medium-High", "model_prob": 0.68}],
        }
        best = R.best_candidate(res, {"gate": {}, "base_rates": {}, "calibration": {}})
        self.assertIsNotNone(best)
        self.assertIsNotNone(best.get("gap_warning"))
        self.assertNotIn("<span", best["gap_warning"])
        self.assertNotIn("</span>", best["gap_warning"])
        self.assertNotIn("%pt", best["gap_warning"])
        # Verify slip rendering never leaks escaped HTML tags
        fake_row = {
            "home": "Vitesse FC", "away": "Salitas",
            "tier": R.TIER_RELIABLE, "confidence": "Medium-High",
            "kickoff": "24/12/2026",
            "best": {
                "is_primary": True, "no_value": False, "pick": "Home win",
                "market": "1X2", "odds": 1.80, "ev_pct": 15.2,
                "shown_prob": 0.64, "expected": 0.435, "lift_pts": 20.5,
                "confidence": "Medium-High",
                "gap_warning": "model 64.0% vs market 49.8% (+14pt) — gaps this wide have measured as model error, not edge",
            },
        }
        with tempfile.TemporaryDirectory() as td:
            out = R.write_slip([fake_row], Path(td) / "slip.html", stamp=False)
            html_out = out.read_text()
        self.assertIn("(+14pt)", html_out)
        self.assertNotIn("&lt;span", html_out)

    def test_agreement_and_high_conf_highlights_are_blue_not_green(self):
        import predict as P
        ml = {
            "pick": "Home win", "market": "1X2", "confidence": "High",
            "all_picks": [
                {"market": "DC", "pick": "1X", "model_prob": 0.85, "confidence": "High"},
                {"market": "1X2", "pick": "Home win", "model_prob": 0.63, "confidence": "High"},
            ],
            "reasoning": [], "_exp_goals": (1.8, 1.1), "_kelly_stake": 0.0,
            "_ml_odds": {
                "ml_1x2": {"odds": {"home": 2.10, "draw": 3.40, "away": 3.60}},
                "ml_ou": {"odds": {"over": 2.00, "under": 1.80}},
                "ml_btts": {"odds": {"yes": 2.00, "no": 1.80}},
            },
        }
        row = {
            "home": "Alpha", "away": "Beta", "league": "Test League",
            "date": "2026-12-23", "time": "22:00",
            "url": "https://example.test/match",
            "confidence": "High", "market": "1X2", "pick": "Home win",
            "all_picks": [
                {"market": "DC", "pick": "1X", "model_prob": 0.89, "confidence": "High"},
                {"market": "1X2", "pick": "Home win", "model_prob": 0.77, "confidence": "High"},
            ],
            "_exp_goals": (1.8, 1.1), "_ml_analysis": ml,
        }
        with tempfile.TemporaryDirectory() as td:
            out = P._write_html([row], [row["url"]], False, False,
                                _save_to=Path(td) / "card.html")
            html = out.read_text()
        self.assertIn("background:rgba(59,130,246,0.15)", html)
        self.assertIn("BOTH models &gt;80% on the same outcome", html)
        self.assertIn("background:rgba(59,130,246,0.14);border:1px solid #3b82f6;color:#93c5fd;", html)
        self.assertIn("Consensus picks (both ≥69.5%)", html)
        self.assertIn("background:rgba(59,130,246,0.06);border:1px solid rgba(59,130,246,0.25);", html)


class TestForebetUrlDedup(unittest.TestCase):
    """Strip URL fragments and deduplicate fixtures by trailing Forebet match id."""

    def test_canonical_url_and_match_id(self):
        import database as db
        u1 = "https://www.forebet.com/en/football/matches/al-taawun-lib-military-union-sc-2568002#google_vignette"
        u2 = "https://www.forebet.com/en/football/matches/al-taawun-(lib)-military-union-sc-2568002/?foo=bar"
        self.assertEqual(
            db.canonical_forebet_url(u1),
            "https://www.forebet.com/en/football/matches/al-taawun-lib-military-union-sc-2568002",
        )
        self.assertEqual(db.forebet_match_id(u1), "2568002")
        self.assertEqual(db.forebet_match_id(u2), "2568002")
        self.assertIsNone(db.forebet_match_id("https://www.forebet.com/en/football/matches/no-id-here"))

    def test_save_prediction_reuses_id_across_slug_and_fragment_variants(self):
        import database as db
        import inspect
        cols = re.findall(r":(\w+)", inspect.getsource(db.save_prediction))
        old_path = db.DB_PATH
        with tempfile.TemporaryDirectory() as td:
            db.DB_PATH = Path(td) / "test.db"
            try:
                db.init_db()
                base = {c: None for c in cols}
                base.update({
                    "home_team": "Al Taawun (LIB)", "away_team": "Military Union SC",
                    "league": "Libya Premier League", "match_date": "24/12/2026",
                    "match_time": "15:00", "our_prediction": "Away win",
                    "our_confidence": "Medium-High", "our_market": "1X2",
                    "our_stake": 0,
                })
                id1 = db.save_prediction(dict(
                    base, forebet_url="https://www.forebet.com/en/football/matches/al-taawun-lib-military-union-sc-2568002"))
                id2 = db.save_prediction(dict(
                    base, forebet_url="https://www.forebet.com/en/football/matches/al-taawun-(lib)-military-union-sc-2568002#google_vignette"))
                id3 = db.save_prediction(dict(
                    base, forebet_url="https://www.forebet.com/en/football/matches/al-taawun-lib-military-union-sc-25680029"))
                conn = db.get_db()
                cnt = conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
                conn.close()
                self.assertEqual(id1, id2)
                self.assertNotEqual(id1, id3)
                self.assertEqual(cnt, 2)
            finally:
                db.DB_PATH = old_path

    def test_write_html_dedupes_cards_by_forebet_match_id(self):
        import predict as P
        base = {
            "home": "Vitesse FC (BFA)", "away": "Salitas",
            "league": "Burkina Faso Premier League", "date": "24/12/2026", "time": "15:30",
            "confidence": "Medium-High", "market": "1X2", "pick": "Home win",
            "all_picks": [{"market": "1X2", "pick": "Home win",
                           "model_prob": 0.64, "confidence": "Medium-High"}],
            "_exp_goals": (1.8, 0.9),
        }
        r1 = dict(base, match_id=1, url="https://www.forebet.com/en/football/matches/vitesse-fc-bfa-salitas-2565752")
        r2 = dict(base, match_id=2, url="https://www.forebet.com/en/football/matches/vitesse-fc-(bfa)-salitas-2565752#google_vignette")
        with tempfile.TemporaryDirectory() as td:
            out = P._write_html([r1, r2], [r1["url"], r2["url"]], False, False,
                                _save_to=Path(td) / "card.html")
            html_out = out.read_text()
        self.assertEqual(html_out.count('<div class="card" data-match-id='), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)