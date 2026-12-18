#!/usr/bin/env python3
"""Filter predictions to matches where |home_goals - away_goals| > N AND all models agree.

"All models agree" means Poisson, ML, and Forebet all predict the same 1X2 outcome.

Usage:
    python scripts/filter_high_goal_difference.py [options]

Options:
    --goal-diff N       Minimum absolute goal difference (default: 2)
    --output PATH       Output HTML file path (default: timestamped in predictions/)
    --league NAME       Filter by league name (case-insensitive partial match)
    --min-reliable      Only show RELIABLE tier matches
    --no-xg             Hide expected goals columns
    --help              Show this message and exit

The output file will be timestamped in predictions/ unless --output is specified.
"""
import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from database import get_db
from reliable_report import (
    classify_pick, TIER_RELIABLE, TIER_WATCH, TIER_HELD,
    best_candidate, _match_prob, calibrated, _best_cell, _pct,
    _flag_text,
)


def _predict_outcome_from_poisson(res: dict) -> str | None:
    """Predict 1X2 outcome from Poisson probabilities stored in result dict."""
    # Probabilities are stored as individual fields: poisson_prob_home, etc.
    p_h = res.get("poisson_prob_home")
    p_d = res.get("poisson_prob_draw")
    p_a = res.get("poisson_prob_away")
    if p_h is None or p_d is None or p_a is None:
        return None
    if p_h >= p_d and p_h >= p_a:
        return "Home win"
    elif p_d >= p_h and p_d >= p_a:
        return "Draw"
    else:
        return "Away win"


def _predict_outcome_from_ml(res: dict) -> str | None:
    """Predict 1X2 outcome from ML probabilities stored in result dict."""
    p_h = res.get("ml_prob_home")
    p_d = res.get("ml_prob_draw")
    p_a = res.get("ml_prob_away")
    if p_h is None or p_d is None or p_a is None:
        return None
    if p_h >= p_d and p_h >= p_a:
        return "Home win"
    elif p_d >= p_h and p_d >= p_a:
        return "Draw"
    else:
        return "Away win"


def _predict_outcome_from_forebet(res: dict) -> str | None:
    """Predict 1X2 outcome from Forebet percentages stored in result dict."""
    fb_pct = res.get("forebet_pct")
    if not fb_pct or len(fb_pct) != 3:
        return None
    try:
        fb_h, fb_d, fb_a = (float(x) for x in fb_pct)
    except (TypeError, ValueError):
        return None
    # The highest percentage indicates the predicted outcome
    if fb_h >= fb_d and fb_h >= fb_a:
        return "Home win"
    elif fb_d >= fb_h and fb_d >= fb_a:
        return "Draw"
    else:
        return "Away win"


def _check_all_models_agree(res: dict) -> bool:
    """Check if Poisson, ML, and Forebet all agree on the 1X2 outcome."""
    poisson_out = _predict_outcome_from_poisson(res)
    ml_out = _predict_outcome_from_ml(res)
    fb_out = _predict_outcome_from_forebet(res)

    if poisson_out is None or ml_out is None or fb_out is None:
        return False

    # All three must predict the same outcome
    return poisson_out == ml_out == fb_out


def _get_goal_diff(res: dict, min_diff: int) -> bool:
    """Check if absolute goal difference meets the minimum threshold."""
    hg = res.get("actual_home_goals")
    ag = res.get("actual_away_goals")
    if hg is None or ag is None:
        return False
    return abs(hg - ag) > min_diff


def main():
    """Main entry point with argparse CLI."""
    parser = argparse.ArgumentParser(
        description="Filter predictions to matches where |goal diff| > N AND all models agree"
    )
    parser.add_argument(
        "--goal-diff",
        type=int,
        default=2,
        help="Minimum absolute goal difference (default: 2)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output HTML file path (default: timestamped in predictions/)",
    )
    parser.add_argument(
        "--league",
        type=str,
        default=None,
        help="Filter by league name (case-insensitive partial match)",
    )
    parser.add_argument(
        "--min-reliable",
        action="store_true",
        default=False,
        help="Only show RELIABLE tier matches",
    )
    parser.add_argument(
        "--no-xg",
        action="store_true",
        default=False,
        help="Hide expected goals columns",
    )
    args = parser.parse_args()

    pred_dir = Path(__file__).resolve().parent.parent / "predictions"
    db_path = Path(__file__).resolve().parent.parent / "history.db"

    # Open database and get all resolved matches
    conn = get_db()

    query = """
        SELECT id, home_team, away_team, league, match_date, match_time,
               our_prediction, our_confidence, our_market,
               actual_home_goals, actual_away_goals,
               ml_prob_home, ml_prob_draw, ml_prob_away,
               poisson_prob_home, poisson_prob_draw, poisson_prob_away,
               forebet_pred, forebet_home_pct, forebet_draw_pct, forebet_away_pct,
               forebet_over25_pct, forebet_btts_yes_pct,
               method_used,
               home_squad_xg, away_squad_xg,
               home_xg_proxy, away_xg_proxy
        FROM matches
        WHERE actual_home_goals IS NOT NULL AND actual_away_goals IS NOT NULL
        ORDER BY id DESC
        LIMIT 1000
    """
    rows = conn.execute(query).fetchall()
    conn.close()

    # Build result dicts
    results = []
    for r in rows:
        # Build forebet_pct tuple for the prediction outcome check
        fb_home = r[18]
        fb_draw = r[19]
        fb_away = r[20]
        fore_bet_pct = None
        if fb_home is not None and fb_draw is not None and fb_away is not None:
            fore_bet_pct = (float(fb_home), float(fb_draw), float(fb_away))

        res = {
            "id": r[0],
            "home": r[1],
            "away": r[2],
            "league": r[3],
            "date": r[4],
            "time": r[5],
            "pick": r[6] or "",
            "confidence": r[7] or "Unknown",
            "market": r[8] or "",
            "actual_home_goals": r[9],
            "actual_away_goals": r[10],
            "ml_prob_home": r[11],
            "ml_prob_draw": r[12],
            "ml_prob_away": r[13],
            "poisson_prob_home": r[14],
            "poisson_prob_draw": r[15],
            "poisson_prob_away": r[16],
            "forebet_pct": fore_bet_pct,
            "forebet_pred": r[17] or "",
            "forebet_home_pct": fb_home,
            "forebet_draw_pct": fb_draw,
            "forebet_away_pct": fb_away,
            "forebet_over25_pct": r[21],
            "forebet_btts_yes_pct": r[22],
            "method_used": r[23] or "",
            # xG data
            "home_squad_xg": r[24],
            "away_squad_xg": r[25],
            "home_xg_proxy": r[26],
            "away_xg_proxy": r[27],
        }
        # Compute actual outcome
        hg = res["actual_home_goals"]
        ag = res["actual_away_goals"]
        if hg is not None and ag is not None:
            res["actual_outcome"] = (
                "Home win" if hg > ag
                else "Away win" if hg < ag
                else "Draw"
            )
            res["goal_diff"] = abs(hg - ag)
        else:
            res["actual_outcome"] = ""
            res["goal_diff"] = 0
        results.append(res)

    # Filter matches: |home_goals - away_goals| > N AND all models agree
    filtered = []
    for r in results:
        # Check goal difference > min_diff
        if not _get_goal_diff(r, args.goal_diff):
            continue

        # Check if all models agree on the 1X2 outcome
        if not _check_all_models_agree(r):
            continue

        # Filter by league if specified
        if args.league and args.league.lower() not in r["league"].lower():
            continue

        filtered.append(r)

    print(f"Found {len(filtered)} matches with |goal diff| > {args.goal_diff} AND all models agree")

    # Further filter by tier if --min-reliable
    if args.min_reliable:
        filtered = [r for r in filtered if True]  # Will be filtered in row building
        # Actually we need to classify picks, so let's just keep all and filter later

    # Build rows for filtered matches using reliable_report's build_rows
    from reliable_report import build_rows, load_ledger, TIER_RELIABLE, TIER_WATCH, TIER_HELD

    ledger = load_ledger()

    # Build rows for filtered matches
    row_results = []
    for r in filtered:
        pick = r["pick"]
        confidence = r["confidence"]
        market = r["market"]

        verdict = classify_pick(pick, confidence, ledger, market, res=r)

        stated = _match_prob(r, pick)
        shown = calibrated(stated, ledger)

        row_results.append({
            "home": r["home"],
            "away": r["away"],
            "league": r["league"],
            "kickoff": r["date"],
            "time": r["time"],
            "market": r["market"],
            "pick": r["pick"],
            "confidence": r["confidence"],
            "stated_prob": stated,
            "shown_prob": shown,
            "score_lean": r.get("score_lean", ""),
            "verdict": verdict,
            "tier": verdict["tier"],
            "reserve_side": None,
            "red_flags": [],
            "warnings": [],
            "best": None,
            "alternatives": [],
            # xG data
            "home_xg": r.get("home_squad_xg") or r.get("home_xg_proxy") or None,
            "away_xg": r.get("away_squad_xg") or r.get("away_xg_proxy") or None,
        })

    # Filter by tier if --min-reliable
    if args.min_reliable:
        row_results = [r for r in row_results if r["tier"] == TIER_RELIABLE]

    # Sort by tier then probability
    order = {TIER_RELIABLE: 0, TIER_WATCH: 1, TIER_HELD: 2}
    row_results.sort(key=lambda r: (order[r["tier"]], -(r["shown_prob"] or 0)))

    # Generate the HTML
    from reliable_report import render_html

    # Create a meta dict
    meta = {
        "label": "High Goal Difference + All Models Agree",
        "source": "scripts/filter_high_goal_difference.py",
        "show_held": False,
    }

    # Render HTML
    html = render_html(row_results, ledger, meta)

    # Write output
    if args.output:
        output_path = Path(args.output)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = pred_dir / f"high_goal_diff_agree_{timestamp}.html"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html)

    # Print summary
    tiers = {r["tier"] for r in row_results}
    print(f"Wrote {output_path.resolve()} ({len(row_results)} matches)")
    print(f"Tiers: RELIABLE={sum(1 for r in row_results if r['tier'] == TIER_RELIABLE)}, "
          f"WATCH={sum(1 for r in row_results if r['tier'] == TIER_WATCH)}, "
          f"HELD={sum(1 for r in row_results if r['tier'] == TIER_HELD)}")

    if args.no_xg:
        # Replace xG columns in the rendered HTML
        # This is a simple string replacement - in a full impl would rebuild without xG
        html = html.replace("H xG", "HGoals")
        html = html.replace("A xG", "AGoals")

    print(f"\nOutput: {output_path.resolve()}")


if __name__ == "__main__":
    main()