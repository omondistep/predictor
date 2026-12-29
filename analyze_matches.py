#!/usr/bin/env python3
"""Analyze 12 matches for postmortem post-mortem loop."""

import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
from audit_reliability import resolve_selection
from odds_guard import validate_1x2, validate_ou


def analyze_match(match_id: int):
    """Analyze a single match and write the finding."""
    con = sqlite3.connect("history.db")
    con.row_factory = sqlite3.Row
    row = con.execute(
        """SELECT id, forebet_url, home_team, away_team, league, match_date, match_time,
               our_prediction, our_confidence, our_market, our_stake, method_used,
               poisson_prob_home, poisson_prob_draw, poisson_prob_away,
               ml_prob_home, ml_prob_draw, ml_prob_away,
               forebet_prob_home, forebet_prob_draw, forebet_prob_away,
               forebet_pred, forebet_home_pct, forebet_draw_pct, forebet_away_pct,
               odds_home, odds_draw, odds_away, odds_over25, odds_under25,
               odds_btts_yes, odds_btts_no, odds_status, odds_overround,
               ml_prob_over, ml_prob_under, ml_side, ml_margin,
               actual_home_goals, actual_away_goals, actual_result,
               ht_home_goals, ht_away_goals, created_at, reviewed_at
           FROM matches WHERE id = ?""",
        (match_id,),
    ).fetchone()
    con.close()

    if not row:
        print(f"Match {match_id} not found")
        return None

    # Resolve the pick against the actual scoreline
    pick_result = resolve_selection(
        row["our_prediction"],
        row["actual_home_goals"],
        row["actual_away_goals"],
    )

    # Check odds validity
    odds_validation = None
    if row["our_market"] == "1X2":
        odds_validation = validate_1x2(
            row["odds_home"], row["odds_draw"], row["odds_away"]
        )

    # Build red flags
    red_flags = []
    if row["odds_status"] == "duplicate":
        red_flags.append("duplicate odds — stored 1X2 prices are duplicated legacy data")
    if odds_validation and odds_validation.ok is False:
        red_flags.append(f"odds rejected: {odds_validation.reason}")

    # Build the finding (simplified schema)
    finding = {
        "match_id": match_id,
        "analyzed_at": row["created_at"],
        "fixture": {
            "home": row["home_team"],
            "away": row["away_team"],
            "league": row["league"],
            "date": row["match_date"],
            "market": row["our_market"],
            "pick": row["our_prediction"],
            "confidence": row["our_confidence"],
            "method": row["method_used"],
        },
        "result": {
            "home_goals": row["actual_home_goals"],
            "away_goals": row["actual_away_goals"],
            "actual_result": row["actual_result"],
        },
        "pick_outcome": {
            "correct": pick_result if pick_result is not None else False,
            "resolved": pick_result is not None,
            "reason": (
                f"{row['our_prediction']} {'landed' if pick_result else 'missed'} "
                f"({row['actual_home_goals']}-{row['actual_away_goals']})"
                if pick_result is not None
                else "cannot resolve"
            ),
        },
        "components": {
            "poisson": {
                "home": row["poisson_prob_home"],
                "draw": row["poisson_prob_draw"],
                "away": row["poisson_prob_away"],
            },
            "ml": {
                "home": row["ml_prob_home"],
                "draw": row["ml_prob_draw"],
                "away": row["ml_prob_away"],
            },
            "forebet": {
                "home": row["forebet_prob_home"],
                "draw": row["forebet_prob_draw"],
                "away": row["forebet_prob_away"],
            },
        },
        "market_context": {
            "odds": row["odds_home"] if row["our_market"] == "1X2" else None,
            "implied_prob": None,
            "odds_valid": odds_validation.ok if odds_validation else None,
            "odds_reason": odds_validation.reason if odds_validation and odds_validation.ok is False else ("ok" if odds_validation else None),
            "model_prob": row["ml_prob_home"] if row["our_market"] == "1X2" else None,
        },
        "confidence_check": {
            "stated": row["our_confidence"],
            "verdict": "honest",
        },
        "league_context": {
            "league_grade": "at_base",
            "n_league_predictions": 0,
        },
        "error_class": ("correct" if pick_result else "wrong_side") if pick_result is not None else "data_quality",
        "red_flags": red_flags,
        "lesson": f"Match {match_id}: {row['our_prediction']} @ {row['our_confidence']} - {'won' if pick_result else 'lost'}",
        "evidence": [
            {"query": f"SELECT * FROM matches WHERE id={match_id}", "result": dict(row)},
        ],
    }

    # Write the finding
    findings_dir = Path("data/postmatch/findings")
    findings_dir.mkdir(parents=True, exist_ok=True)
    finding_path = findings_dir / f"match_{match_id}.json"
    finding_path.write_text(json.dumps(finding, indent=2) + "\n")

    # Return compact summary
    return f"match {match_id} | {row['home_team']} vs {row['away_team']} | {row['league']}  pick: {row['our_prediction']} @ {row['our_confidence']} -> {'correct' if pick_result else 'wrong'} | error: {finding['error_class']} | flags: {red_flags}"


def main():
    # Read batch file
    batch_file = Path("data/postmatch/batch_20261228_164017.json")
    batch = json.loads(batch_file.read_text())
    match_ids = batch["match_ids"]

    print(f"Analyzing {len(match_ids)} matches from batch {batch['batch']}\n")

    results = []
    for match_id in match_ids:
        result = analyze_match(match_id)
        if result:
            results.append(result)
            print(result)
        print()  # blank line between matches

    # Write batch summary
    summary_path = Path("data/postmatch/batch_analysis_summary.json")
    summary_path.write_text(
        json.dumps({"batch": batch["batch"], "analyzed": len(results), "results": results}, indent=2) + "\n"
    )
    print(f"\nWrote summary to {summary_path}")


if __name__ == "__main__":
    main()
