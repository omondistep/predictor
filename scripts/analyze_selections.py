#!/usr/bin/env python3
"""Audit a pasted `pr` selection list: filter, settle by real market, find leaks.

The report's selection line (``Your Pick: Home``) is ambiguous: it is also used
for a 1X double chance and for DNB.  Settling those as 1X2 turns DC wins into
losses and feeds the wrong labels back into calibration.  This script maps each
selection to its stored market in history.db, applies the reserve fixture gate,
deduplicates re-predictions, and prints evidence from both the slate and the
full history before any model change is considered.

Usage:
  .venv/bin/python scripts/analyze_selections.py data/selections.txt
  .venv/bin/python scripts/analyze_selections.py data/selections.txt --json
"""

import argparse
import difflib
import json
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from reserve_filter import is_reserve_fixture, reserve_reason  # noqa: E402

DATE_RE = re.compile(r"^(\d{2})/(\d{2})/(\d{2})(?:/(\d{2}))?\s+(\d{2}:\d{2})$")
ODDS_RE = re.compile(r"^\d+(?:\.\d+)?$")


def _team_line(line):
    for sep in (" – ", " - ", " vs "):
        if sep in line:
            parts = line.split(sep, 1)
            if len(parts) == 2 and all(p.strip() for p in parts):
                return parts[0].strip(), parts[1].strip()
    return None


LABELS = {"odds", "market", "your pick:", "results:", "game id:"}


def _value_after(lines, label, offset=1):
    for i, line in enumerate(lines):
        if line.strip().lower() == label.lower():
            for j in range(i + offset, min(i + offset + 4, len(lines))):
                v = lines[j].strip()
                if not v or v == ":":
                    continue
                if v.lower() in LABELS or DATE_RE.match(v):
                    break
                return v
    return None


def parse(text):
    """Parse the pasted block format into one record per fixture."""
    lines = [ln.rstrip() for ln in text.splitlines()]
    starts = [i for i, ln in enumerate(lines) if _team_line(ln.strip())]
    out = []
    for n, start in enumerate(starts):
        end = starts[n + 1] if n + 1 < len(starts) else len(lines)
        block = [ln.strip() for ln in lines[start:end]]
        teams = _team_line(block[0])
        if not teams:
            continue
        home, away = teams
        odds = _value_after(block, "odds")
        market = _value_after(block, "market")
        pick = None
        for ln in block:
            m = re.match(r"your pick:\s*(.*)$", ln, re.I)
            if m:
                pick = m.group(1).strip() or None
        result = _value_after(block, "results:")
        gid = _value_after(block, "game id:")
        date = None
        for ln in block:
            m = DATE_RE.match(ln)
            if m:
                dd, mm, yy, _cent, _time = m.groups()
                date = f"{dd}/{mm}/20{yy}"
                break
        status = "pending"
        if result and "CAN" in result.upper():
            status = "cancelled"
        elif result:
            status = "resolved"
        out.append({
            "home": home, "away": away,
            "odds": float(odds) if odds and ODDS_RE.match(odds) else None,
            "market": market or "", "pick": pick, "raw_result": result,
            "game_id": gid, "date": date, "status": status,
        })
    return out


def dedupe(rows):
    seen = {}
    for r in rows:
        key = (r["home"].lower(), r["away"].lower(), (r["pick"] or "").lower(), r["market"].lower())
        old = seen.get(key)
        if old is None or (old["status"] != "resolved" and r["status"] == "resolved"):
            seen[key] = r
    return list(seen.values())


def load_db(con):
    rows = con.execute(
        "SELECT * FROM matches WHERE match_date LIKE '/11/2026' OR match_date LIKE '28/11/2026' "
        "OR match_date LIKE '29/11/2026'"
    ).fetchall()
    return [dict(r) for r in rows]


def _norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def match_db(row, db):
    best, score = None, 0.0
    for d in db:
        s = max(
            difflib.SequenceMatcher(None, _norm(row["home"]), _norm(d["home_team"] or "")).ratio(),
            difflib.SequenceMatcher(None, _norm(row["away"]), _norm(d["away_team"] or "")).ratio(),
            difflib.SequenceMatcher(None, _norm(row["home"]), _norm(d["away_team"] or "")).ratio(),
            difflib.SequenceMatcher(None, _norm(row["away"]), _norm(d["home_team"] or "")).ratio(),
        )
        if s > score:
            best, score = d, s
    return best if score >= 0.55 else None


def settle(row, dbrow):
    """Return (outcome, effective_market). outcome: True/False/None (push/skip)."""
    raw = (row["raw_result"] or "").replace("-", ":")
    try:
        hg, ag = [int(x) for x in raw.split(":")[:2]]
    except (ValueError, IndexError):
        return None, "unsettled"
    pick = row["pick"] or ""
    m = (dbrow or {}).get("our_market") or ""
    p = (dbrow or {}).get("our_prediction") or ""
    if m == "DC" and p in ("1X", "X2", "12"):
        return {"1X": hg >= ag, "X2": ag >= hg, "12": hg != ag}[p], "DC " + p
    if m == "DNB" and pick in ("Home", "Away") and p in ("Home win", "Away win"):
        if hg == ag:
            return None, "DNB push"
        side = "Home" if hg > ag else "Away"
        want = "Home" if p == "Home win" else "Away"
        return side == want, "DNB " + want
    if m in ("1X2", "", None) and pick in ("Home", "Away"):
        return (hg > ag) if pick == "Home" else (ag > hg), "1X2"
    line = row["market"]
    if "Over/Under" in line or "O/U" in line or re.match(r"(OVER|UNDER)", pick, re.I):
        if pick.upper().startswith("OVER"):
            return hg + ag > float(pick.split()[-1]), "O/U " + pick
        if pick.upper().startswith("UNDER"):
            return hg + ag < float(pick.split()[-1]), "O/U " + pick
    if line == "Double Chance" or pick in ("1 OR 2", "X OR 2", "1 OR X", "X OR 1"):
        return {
            "1 OR 2": hg != ag, "X OR 2": ag >= hg,
            "1 OR X": hg >= ag, "X OR 1": ag <= hg,
        }.get(pick), "DC " + pick
    return None, "skip: market mismatch"


def band(odds):
    if odds is None:
        return "unknown"
    if odds <= 1.20:
        return "<=1.20"
    if odds <= 1.40:
        return "1.21-1.40"
    if odds <= 1.60:
        return "1.41-1.60"
    if odds <= 1.80:
        return "1.61-1.80"
    return ">1.80"


def history_validation(con):
    out = {}
    q = """SELECT our_prediction, forebet_draw_pct, actual_result,
                  CASE our_prediction WHEN 'Home win' THEN odds_home
                                      WHEN 'Away win' THEN odds_away END o
           FROM matches
           WHERE reviewed=1 AND our_market='1X2'
             AND our_prediction IN ('Home win','Away win')
             AND actual_result IN ('Home win','Away win','Draw')"""
    agg = defaultdict(lambda: [0, 0])
    for r in con.execute(q):
        b = band(r["o"])
        agg[b][0] += 1
        agg[b][1] += r["actual_result"] == r["our_prediction"]
    out["by_odds"] = {b: {"n": n, "hit": round(w / n, 4)} for b, (n, w) in sorted(agg.items())}

    agg = defaultdict(lambda: [0, 0])
    for r in con.execute(q):
        v = r["forebet_draw_pct"]
        b = "unknown" if v is None else (
            "<26" if v < 26 else "26-29" if v < 30 else "30-33" if v < 34
            else "34-37" if v < 38 else ">=38"
        )
        agg[b][0] += 1
        agg[b][1] += r["actual_result"] == r["our_prediction"]
    out["by_forebet_draw"] = {b: {"n": n, "hit": round(w / n, 4)} for b, (n, w) in sorted(agg.items())}
    return out


def analyse(text, db_path):
    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    rows = dedupe(parse(text))
    db = load_db(con)
    blocked, assessable = [], []
    for r in rows:
        if is_reserve_fixture(r["home"], r["away"]):
            r["blocked_by"] = reserve_reason(r["home"], r["away"])
            blocked.append(r)
            continue
        r["dbrow"] = match_db(r, db)
        if r["status"] == "resolved" and r["pick"]:
            r["outcome"], r["effective_market"] = settle(r, r["dbrow"])
            if r["outcome"] is not None:
                assessable.append(r)
    naive = []
    for r in assessable:
        if r["pick"] not in ("Home", "Away"):
            continue
        s = (r["raw_result"] or "").replace("-", ":")
        m = re.match(r"\d+[:]\d+", s)
        if m:
            hg, ag = [int(x) for x in m.group(0).split(":")]
            naive.append(((hg > ag) if r["pick"] == "Home" else (ag > hg),
                          bool(r["outcome"])))
    naive_w = sum(n for n, _ in naive)
    corrected_w = sum(c for _, c in naive)
    mis_settled = sum(n != c for n, c in naive)
    wins = sum(bool(r["outcome"]) for r in assessable)
    by_band = defaultdict(lambda: [0, 0])
    for r in assessable:
        by_band[band(r["odds"])][0] += 1
        by_band[band(r["odds"])][1] += bool(r["outcome"])
    losses = [r for r in assessable if r["outcome"] is False]
    draws = [r for r in losses if len(set(r["raw_result"].replace("-", ":").split(":")[:2])) == 1]
    conflicts = defaultdict(set)
    for r in rows:
        conflicts[(r["home"].lower(), r["away"].lower())].add(str(r["pick"]))
    conflicts = {k: sorted(v) for k, v in conflicts.items() if len(v) > 1}
    result = {
        "unique_selections": len(rows),
        "cancelled": sum(r["status"] == "cancelled" for r in rows),
        "pending": sum(r["status"] == "pending" for r in rows),
        "reserve_blocked": [{"home": r["home"], "away": r["away"], "pick": r["pick"],
                             "reason": r["blocked_by"]} for r in blocked],
        "assessable": len(assessable),
        "wins": wins,
        "hit_rate": round(wins / len(assessable), 4) if assessable else None,
        "naive_1x2_hit": round(naive_w / len(naive), 4) if naive else None,
        "corrected_same_subset_hit": round(corrected_w / len(naive), 4) if naive else None,
        "mis_settled": mis_settled,
        "draw_losses": len(draws),
        "loss_share_from_draws": round(len(draws) / len(losses), 4) if losses else None,
        "by_odds_band": {b: {"n": n, "hit": round(w / n, 4)} for b, (n, w) in sorted(by_band.items())},
        "conflicting_selections": conflicts,
        "history": history_validation(con),
    }
    con.close()
    return result


def print_report(res):
    print(f"unique selections after dedupe: {res['unique_selections']}")
    print(f"cancelled: {res['cancelled']}  pending/unplayed: {res['pending']}  "
          f"reserve-blocked: {len(res['reserve_blocked'])}")
    print(f"assessable: {res['assessable']}  wins: {res['wins']}  "
          f"hit rate: {res['hit_rate']:.1%}" if res['hit_rate'] is not None else "no assessable picks")
    if res["naive_1x2_hit"] is not None:
        print(f"same subset, naive 1X2 settlement: {res['naive_1x2_hit']:.1%} vs "
              f"market-correct {res['corrected_same_subset_hit']:.1%} "
              f"({res['mis_settled']} picks mis-settled)")
    print(f"losses that were draws: {res['draw_losses']} "
          f"({res['loss_share_from_draws']:.0%} of all losses)" if res["loss_share_from_draws"] is not None else "")
    print("\nby quoted odds band:")
    for b, v in res["by_odds_band"].items():
        print(f"  {b:<10} n={v['n']:>3}  hit={v['hit']:>6.1%}")
    if res["reserve_blocked"]:
        print("\nreserve/youth fixtures that must never be staked:")
        for r in res["reserve_blocked"]:
            print(f"  {r['home']} - {r['away']}  pick={r['pick']}  [{r['reason'][0]}]")
    if res["conflicting_selections"]:
        print("\nsame fixture with conflicting selections across blocks:")
        for (h, a), picks in res["conflicting_selections"].items():
            print(f"  {h} - {a}: {picks}")
    print("\nhistory validation (resolved 1X2 Home/Away picks):")
    print("  odds band:")
    for b, v in res["history"]["by_odds"].items():
        print(f"    {b:<10} n={v['n']:>6}  hit={v['hit']:>6.1%}")
    print("  Forebet draw%:")
    for b, v in res["history"]["by_forebet_draw"].items():
        print(f"    {b:<10} n={v['n']:>6}  hit={v['hit']:>6.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="file containing the pasted selection blocks")
    ap.add_argument("--db", default=str(ROOT / "history.db"))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    text = Path(args.path).read_text(encoding="utf-8")
    res = analyse(text, args.db)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print_report(res)


if __name__ == "__main__":
    main()
