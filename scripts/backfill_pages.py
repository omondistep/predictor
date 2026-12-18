#!/usr/bin/env python3
"""Backfill HT scores and bookmaker odds for resolved matches by re-reading
their Forebet pages with the *current* parsers.

Two defects this repairs:

* ``ht_home_goals``/``ht_away_goals`` are NULL on ~32k resolved matches, which
  keeps every ``1H`` reliability bucket HELD and flattens ``_HT_SHARES`` to
  global ratios.  Forebet match pages carry the HT score in
  ``<span class="ht_scr">(X - Y)</span>``.
* ~88% of stored odds fail ``odds_guard`` (``favourite_mismatch`` /
  ``duplicate`` — the legacy parser wrote the same three prices into the
  wrong slots).  The current ``_parse_odds`` assigns them correctly: a row
  stored as 1.39/6.31/4.38 re-parses as 6.31/4.38/1.39 and validates ``ok``.
  This is a re-read of the authoritative page, not a guess — prices are only
  written back when ``odds_guard`` accepts them.

Resumable: rows already having HT scores and ``odds_status='ok'`` are skipped,
so interrupting and re-running continues where it left off.  Only
``actual_home_goals IS NOT NULL`` matches are touched — upcoming fixtures get
fresh odds at predict time anyway.

Usage:
    .venv/bin/python scripts/backfill_pages.py --limit 200
    .venv/bin/python scripts/backfill_pages.py --sleep 1.0   # full run, many hours
"""

import argparse
import sqlite3
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit", type=int, default=0,
                    help="max matches to process this run (0 = all)")
    ap.add_argument("--sleep", type=float, default=1.5,
                    help="seconds between page fetches (be polite to Forebet)")
    ap.add_argument("--db", default=str(REPO / "history.db"))
    args = ap.parse_args()

    import odds_guard
    from forebet_scraper import ForebetScraper

    conn = sqlite3.connect(args.db)
    conn.row_factory = sqlite3.Row
    q = ("SELECT id, forebet_url, home_team, away_team, odds_status, "
         "forebet_home_pct, forebet_draw_pct, forebet_away_pct "
         "FROM matches "
         "WHERE actual_home_goals IS NOT NULL "
         "AND forebet_url IS NOT NULL AND forebet_url != '' "
         "AND (ht_home_goals IS NULL "
         "     OR odds_status IS NULL OR odds_status != 'ok') "
         "ORDER BY id")
    if args.limit:
        q += f" LIMIT {int(args.limit)}"
    rows = conn.execute(q).fetchall()
    print(f"{len(rows)} resolved match(es) missing HT scores and/or usable odds")
    if not rows:
        return

    ht_got = odds_got = pages_empty = errors = 0
    t0 = time.time()
    for i, r in enumerate(rows, 1):
        try:
            s = ForebetScraper(r["forebet_url"])
            # fetch() only downloads; run just the parsers we need —
            # _parse_score (HT pair), _parse_odds (1X2 + O/U 2.5 + BTTS).
            ok = s.fetch()
            if ok:
                s._parse_score()
                s._parse_odds()
            d = s.data if ok else {}

            sets, vals = [], []
            hh, ha = d.get("ht_home_goals"), d.get("ht_away_goals")
            if hh is not None and ha is not None:
                sets.append("ht_home_goals=?, ht_away_goals=?")
                vals += [hh, ha]
                ht_got += 1

            h, dr, a = (d.get("odds_home"), d.get("odds_draw"),
                        d.get("odds_away"))
            # A row already validated 'ok' keeps its odds — the re-parse is
            # only allowed to repair, never to downgrade, a good price.
            if (r["odds_status"] != "ok"
                    and all(isinstance(x, (int, float)) for x in (h, dr, a))):
                # Validate against the stored Forebet percentages — the
                # favourite-agreement check is what catches scrambled slots.
                v = odds_guard.validate_1x2(
                    h, dr, a, r["forebet_home_pct"], r["forebet_draw_pct"],
                    r["forebet_away_pct"])
                if v.ok:
                    sets.append("odds_home=?, odds_draw=?, odds_away=?")
                    vals += [h, dr, a]
                    o25, u25 = d.get("odds_over25"), d.get("odds_under25")
                    by, bn = d.get("odds_btts_yes"), d.get("odds_btts_no")
                    if all(isinstance(x, (int, float)) for x in (o25, u25)) \
                            and odds_guard.validate_ou(o25, u25):
                        sets.append("odds_over25=?, odds_under25=?")
                        vals += [o25, u25]
                    if all(isinstance(x, (int, float)) for x in (by, bn)) \
                            and odds_guard.validate_ou(by, bn):
                        sets.append("odds_btts_yes=?, odds_btts_no=?")
                        vals += [by, bn]
                    sets.append("odds_status='ok'")
                    odds_got += 1
                else:
                    sets.append("odds_status=?")
                    vals.append(f"reparse_{v.reason}")
            elif ok and r["odds_status"] != "ok":
                pages_empty += 1

            if sets:
                vals.append(r["id"])
                conn.execute(
                    f"UPDATE matches SET {', '.join(sets)} WHERE id=?", vals)
                conn.commit()
        except Exception as e:
            errors += 1
            print(f"  [{i}] {r['home_team']} vs {r['away_team']}: {e}",
                  file=sys.stderr)
        if i % 50 == 0:
            rate = i / max(time.time() - t0, 1)
            print(f"  … {i}/{len(rows)}  ht={ht_got} odds={odds_got} "
                  f"empty={pages_empty} err={errors}  ({rate:.2f}/s)")
        time.sleep(args.sleep)

    print(f"done: {ht_got} HT scores, {odds_got} odds triplets repaired, "
          f"{pages_empty} pages without parseable data, {errors} errors — "
          f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
