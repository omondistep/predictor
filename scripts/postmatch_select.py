"""Post-Mortem Phase 1: select matches to analyze.

Reads resolved matches from history.db, drops already-analyzed ids
(data/postmatch/analyzed.json unless --redo), collapses duplicates by
trailing Forebet match id (keeping earliest row), applies an optional
league filter, and takes the first N (default 12).

Writes data/postmatch/batch_<batch>.json with {"batch", "match_ids", "created_at"}.
"""

import argparse
import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DB = REPO / "history.db"
OUT_DIR = REPO / "data/postmatch"
ANALYZED = OUT_DIR / "analyzed.json"
DEFAULT_LIMIT = 12


def trailing_forebet_id(url: str) -> str | None:
    """Extract the trailing Forebet match id from a URL."""
    if not url:
        return None
    m = re.search(r"-(\d+)(?:$|/|\?)", url.strip().rstrip("/"))
    return m.group(1) if m else None


def main() -> None:
    ap = argparse.ArgumentParser(description="Select matches for postmortem analysis")
    ap.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    ap.add_argument("--league", type=str, default=None)
    ap.add_argument("--redo", action="store_true", default=False)
    args = ap.parse_args()

    if args.limit > 25:
        print(f"Refusing to analyze {args.limit} matches (>25).")
        print("Proceed in batches of at most 12 if you really want that many.")
        raise SystemExit(1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    analyzed_ids: set[int] = set()
    if not args.redo and ANALYZED.exists():
        try:
            analyzed_ids = set(json.loads(ANALYZED.read_text()).get("match_ids", []))
        except (json.JSONDecodeError, OSError) as exc:
            print(f"Warning: could not read {ANALYZED}: {exc}; proceeding without it")

    # Also drop match ids that already have a finding file: those fixtures
    # were analyzed in an earlier batch (the analyzed.json bookkeeping can lag).
    finding_ids: set[int] = set()
    for f in OUT_DIR.glob("findings/match_*.json"):
        m = re.search(r"match_(\d+)\.json$", f.name)
        if m:
            finding_ids.add(int(m.group(1)))
    if not args.redo and finding_ids:
        analyzed_ids |= finding_ids

    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    rows = con.execute(
        """
        SELECT id, match_date, league, home_team, away_team, forebet_url
        FROM matches
        WHERE our_prediction IS NOT NULL
          AND actual_home_goals IS NOT NULL
        ORDER BY match_date DESC, id DESC
        LIMIT 200
        """
    ).fetchall()
    con.close()

    # Drop already-analyzed fixtures.
    candidates = [r for r in rows if r["id"] not in analyzed_ids]
    dropped = len(rows) - len(candidates)

    # Collapse duplicates by trailing Forebet match id, keep earliest row.
    seen: dict[str, sqlite3.Row] = {}
    for r in candidates:
        fid = trailing_forebet_id(r["forebet_url"])
        if fid is None:
            # No usable id: keep the row keyed by its own id (no dedupe possible).
            key = f"id:{r['id']}"
        else:
            key = f"fid:{fid}"
        if key not in seen:
            seen[key] = r
    deduped = list(seen.values())

    # Re-sort to preserve the "most recent first" ordering after dedupe.
    deduped.sort(key=lambda r: (r["match_date"] or "", r["id"]), reverse=True)

    # League filter (exact match on stored league string).
    if args.league:
        before = len(deduped)
        deduped = [r for r in deduped if (r["league"] or "") == args.league]
        print(f"League filter '{args.league}': {before} -> {len(deduped)}")

    chosen = deduped[: args.limit]
    match_ids = [r["id"] for r in chosen]

    batch = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    batch_file = OUT_DIR / f"batch_{batch}.json"
    batch_file.write_text(
        json.dumps(
            {
                "batch": batch,
                "match_ids": match_ids,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "limit": args.limit,
                "league": args.league,
                "redo": args.redo,
                "dropped_already_analyzed": dropped,
            },
            indent=2,
        )
        + "\n"
    )

    print(f"Resolved matches found: {len(rows)}")
    print(f"Already analyzed (dropped): {dropped}")
    print(f"After dedupe: {len(deduped)}")
    print(f"Chosen this batch ({len(chosen)}): {match_ids}")
    print(f"Wrote {batch_file}")

    if not match_ids:
        print("nothing new to analyze")
        raise SystemExit(0)


if __name__ == "__main__":
    main()
