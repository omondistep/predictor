"""Refresh (or restore) the tracked database snapshot used by the installers.

``history.db`` is gitignored: it is large and changes on every run, so a fresh
clone starts without one (and importing ``database`` silently creates an empty
schema).  ``seed/history.db.gz`` carries a compressed, consistent snapshot that
``scripts/install.sh`` / ``scripts/install.ps1`` restore when ``history.db`` is
missing or has no matches.

Refresh it after big state changes, then commit the result:

    .venv/bin/python scripts/snapshot_db.py

Recover a clobbered checkout explicitly (refuses a non-empty DB without
``--force``):

    .venv/bin/python scripts/snapshot_db.py --restore --force
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import sqlite3
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "history.db"
OUT = ROOT / "seed" / "history.db.gz"
META = ROOT / "seed" / "db_snapshot.json"


def _match_count(path: Path) -> int:
    if not path.exists() or path.stat().st_size == 0:
        return 0
    try:
        conn = sqlite3.connect(str(path))
        try:
            return conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
        finally:
            conn.close()
    except sqlite3.Error:
        return 0


def snapshot() -> int:
    if not DB.exists():
        print(f"ERROR: {DB} does not exist", file=sys.stderr)
        return 1

    src = sqlite3.connect(str(DB))
    try:
        matches = src.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
        if matches == 0:
            print("ERROR: refusing to snapshot an empty database (0 matches)",
                  file=sys.stderr)
            return 1
        calibration = src.execute("SELECT COUNT(*) FROM calibration_log").fetchone()[0]

        OUT.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / "history.db"
            dst = sqlite3.connect(str(tmp))
            try:
                src.backup(dst)
            finally:
                dst.close()
            with open(tmp, "rb") as f, gzip.open(OUT, "wb", compresslevel=9) as g:
                shutil.copyfileobj(f, g)
    finally:
        src.close()

    meta = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "matches": matches,
        "calibration_log": calibration,
        "snapshot": str(OUT.relative_to(ROOT)),
        "snapshot_bytes": OUT.stat().st_size,
        "restored_by": ["scripts/install.sh", "scripts/install.ps1"],
    }
    META.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Wrote {OUT.relative_to(ROOT)} "
          f"({OUT.stat().st_size / 1048576:.1f} MB) from {matches} matches, "
          f"{calibration} calibration rows")
    return 0


def restore(force: bool = False) -> int:
    if not OUT.exists():
        print(f"ERROR: no snapshot at {OUT}", file=sys.stderr)
        return 1
    current = _match_count(DB)
    if current and not force:
        print(f"ERROR: {DB.name} already holds {current} matches; "
              f"pass --force to replace it", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(dir=ROOT) as td:
        tmp = Path(td) / "history.db"
        with gzip.open(OUT, "rb") as f, open(tmp, "wb") as out:
            shutil.copyfileobj(f, out)

        conn = sqlite3.connect(str(tmp))
        try:
            integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
            matches = conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
        finally:
            conn.close()
        if integrity != "ok" or matches == 0:
            print(f"ERROR: snapshot failed validation "
                  f"(integrity={integrity}, matches={matches})", file=sys.stderr)
            return 1

        for suffix in ("-wal", "-shm"):
            Path(str(DB) + suffix).unlink(missing_ok=True)
        os.replace(tmp, DB)

    print(f"Restored {DB.name} from {OUT.relative_to(ROOT)} "
          f"({DB.stat().st_size / 1048576:.1f} MB, {matches} matches)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--restore", action="store_true",
                    help="restore history.db from the snapshot instead of creating one")
    ap.add_argument("--force", action="store_true",
                    help="with --restore, replace a history.db that already has matches")
    args = ap.parse_args()
    return restore(force=args.force) if args.restore else snapshot()


if __name__ == "__main__":
    sys.exit(main())
