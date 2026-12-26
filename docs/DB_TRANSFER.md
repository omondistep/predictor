# Transferring Updated DB to a New Predictor Install

The predictor system uses a seed-based snapshot approach to ensure the database transfers cleanly to new installs on both Windows and Linux.

## Core Mechanism

- **DB source**: `seed/history.db.gz` (compressed snapshot)
- **JSON state**: `seed/data/pending_results.json`, `leagues_db.json`, `predictions.json`
- **Never transfer**: raw `history.db` file directly — always use the snapshot
- **Staleness check**: `seed/db_snapshot.json` records date/counts
- **Recovery after clobber**: `scripts/snapshot_db.py --restore --force` (stop processes first)

## Steps to Transfer an Updated DB

### 1. Create/Refresh the DB Snapshot (after state changes)

```bash
.venv/bin/python scripts/snapshot_db.py
```

This compresses the current `history.db` into `seed/history.db.gz`. The script refuses to run on an empty DB, so ensure there's data first.

### 2. Copy JSON state files to seed

```bash
cp data/pending_results.json data/leagues_db.json data/predictions.json seed/data/
```

These three JSON files capture the non-DB state that the installer restores.

### 3. Commit the updated snapshots

```bash
git add seed/ ml_models/
git commit -m "Update DB snapshot and seed data"
```

The `seed/db_snapshot.json` file records the snapshot's date, match count, and calibration rows for visibility without decompressing.

### 4. On the new machine - fresh install

**Linux/macOS:**
```bash
git clone <repo-url> predictor
cd predictor
bash scripts/install.sh
```

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy Bypass -File scripts\install.ps1
```

The installer will:
- Restore `history.db` from `seed/history.db.gz` (if missing/empty)
- Restore `data/{pending_results,leagues_db,predictions}.json` from `seed/data/`
- Verify ML models load from git
- Install the `pr` command

## Key Points

| Aspect | Detail |
|--------|--------|
| **DB source** | `seed/history.db.gz` (compressed snapshot) |
| **JSON state** | `seed/data/pending_results.json`, `leagues_db.json`, `predictions.json` |
| **Never transfer** | Raw `history.db` file directly — always use the snapshot |
| **Staleness check** | `seed/db_snapshot.json` records date, match count, calibration rows |
| **Recovery after clobber** | `scripts/snapshot_db.py --restore --force` (stop running processes first) |

## Verification

After a new install, confirm the DB transferred correctly:

```bash
sqlite3 history.db "SELECT COUNT(*) as total, SUM(CASE WHEN actual_home_goals IS NOT NULL THEN 1 ELSE 0 END) as with_results FROM matches;"
```

This should match the counts recorded in `seed/db_snapshot.json`.

## Summary Checklist

- [ ] Run `scripts/snapshot_db.py` after any DB state change
- [ ] Copy `data/*.json` files to `seed/data/`
- [ ] Commit `seed/` and `ml_models/` to git
- [ ] On new machine, run the appropriate install script
- [ ] Verify DB counts match expected values