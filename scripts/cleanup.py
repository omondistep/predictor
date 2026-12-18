#!/usr/bin/env python3
"""Retention cleanup: delete generated files older than 36 hours.

The repo accumulates timestamped reports (``predictions/``), Python bytecode
(``__pycache__``) and Chrome caches under ``data/browser_profile``.  All of it
is regenerated on demand, but nothing removes it, so the folder grows forever.

This script deletes *only* an explicit allow-list of generated paths:

* every regular file inside ``predictions/`` (the whole directory is generated
  and gitignored -- source, the database and ``seed/`` are never touched);
  partial progress snapshots (``Reliable Picks — 521/1521 done``) are removed
  early, keeping only the newest one while a run may still be refreshing it;
* ``*.pyc`` / ``*.pyo`` files inside ``__pycache__`` directories;
* Chrome's cache directories inside ``data/browser_profile`` and the runaway
  ``Preferences.bad`` file -- never ``Cookies``, ``Local State`` or the rest of
  the profile, because that profile is what keeps Cloudflare clearance.

Everything else is out of scope by construction, symlinks are never followed,
and a file is re-checked against the allow-list immediately before unlinking.

Dry run is the default; pass ``--apply`` to actually delete.  ``--install-timer``
installs a persistent systemd user timer that runs it hourly.

Usage:
    scripts/cleanup.py                     # show what would be deleted
    scripts/cleanup.py --apply             # delete now
    scripts/cleanup.py --apply --verbose   # ...and list every file
    scripts/cleanup.py --install-timer     # hourly cleanup from now on
    scripts/cleanup.py --uninstall-timer
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TTL_HOURS = 36.0

# The whole directory is generated output (gitignored).  history.db is the
# authoritative record; these HTML files are disposable views.
GENERATED_DIRS = ("predictions",)

# Local bytecode caches are re-created the next time Python imports the module.
PYC_SUFFIXES = (".pyc", ".pyo")
PYCACHE_DIR_NAME = "__pycache__"

# Cache-only paths inside the persistent Chrome profile.  Deleting the profile
# itself would throw away the cf_clearance cookie it exists to keep.
BROWSER_CACHE_DIRS = (
    "Default/Cache",
    "Default/Code Cache",
    "Default/GPUCache",
    "Default/DawnGraphiteCache",
    "Default/DawnWebGPUCache",
    "Default/ShaderCache",
    "Default/GrShaderCache",
    "Default/Service Worker/CacheStorage",
    "Default/Service Worker/ScriptCache",
    "Default/Shared Dictionary",
    "component_crx_cache",
    "extensions_crx_cache",
    "GPUPersistentCache",
)
# Chrome ignores this malformed preferences dump; it is not the live config.
BROWSER_STRAY_FILES = ("Default/Preferences.bad",)

# Huge or generated trees we never walk while hunting for __pycache__.
WALK_EXCLUDED_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "node_modules",
    "browser_profile",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "ml_models",
}

UNIT_NAME = "football-predictor-cleanup"

# A mid-run progress snapshot, e.g. "Reliable Picks — 521/1521 done".  These
# are never valid predictions: they describe a prefix of a slate.  They are
# collected even before the TTL, because a 1,521-match run used to leave one
# per 50 matches (and their paired slips).
_PARTIAL_TITLE = re.compile(
    r"<title>Reliable Picks\s*[—-]\s*\d+/\d+ done</title>")
_PICKS_STAMP = re.compile(r"^picks_(\d{8}_\d{6})\.html$")


# ── Collection ──────────────────────────────────────────────────────────────

@dataclass
class Group:
    """One allow-listed target root and the old files found under it."""

    name: str
    root: Optional[Path] = None
    files: list[Path] = field(default_factory=list)
    byte_total: int = 0
    skipped: list[str] = field(default_factory=list)
    prune_roots: list[Path] = field(default_factory=list)
    deleted_files: int = 0
    deleted_bytes: int = 0
    errors: list[str] = field(default_factory=list)

    def add(self, path: Path, size: int) -> None:
        if path in self.files:
            return
        self.files.append(path)
        self.byte_total += size


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def _old_files(root: Path, cutoff: float) -> Iterable[tuple[Path, int]]:
    """Yield ``(file, size)`` for regular, old, non-symlink files under root.

    ``followlinks=False`` plus an explicit symlink skip means a planted link in
    ``predictions/`` can never make the cleanup reach outside the repo.
    """
    if not root.exists() or root.is_symlink() or not root.is_dir():
        return
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(
            d for d in dirnames
            if not (Path(dirpath) / d).is_symlink()
        )
        for name in filenames:
            path = Path(dirpath) / name
            try:
                if path.is_symlink() or not path.is_file():
                    continue
                stat = path.stat()
            except OSError:
                continue
            if stat.st_mtime <= cutoff:
                yield path, stat.st_size


def _partial_report_files(pred_dir: Path) -> list[Path]:
    """Partial ``picks_*`` snapshots (and their slips) that are safe to drop.

    A run used to stamp a new ``picks_*``/``slip_*`` pair every 50 matches, so a
    1,521-match slate left dozens of snapshots, each titled
    ``Reliable Picks — 521/1521 done``.  Such a file is never a complete
    prediction: it describes a prefix of the slate.

    The newest partial is kept because it may be the live progress view of a
    run still in flight.  Older partials are stale, and *any* partial older
    than a completed ``picks_*`` report is superseded.  The paired slip is
    removed with its picks file.
    """
    if not pred_dir.is_dir():
        return []
    partial: list[Path] = []
    complete: list[Path] = []
    for path in sorted(pred_dir.glob("picks_*.html")):
        if path.is_symlink() or not path.is_file():
            continue
        if not _PICKS_STAMP.match(path.name):
            continue
        try:
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                head = fh.read(8192)
        except OSError:
            continue
        (partial if _PARTIAL_TITLE.search(head) else complete).append(path)
    if not partial:
        return []

    stale: set[Path] = set(partial[:-1])      # keep the newest live snapshot
    if complete:
        newest_complete = complete[-1].name
        stale.update(p for p in partial if p.name < newest_complete)

    out: list[Path] = []
    for path in sorted(stale):
        out.append(path)
        stamp = _PICKS_STAMP.match(path.name).group(1)
        slip = pred_dir / f"slip_{stamp}.html"
        if slip.is_file() and not slip.is_symlink():
            out.append(slip)
    return out


def _iter_pycache_dirs(repo: Path) -> Iterable[Path]:
    for dirpath, dirnames, _ in os.walk(repo, followlinks=False):
        here = Path(dirpath)
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in WALK_EXCLUDED_DIRS
            and not (here / d).is_symlink()
        )
        if here.name == PYCACHE_DIR_NAME:
            yield here
            dirnames[:] = []


def browser_profile_in_use(profile: Path) -> tuple[bool, str]:
    """Best-effort check that no Chrome process owns ``profile``.

    Deleting a live Chrome cache can corrupt an in-flight run, so when it is
    impossible to tell (e.g. no pgrep on Windows) the safe default is "in use".
    """
    if not profile.exists():
        return False, ""
    target = str(profile.resolve())
    proc = Path("/proc")
    if sys.platform.startswith("linux") and proc.is_dir():
        for entry in os.scandir(proc):
            if not entry.name.isdigit():
                continue
            try:
                cmdline = (Path(entry.path) / "cmdline").read_bytes()
            except OSError:
                continue
            if target in cmdline.replace(b"\0", b" ").decode("utf-8", "replace"):
                return True, f"Chrome is using {target} (pid {entry.name}) — skipped"
        return False, ""
    pgrep = shutil.which("pgrep")
    if pgrep:
        try:
            result = subprocess.run(
                [pgrep, "-f", target], capture_output=True, text=True, timeout=10
            )
        except OSError:
            return True, "cannot check for a running Chrome — skipped"
        if result.returncode == 0:
            return True, f"Chrome is using {target} — skipped"
        return False, ""
    return True, "cannot check for a running Chrome — skipped"


def collect(
    repo: Path = REPO_ROOT,
    ttl_hours: float = DEFAULT_TTL_HOURS,
    now: Optional[float] = None,
) -> list[Group]:
    """Build the list of old files that the allow-list permits deleting."""
    cutoff = (now if now is not None else time.time()) - ttl_hours * 3600
    groups: list[Group] = []

    for rel in GENERATED_DIRS:
        group = Group(rel, repo / rel)
        for path, size in _old_files(group.root, cutoff):
            group.add(path, size)
        # Partial progress snapshots are never valid reports, so they do not
        # wait for the TTL.  Group.add() dedupes against the old-file sweep.
        for path in _partial_report_files(group.root):
            try:
                group.add(path, path.stat().st_size)
            except OSError:
                continue
        if group.files:
            group.prune_roots.append(group.root)
        groups.append(group)

    pycache = Group(PYCACHE_DIR_NAME, repo)
    for cache_dir in _iter_pycache_dirs(repo):
        for path, size in _old_files(cache_dir, cutoff):
            if path.suffix in PYC_SUFFIXES:
                pycache.add(path, size)
        pycache.prune_roots.append(cache_dir)
    groups.append(pycache)

    profile = repo / "data" / "browser_profile"
    browser = Group("browser_profile caches", profile)
    if profile.exists():
        in_use, reason = browser_profile_in_use(profile)
        if in_use:
            browser.skipped.append(reason)
        else:
            for rel in BROWSER_CACHE_DIRS:
                cache_root = profile / rel
                for path, size in _old_files(cache_root, cutoff):
                    browser.add(path, size)
                if cache_root.is_dir():
                    browser.prune_roots.append(cache_root)
            for rel in BROWSER_STRAY_FILES:
                path = profile / rel
                try:
                    if (path.is_file() and not path.is_symlink()
                            and path.stat().st_mtime <= cutoff):
                        browser.add(path, path.stat().st_size)
                except OSError:
                    continue
    groups.append(browser)
    return groups


# ── Deletion ────────────────────────────────────────────────────────────────

def is_allowed(path: Path, repo: Path = REPO_ROOT) -> bool:
    """Final pre-unlink check: the file must sit in an allow-listed location."""
    if path.is_symlink():
        return False
    resolved = path.resolve()
    if not _is_under(resolved, repo):
        return False
    for rel in GENERATED_DIRS:
        if _is_under(resolved, repo / rel):
            return True
    if PYCACHE_DIR_NAME in resolved.parts and resolved.suffix in PYC_SUFFIXES:
        return True
    profile = repo / "data" / "browser_profile"
    for rel in BROWSER_CACHE_DIRS:
        if _is_under(resolved, profile / rel):
            return True
    for rel in BROWSER_STRAY_FILES:
        if resolved == (profile / rel).resolve():
            return True
    return False


def _prune_empty_dirs(roots: Iterable[Path]) -> None:
    seen: set[Path] = set()
    for root in roots:
        if not root.is_dir() or root.is_symlink() or root in seen:
            continue
        seen.add(root)
        for dirpath, _dirnames, _filenames in os.walk(
                root, topdown=False, followlinks=False):
            path = Path(dirpath)
            if path.is_symlink():
                continue
            keep_root = path == root and root.name != PYCACHE_DIR_NAME
            if keep_root:
                continue
            try:
                path.rmdir()  # only succeeds when empty
            except OSError:
                pass


def delete_groups(groups: Iterable[Group], repo: Path = REPO_ROOT) -> None:
    """Delete every collected file that still passes ``is_allowed``."""
    prune: list[Path] = []
    for group in groups:
        for path in group.files:
            if not is_allowed(path, repo):
                group.errors.append(f"refused (outside allow-list): {path}")
                continue
            try:
                size = path.stat().st_size
                path.unlink()
            except OSError as exc:
                group.errors.append(f"{path}: {exc}")
                continue
            group.deleted_files += 1
            group.deleted_bytes += size
        prune.extend(group.prune_roots)
    _prune_empty_dirs(prune)


# ── Reporting ───────────────────────────────────────────────────────────────

def human_bytes(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(size) < 1024 or unit == "TB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.1f} TB"


def _group_json(group: Group, applied: bool) -> dict:
    return {
        "name": group.name,
        "root": str(group.root) if group.root else None,
        "files": group.deleted_files if applied else len(group.files),
        "bytes": group.deleted_bytes if applied else group.byte_total,
        "deleted": applied,
        "skipped": group.skipped,
        "errors": group.errors,
    }


def report(groups: list[Group], ttl_hours: float, now: float,
           applied: bool, as_json: bool, verbose: bool) -> None:
    total_files = sum(g.deleted_files if applied else len(g.files) for g in groups)
    total_bytes = sum(g.deleted_bytes if applied else g.byte_total for g in groups)
    if as_json:
        print(json.dumps({
            "ttl_hours": ttl_hours,
            "cutoff": datetime.fromtimestamp(
                now - ttl_hours * 3600).isoformat(timespec="seconds"),
            "applied": applied,
            "groups": [_group_json(g, applied) for g in groups],
            "total": {"files": total_files, "bytes": total_bytes},
        }, indent=2))
        return

    cutoff = datetime.fromtimestamp(now - ttl_hours * 3600)
    mode = "APPLIED" if applied else "DRY RUN (pass --apply to delete)"
    print(f"Retention cleanup — TTL {ttl_hours:g}h "
          f"(older than {cutoff:%Y-%m-%d %H:%M}) — {mode}")
    print(f"repo: {REPO_ROOT}")
    print()
    for group in groups:
        count = group.deleted_files if applied else len(group.files)
        size = group.deleted_bytes if applied else group.byte_total
        if count == 0 and not group.skipped:
            continue
        print(f"  {group.name:<26} {count:>5} file(s)  {human_bytes(size):>10}")
        for note in group.skipped:
            print(f"    ! {note}")
        for error in group.errors:
            print(f"    ! {error}")
        if verbose:
            for path in group.files:
                try:
                    size = path.stat().st_size
                except OSError:
                    size = 0
                print(f"      {human_bytes(size):>10}  {path}")
    print()
    verb = "Deleted" if applied else "Would delete"
    print(f"{verb}: {total_files} file(s), {human_bytes(total_bytes)}")
    if not applied and total_files:
        print("Nothing was deleted. Re-run with --apply to remove these files.")


# ── Timer installation (Linux/systemd) ──────────────────────────────────────

def _systemctl(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["systemctl", "--user", *args], capture_output=True, text=True, timeout=30
    )


def _unit_exec(path: Path) -> str:
    """Quote a path for a systemd ExecStart line (and escape % specifiers)."""
    text = str(path).replace("%", "%%")
    if any(ch.isspace() for ch in text):
        text = '"' + text.replace('"', '\\"') + '"'
    return text


def install_timer(ttl_hours: float = DEFAULT_TTL_HOURS) -> int:
    if shutil.which("systemctl") is None:
        print("systemctl not found — this timer installer needs systemd. "
              "Run scripts/cleanup.py --apply from cron/Task Scheduler instead.",
              file=sys.stderr)
        return 1

    unit_dir = Path.home() / ".config" / "systemd" / "user"
    service = unit_dir / f"{UNIT_NAME}.service"
    timer = unit_dir / f"{UNIT_NAME}.timer"
    python = sys.executable or shutil.which("python3") or "python3"
    script = Path(__file__).resolve()

    unit_dir.mkdir(parents=True, exist_ok=True)
    service.write_text(
        "[Unit]\n"
        "Description=Football predictor retention cleanup (generated files)\n"
        "\n"
        "[Service]\n"
        "Type=oneshot\n"
        f"WorkingDirectory={REPO_ROOT}\n"
        f"ExecStart={_unit_exec(Path(python))} {_unit_exec(script)} "
        f"--apply --ttl-hours {ttl_hours:g}\n"
        "Nice=10\n"
        "IOSchedulingClass=idle\n"
    )
    timer.write_text(
        "[Unit]\n"
        f"Description=Football predictor cleanup ({ttl_hours:g}h retention)\n"
        "\n"
        "[Timer]\n"
        "OnCalendar=hourly\n"
        "RandomizedDelaySec=10min\n"
        "AccuracySec=1min\n"
        "Persistent=true\n"
        f"Unit={UNIT_NAME}.service\n"
        "\n"
        "[Install]\n"
        "WantedBy=timers.target\n"
    )

    reload = _systemctl("daemon-reload")
    if reload.returncode != 0:
        print(f"daemon-reload failed: {reload.stderr.strip()}", file=sys.stderr)
        return 1
    armed = _systemctl("enable", "--now", f"{UNIT_NAME}.timer")
    if armed.returncode != 0:
        print(f"could not enable timer: {armed.stderr.strip()}", file=sys.stderr)
        return 1
    print(f"Installed {UNIT_NAME}.timer — runs hourly, deletes generated "
          f"files older than {ttl_hours:g}h.")
    print("Check it with: systemctl --user list-timers "
          f"{UNIT_NAME}.timer")
    return 0


def uninstall_timer() -> int:
    if shutil.which("systemctl") is None:
        print("systemctl not found — nothing to uninstall.", file=sys.stderr)
        return 1
    _systemctl("disable", "--now", f"{UNIT_NAME}.timer")
    unit_dir = Path.home() / ".config" / "systemd" / "user"
    for name in (f"{UNIT_NAME}.timer", f"{UNIT_NAME}.service"):
        try:
            (unit_dir / name).unlink(missing_ok=True)
        except OSError as exc:
            print(f"could not remove {name}: {exc}", file=sys.stderr)
    _systemctl("daemon-reload")
    print(f"Removed {UNIT_NAME}.timer/service.")
    return 0


# ── CLI ─────────────────────────────────────────────────────────────────────

def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Delete generated predictor files older than 36 hours.",
    )
    parser.add_argument("--apply", action="store_true",
                        help="actually delete (default is a dry run)")
    parser.add_argument("--ttl-hours", type=float, default=DEFAULT_TTL_HOURS,
                        help=f"retention window in hours (default {DEFAULT_TTL_HOURS:g})")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="list every file")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--install-timer", action="store_true",
                        help="install an hourly systemd user timer")
    parser.add_argument("--uninstall-timer", action="store_true",
                        help="remove the systemd user timer")
    args = parser.parse_args(argv)

    if args.ttl_hours <= 0:
        parser.error("--ttl-hours must be positive")
    if args.install_timer and args.uninstall_timer:
        parser.error("choose either --install-timer or --uninstall-timer")
    if args.install_timer:
        return install_timer(args.ttl_hours)
    if args.uninstall_timer:
        return uninstall_timer()

    now = time.time()
    groups = collect(REPO_ROOT, args.ttl_hours, now=now)
    if args.apply:
        delete_groups(groups, REPO_ROOT)
    report(groups, args.ttl_hours, now, args.apply, args.json, args.verbose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
