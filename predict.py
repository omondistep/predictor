#!/usr/bin/env python3
"""
Football Match Predictor — v2 (Forebet-powered)

Modes:
  predict links.txt                    Scrape Forebet links → predict → save to DB
  predict --review                     Review past predictions vs actual results
  predict --calibrate                  Show calibration stats
  predict --odds <file> <flags>        Original odds-based mode (v1)

Scrapes deep match data from Forebet, applies rule-based analysis,
stores everything in SQLite, and supports post-match review + calibration.
"""

import argparse
import atexit
import os
import sys
import re
import json
import shlex
import warnings
from datetime import datetime
from html import escape as _escape_html
from pathlib import Path

# The ML ensemble runs through joblib, which emits one "should be used with
# Parallel" warning per fit — 8,000 lines for a 6-match slate, burying the
# [n/1000] progress and the picks.html notices. It is advice about scikit-learn's
# threading internals, not about our results, so it is matched by message text.
# The filter deliberately carries no module= clause: sklearn raises this with
# stacklevel=2, which makes warnings resolve the "module" to the *caller*
# (ml_model.py), so any sklearn-scoped filter silently matches nothing.
warnings.filterwarnings(
    "ignore",
    message=r".*should be used with.*Parallel.*",
    category=UserWarning,
)
# Emitted by loky at interpreter shutdown if the pool is torn down mid-fit
# (Ctrl-C, or a killed run). Says nothing about the predictions already saved.
warnings.filterwarnings(
    "ignore",
    message=r".*leaked semaphore objects.*",
    category=UserWarning,
)
# Unclosed sqlite connections on the same shutdown path.
warnings.filterwarnings("ignore", message=r"unclosed database.*", category=ResourceWarning)

# Local modules
from database import (
    get_db, init_db, save_prediction, get_unreviewed_matches, update_result,
    get_calibration_summary, get_predictions_for_review, get_league_accuracy,
    store_market_results, get_market_accuracy, get_market_accuracy_history,
    add_pending_result, get_base_rates, pick_base_rate,
    save_match_context, get_match_context, compute_context_signal,
    get_context_aware_base_rates, get_competition_base_rates,
)
from calibration_learner import auto_retrain
from forebet_scraper import scrape_url, scrape_and_save, ForebetScraper
from red_flags import detect_red_flags
from report_paths import stamped_path

# ML-enhanced modules (optional)
_ML_MODEL = None
_DYNAMIC_WEIGHTS = None  # Cached per-league dynamic weights

# Calibration learning module
_CALIBRATION_LEARNER = None
_BIAS_CORRECTIONS_LOADED = False


def _venv_python() -> Path:
    """The repo venv interpreter, whichever layout this OS uses."""
    repo = Path(__file__).parent
    for cand in (repo / ".venv" / "Scripts" / "python.exe",
                 repo / ".venv" / "bin" / "python3",
                 repo / ".venv" / "bin" / "python"):
        if cand.exists():
            return cand
    return Path(sys.executable)


def _schedule_systemd_timer(delay_hours: float, retrain_time) -> bool:
    """Arm a persistent systemd *user* timer for the retrain.

    An absolute ``OnCalendar`` time plus ``Persistent=true`` means a run
    missed while the machine was off fires once when the user manager starts
    again — with lingering enabled, that is boot rather than next login.
    Returns False when systemd user units are unavailable so the caller can
    fall back to cron or the nohup sleeper.
    """
    import shutil
    import subprocess

    if shutil.which("systemctl") is None:
        return False

    parent = Path(__file__).parent
    unit_dir = Path.home() / ".config" / "systemd" / "user"
    service = unit_dir / "football-predictor-retrain.service"
    timer = unit_dir / "football-predictor-retrain.timer"
    retrain_script = parent / "retrain_now.sh"
    when = retrain_time.strftime("%Y-%m-%d %H:%M:%S")

    def systemctl(*args):
        return subprocess.run(["systemctl", "--user", *args],
                              capture_output=True, text=True, timeout=20)

    try:
        unit_dir.mkdir(parents=True, exist_ok=True)
        service.write_text(
            "[Unit]\n"
            "Description=Football predictor model retrain\n"
            "\n"
            "[Service]\n"
            "Type=oneshot\n"
            f"WorkingDirectory={parent}\n"
            f"ExecStart={retrain_script}\n"
            "StandardOutput=append:/tmp/retrain.log\n"
            "StandardError=append:/tmp/retrain.log\n"
        )
        timer.write_text(
            "[Unit]\n"
            "Description=Football predictor retrain (18h after last run)\n"
            "\n"
            "[Timer]\n"
            f"OnCalendar={when}\n"
            "Persistent=true\n"
            "AccuracySec=1min\n"
            "Unit=football-predictor-retrain.service\n"
            "\n"
            "[Install]\n"
            "WantedBy=timers.target\n"
        )
        # systemd records the last elapse in a per-unit stamp file. Drop it on
        # reschedule so an earlier firing cannot suppress the new deadline.
        for state_dir in (Path.home() / ".local/state/systemd/timers",
                          Path.home() / ".local/share/systemd/timers"):
            stamp = state_dir / "stamp-football-predictor-retrain.timer"
            try:
                stamp.unlink(missing_ok=True)
            except OSError:
                pass

        reload = systemctl("daemon-reload")
        if reload.returncode != 0:
            log(f"[systemd timer daemon-reload failed: {reload.stderr.strip()}]")
            return False
        armed = systemctl("enable", "--now", "football-predictor-retrain.timer")
        if armed.returncode != 0:
            log(f"[systemd timer enable failed: {armed.stderr.strip()}]")
            return False
    except Exception as e:
        log(f"[systemd timer unavailable ({e}) — trying cron instead]")
        return False

    log(f"Auto-retrain scheduled via systemd timer — fires at ~{when} "
        f"(Persistent=true: catches up after boot if missed). "
        f"Log: /tmp/retrain.log")
    return True


def schedule_retrain(delay_hours: float = 18.0):
    """Schedule ML model retrain 18h out.

    Linux: persistent systemd user timer (catches up after power-off), then
    cron, then a nohup one-shot sleeper when neither is available.
    Windows: Task Scheduler (`schtasks`), which is the supported one-shot
    there — cron and nohup do not exist, and the POSIX fallback would
    otherwise fall through to an immediate blocking retrain."""
    import shutil
    import subprocess
    from datetime import timedelta

    retrain_time = datetime.now() + timedelta(hours=delay_hours)
    parent = Path(__file__).parent
    py = _venv_python()

    if os.name == "nt":
        log_path = Path(os.environ.get("TEMP", parent)) / "retrain.log"
        retrain_cmd = (
            f'cd /d "{parent}" && '
            f'"{py}" -c '
            f'"from calibration_learner import auto_retrain; auto_retrain(force=True)" '
            f'>> "{log_path}" 2>&1'
        )
        _schedule_schtasks(delay_hours, retrain_cmd, retrain_time)
        return

    if _schedule_systemd_timer(delay_hours, retrain_time):
        return

    retrain_cmd = (
        f"cd {parent} && "
        f"{py} -c "
        f"\"from calibration_learner import auto_retrain; auto_retrain(force=True)\" "
        f">> /tmp/retrain.log 2>&1"
    )

    # No crontab binary at all → nothing to write to, go straight to the
    # backgrounded one-shot fallback instead of a doomed `crontab -` call.
    if shutil.which("crontab") is None:
        log("crontab not installed — scheduling one-shot retrain via nohup instead")
        _schedule_nohup(delay_hours, retrain_cmd, retrain_time)
        return

    cron_line = (
        f"{retrain_time.minute} {retrain_time.hour} * * * {retrain_cmd}"
    )

    try:
        result = subprocess.run("crontab -l 2>/dev/null", shell=True,
                                capture_output=True, text=True, timeout=10)
        existing = result.stdout if result.returncode == 0 else ""

        lines = [l for l in existing.splitlines()
                 if "retrain_from_results" not in l and "auto_retrain" not in l]
        lines.append(cron_line)
        new_crontab = "\n".join(lines) + "\n"

        proc = subprocess.run("crontab -", shell=True, input=new_crontab,
                              capture_output=True, text=True, timeout=10)
        if proc.returncode == 0:
            log(f"ML retrain cron scheduled for {retrain_time.strftime('%H:%M %Y-%m-%d')}")
        else:
            log(f"Failed to set cron: {proc.stderr or proc.returncode}")
            log("Falling back to the nohup one-shot scheduler...")
            _schedule_nohup(delay_hours, retrain_cmd, retrain_time)
    except Exception as e:
        log(f"Failed to schedule retrain: {e}")
        log("Running retrain immediately instead...")
        auto_retrain(force=True)


def _schedule_schtasks(delay_hours: float, retrain_cmd: str, retrain_time):
    """One-shot retrain via Windows Task Scheduler. Replaces any previous
    predictor retrain task so repeated runs never stack."""
    import subprocess

    task_name = "FootballPredictorRetrain"
    start = retrain_time.strftime("%H:%M")
    date = retrain_time.strftime("%m/%d/%Y")
    try:
        subprocess.run(["schtasks", "/Create", "/F",
                        "/TN", task_name,
                        "/TR", f'cmd.exe /c "{retrain_cmd}"',
                        "/SC", "ONCE",
                        "/ST", start,
                        "/SD", date],
                       capture_output=True, text=True, timeout=20, check=True)
        eta = retrain_time.strftime("%Y-%m-%d %H:%M")
        log(f"Auto-retrain scheduled via Task Scheduler ('{task_name}') — fires at {eta}")
    except Exception as e:
        log(f"Task Scheduler not available ({e}) — run `pr --learn-calibration` "
            f"manually once results are in")


def _schedule_nohup(delay_hours: float, retrain_cmd: str, retrain_time):
    """One-shot retrain via a backgrounded sleeper — works when cron/at are
    unavailable.  Detaches from the calling process (nohup + new session) so it
    survives `pr` finishing.  Any previously scheduled nohup sleeper is
    cancelled first so repeated runs never stack sleepers."""
    import subprocess

    pid_file = Path("/tmp/retrain.pid")
    try:
        old = pid_file.read_text().strip()
        if old.isdigit():
            try:
                os.killpg(os.getpgid(int(old)), 15)
            except (OSError, ValueError, ProcessLookupError):
                pass
    except OSError:
        pass

    log_path = "/tmp/retrain.log"
    sleeper = f"sleep {int(float(delay_hours) * 3600)}; {retrain_cmd}"
    try:
        with open(log_path, "ab") as log_file:
            proc = subprocess.Popen(
                ["nohup", "bash", "-c", sleeper],
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        try:
            pid_file.write_text(str(proc.pid))
        except OSError:
            pass
        eta = retrain_time.strftime("%Y-%m-%d %H:%M")
        log(f"Auto-retrain scheduled via nohup (pid {proc.pid}) — fires at ~"
            f"{eta}. Log: {log_path}  pid file: {pid_file}")
    except Exception as e:
        log(f"nohup scheduler failed ({e}) — running retrain immediately instead...")
        auto_retrain(force=True)

# ─────────────────────────────────────────────
# League Profiles
# ─────────────────────────────────────────────

LEAGUE_PROFILES = {
    "brazil-serie-a":      {"avg_goals": 2.47, "u25_rate": 0.53, "btts_no_rate": 0.58, "draw_rate": 0.21, "home_win_rate": 0.52, "home_adv": 1.15, "volatility": 0.05},
    "brazil-serie-b":      {"avg_goals": 2.61, "u25_rate": 0.54, "btts_no_rate": 0.5, "draw_rate": 0.27, "home_win_rate": 0.43, "home_adv": 1.15, "volatility": 0.05},
    "brazil-serie-c":      {"avg_goals": 2.27, "u25_rate": 0.61, "btts_no_rate": 0.57, "draw_rate": 0.31, "home_win_rate": 0.42, "home_adv": 1.20, "volatility": 0.10},
    "brazil-serie-d":      {"avg_goals": 2.49, "u25_rate": 0.54, "btts_no_rate": 0.56, "draw_rate": 0.26, "home_win_rate": 0.45, "home_adv": 1.25, "volatility": 0.15},
    "brazil-u20":          {"avg_goals": 2.9, "u25_rate": 0.42, "btts_no_rate": 0.48, "draw_rate": 0.21, "home_win_rate": 0.47, "home_adv": 1.10, "volatility": 0.30},
    "argentina-b-nacional": {"avg_goals": 2.26, "u25_rate": 0.63, "btts_no_rate": 0.46, "draw_rate": 0.29, "home_win_rate": 0.49, "home_adv": 1.15, "volatility": 0.10},
    "argentina-primera-b":  {"avg_goals": 2.32, "u25_rate": 0.45, "btts_no_rate": 0.36, "draw_rate": 0.41, "home_win_rate": 0.27, "home_adv": 1.15, "volatility": 0.10},
    "argentina-primera-c":  {"avg_goals": 1.7, "u25_rate": 0.77, "btts_no_rate": 0.73, "draw_rate": 0.33, "home_win_rate": 0.3, "home_adv": 1.15, "volatility": 0.15},
    "argentina-federal-a":  {"avg_goals": 1.88, "u25_rate": 0.64, "btts_no_rate": 0.7, "draw_rate": 0.33, "home_win_rate": 0.48, "home_adv": 1.20, "volatility": 0.15},
    "chile-primera":        {"avg_goals": 2.77, "u25_rate": 0.47, "btts_no_rate": 0.51, "draw_rate": 0.22, "home_win_rate": 0.48, "home_adv": 1.15, "volatility": 0.05},
    "chile-primera-b":      {"avg_goals": 2.79, "u25_rate": 0.53, "btts_no_rate": 0.41, "draw_rate": 0.32, "home_win_rate": 0.46, "home_adv": 1.15, "volatility": 0.10},
    "usl-championship":     {"avg_goals": 2.71, "u25_rate": 0.43, "btts_no_rate": 0.29, "draw_rate": 0.36, "home_win_rate": 0.36, "home_adv": 1.15, "volatility": 0.10},
    "usl-league-one":       {"avg_goals": 2.21, "u25_rate": 0.5, "btts_no_rate": 0.57, "draw_rate": 0.21, "home_win_rate": 0.43, "home_adv": 1.15, "volatility": 0.15},
    "usl-league-two":       {"avg_goals": 3.88, "u25_rate": 0.27, "btts_no_rate": 0.38, "draw_rate": 0.16, "home_win_rate": 0.45, "home_adv": 1.15, "volatility": 0.30},
    "mls-next-pro":         {"avg_goals": 3.1, "u25_rate": 0.38, "btts_no_rate": 0.38, "draw_rate": 0.20, "home_win_rate": 0.50, "home_adv": 1.10, "volatility": 0.25},
    "nwsl":                {"avg_goals": 2.4, "u25_rate": 0.50, "btts_no_rate": 0.48, "draw_rate": 0.25, "home_win_rate": 0.46, "home_adv": 1.10, "volatility": 0.10},
    "uruguay-primera":      {"avg_goals": 1.86, "u25_rate": 0.71, "btts_no_rate": 0.43, "draw_rate": 0.57, "home_win_rate": 0.14, "home_adv": 1.10, "volatility": 0.10},
    "uruguay-segunda":      {"avg_goals": 2.15, "u25_rate": 0.69, "btts_no_rate": 0.46, "draw_rate": 0.31, "home_win_rate": 0.38, "home_adv": 1.15, "volatility": 0.15},
    "ecuador-serie-a":      {"avg_goals": 2.31, "u25_rate": 0.56, "btts_no_rate": 0.62, "draw_rate": 0.19, "home_win_rate": 0.44, "home_adv": 1.25, "volatility": 0.10},
    "ecuador-serie-b":      {"avg_goals": 1.58, "u25_rate": 0.75, "btts_no_rate": 0.75, "draw_rate": 0.33, "home_win_rate": 0.42, "home_adv": 1.25, "volatility": 0.15},
    "peru-primera":         {"avg_goals": 2.44, "u25_rate": 0.53, "btts_no_rate": 0.49, "draw_rate": 0.28, "home_win_rate": 0.49, "home_adv": 1.30, "volatility": 0.10},
    "paraguay-primera":     {"avg_goals": 2.2, "u25_rate": 0.69, "btts_no_rate": 0.51, "draw_rate": 0.36, "home_win_rate": 0.29, "home_adv": 1.15, "volatility": 0.10},
    "paraguay-segunda":     {"avg_goals": 1.9, "u25_rate": 0.62, "btts_no_rate": 0.58, "draw_rate": 0.32, "home_win_rate": 0.42, "home_adv": 1.15, "volatility": 0.15},
    "spain-segunda":        {"avg_goals": 2.6, "u25_rate": 0.5, "btts_no_rate": 0.47, "draw_rate": 0.26, "home_win_rate": 0.45, "home_adv": 1.15, "volatility": 0.05},
    "austria-landesliga":   {"avg_goals": 3.37, "u25_rate": 0.35, "btts_no_rate": 0.42, "draw_rate": 0.19, "home_win_rate": 0.47, "home_adv": 1.15, "volatility": 0.25},
    "reserve-leagues":      {"avg_goals": 3.0, "u25_rate": 0.35, "btts_no_rate": 0.35, "draw_rate": 0.24, "home_win_rate": 0.42, "home_adv": 1.05, "volatility": 0.35},
    "sweden-allsvenskan":   {"avg_goals": 3.47, "u25_rate": 0.33, "btts_no_rate": 0.4, "draw_rate": 0.13, "home_win_rate": 0.4, "home_adv": 1.15, "volatility": 0.08},
    "sweden-superettan":    {"avg_goals": 3.05, "u25_rate": 0.41, "btts_no_rate": 0.39, "draw_rate": 0.25, "home_win_rate": 0.42, "home_adv": 1.15, "volatility": 0.12},
    "sweden-ettan":         {"avg_goals": 2.86, "u25_rate": 0.43, "btts_no_rate": 0.49, "draw_rate": 0.19, "home_win_rate": 0.41, "home_adv": 1.12, "volatility": 0.20},
    "sweden-division-2":    {"avg_goals": 2.94, "u25_rate": 0.45, "btts_no_rate": 0.47, "draw_rate": 0.27, "home_win_rate": 0.41, "home_adv": 1.10, "volatility": 0.25},
    "finland-veikkausliiga":{"avg_goals": 2.5, "u25_rate": 0.48, "btts_no_rate": 0.46, "draw_rate": 0.25, "home_win_rate": 0.47, "home_adv": 1.12, "volatility": 0.12},
    "finland-ykkonen":      {"avg_goals": 2.6, "u25_rate": 0.45, "btts_no_rate": 0.44, "draw_rate": 0.24, "home_win_rate": 0.46, "home_adv": 1.10, "volatility": 0.18},
    "finland-kakkonen":     {"avg_goals": 2.70, "u25_rate": 0.42, "btts_no_rate": 0.40, "draw_rate": 0.22, "home_win_rate": 0.46, "home_adv": 1.10, "volatility": 0.25},
    "morocco-botola":       {"avg_goals": 3.0, "u25_rate": 0.55, "btts_no_rate": 0.5, "draw_rate": 0.25, "home_win_rate": 0.52, "home_adv": 1.12, "volatility": 0.08},
    "iceland":              {"avg_goals": 4.17, "u25_rate": 0.33, "btts_no_rate": 0.28, "draw_rate": 0.33, "home_win_rate": 0.39, "home_adv": 1.10, "volatility": 0.15},
    "iceland-women":        {"avg_goals": 2.0, "u25_rate": 0.65, "btts_no_rate": 0.55, "draw_rate": 0.30, "home_win_rate": 0.40, "home_adv": 1.10, "volatility": 0.20},
    "estonia":              {"avg_goals": 4.55, "u25_rate": 0.05, "btts_no_rate": 0.27, "draw_rate": 0.27, "home_win_rate": 0.36, "home_adv": 1.10, "volatility": 0.20},
    "georgia":              {"avg_goals": 2.51, "u25_rate": 0.52, "btts_no_rate": 0.46, "draw_rate": 0.29, "home_win_rate": 0.42, "home_adv": 1.15, "volatility": 0.20},
    "lithuania":            {"avg_goals": 2.58, "u25_rate": 0.33, "btts_no_rate": 0.5, "draw_rate": 0.25, "home_win_rate": 0.25, "home_adv": 1.10, "volatility": 0.20},
    "women-football":       {"avg_goals": 2.96, "u25_rate": 0.44, "btts_no_rate": 0.44, "draw_rate": 0.25, "home_win_rate": 0.38, "home_adv": 1.05, "volatility": 0.20},
    "algeria-ligue-2": {"avg_goals": 2.36, "u25_rate": 0.57, "btts_no_rate": 0.6, "draw_rate": 0.22, "home_win_rate": 0.51, "home_adv": 1.15, "volatility": 0.12},  # Algeria - Ligue 2
    "colombia-a": {"avg_goals": 2.52, "u25_rate": 0.54, "btts_no_rate": 0.48, "draw_rate": 0.3, "home_win_rate": 0.45, "home_adv": 1.15, "volatility": 0.12},  # Colombia - Primera A
    "colombia-b": {"avg_goals": 2.18, "u25_rate": 0.67, "btts_no_rate": 0.56, "draw_rate": 0.31, "home_win_rate": 0.38, "home_adv": 1.1, "volatility": 0.12},  # Colombia - Primera B
    "costa-rica-liga-de-ascenso": {"avg_goals": 2.98, "u25_rate": 0.43, "btts_no_rate": 0.49, "draw_rate": 0.21, "home_win_rate": 0.5, "home_adv": 1.15, "volatility": 0.12},  # Costa Rica - Liga de Ascenso
    "dr-congo-ligue-1": {"avg_goals": 1.98, "u25_rate": 0.69, "btts_no_rate": 0.6, "draw_rate": 0.35, "home_win_rate": 0.41, "home_adv": 1.15, "volatility": 0.08},  # DR Congo - Ligue 1
    "el-salvador-primera": {"avg_goals": 2.58, "u25_rate": 0.55, "btts_no_rate": 0.49, "draw_rate": 0.28, "home_win_rate": 0.39, "home_adv": 1.1, "volatility": 0.12},  # El Salvador - Primera Division
    "guatemala-liga-nacional": {"avg_goals": 2.43, "u25_rate": 0.59, "btts_no_rate": 0.53, "draw_rate": 0.24, "home_win_rate": 0.6, "home_adv": 1.15, "volatility": 0.12},  # Guatemala - Liga Nacional
    "guatemala-primera": {"avg_goals": 2.44, "u25_rate": 0.55, "btts_no_rate": 0.51, "draw_rate": 0.24, "home_win_rate": 0.66, "home_adv": 1.2, "volatility": 0.12},  # Guatemala - Primera Division
    "honduras-liga-nacional": {"avg_goals": 2.63, "u25_rate": 0.52, "btts_no_rate": 0.41, "draw_rate": 0.3, "home_win_rate": 0.43, "home_adv": 1.1, "volatility": 0.12},  # Honduras - Liga Nacional
    "libya-premier": {"avg_goals": 2.35, "u25_rate": 0.57, "btts_no_rate": 0.56, "draw_rate": 0.26, "home_win_rate": 0.42, "home_adv": 1.15, "volatility": 0.12},  # Libya - Premier League
    "mexico-liga-de-expansion-mx": {"avg_goals": 2.77, "u25_rate": 0.49, "btts_no_rate": 0.43, "draw_rate": 0.28, "home_win_rate": 0.56, "home_adv": 1.15, "volatility": 0.12},  # Mexico - Liga de Expansion MX
    "mexico-liga-mx": {"avg_goals": 2.74, "u25_rate": 0.45, "btts_no_rate": 0.41, "draw_rate": 0.26, "home_win_rate": 0.45, "home_adv": 1.15, "volatility": 0.12},  # Mexico - Liga MX
    "mexico-liga-serie-a": {"avg_goals": 2.78, "u25_rate": 0.5, "btts_no_rate": 0.51, "draw_rate": 0.26, "home_win_rate": 0.48, "home_adv": 1.15, "volatility": 0.12},  # Mexico - Liga Premier Serie A
    "nicaragua-primera": {"avg_goals": 2.43, "u25_rate": 0.56, "btts_no_rate": 0.57, "draw_rate": 0.24, "home_win_rate": 0.59, "home_adv": 1.15, "volatility": 0.12},  # Nicaragua - Primera Division
    "panama-football": {"avg_goals": 3.25, "u25_rate": 0.39, "btts_no_rate": 0.36, "draw_rate": 0.29, "home_win_rate": 0.29, "home_adv": 1.1, "volatility": 0.12},  # Panama - Football League
    "saudi-arabia-1st": {"avg_goals": 3.01, "u25_rate": 0.41, "btts_no_rate": 0.42, "draw_rate": 0.22, "home_win_rate": 0.44, "home_adv": 1.15, "volatility": 0.12},  # Saudi Arabia - 1st Division
    "sudan-premier": {"avg_goals": 2.38, "u25_rate": 0.55, "btts_no_rate": 0.56, "draw_rate": 0.3, "home_win_rate": 0.38, "home_adv": 1.1, "volatility": 0.08},  # Sudan - Premier League
    "syria-premier": {"avg_goals": 2.67, "u25_rate": 0.56, "btts_no_rate": 0.56, "draw_rate": 0.0, "home_win_rate": 0.56, "home_adv": 1.1, "volatility": 0.12},  # Syria - Premier League
    "thailand-thai-3": {"avg_goals": 2.68, "u25_rate": 0.5, "btts_no_rate": 0.49, "draw_rate": 0.27, "home_win_rate": 0.46, "home_adv": 1.15, "volatility": 0.12},  # Thailand - Thai League 3
    "turkiye-tff-3-lig": {"avg_goals": 2.78, "u25_rate": 0.48, "btts_no_rate": 0.51, "draw_rate": 0.23, "home_win_rate": 0.46, "home_adv": 1.15, "volatility": 0.12},  # Türkiye - TFF 3. Lig
    "turkiye-super-lig": {"avg_goals": 2.43, "u25_rate": 0.57, "btts_no_rate": 0.63, "draw_rate": 0.17, "home_win_rate": 0.50, "home_adv": 1.10, "volatility": 0.20},  # Türkiye - Süper Lig
    "germany-2-bundesliga": {"avg_goals": 3.62, "u25_rate": 0.38, "btts_no_rate": 0.42, "draw_rate": 0.19, "home_win_rate": 0.38, "home_adv": 1.15, "volatility": 0.20},  # Germany - 2. Bundesliga
    "ireland-premier": {"avg_goals": 2.89, "u25_rate": 0.52, "btts_no_rate": 0.41, "draw_rate": 0.37, "home_win_rate": 0.26, "home_adv": 1.05, "volatility": 0.15},  # Ireland Premier League
    "poland-ekstraklasa": {"avg_goals": 2.83, "u25_rate": 0.43, "btts_no_rate": 0.37, "draw_rate": 0.30, "home_win_rate": 0.41, "home_adv": 1.10, "volatility": 0.15},  # Poland - Ekstraklasa
    "cyprus-first": {"avg_goals": 4.12, "u25_rate": 0.12, "btts_no_rate": 0.50, "draw_rate": 0.25, "home_win_rate": 0.38, "home_adv": 1.10, "volatility": 0.25},  # Cyprus First Division
    "belgium-challenger-pro": {"avg_goals": 2.62, "u25_rate": 0.46, "btts_no_rate": 0.50, "draw_rate": 0.17, "home_win_rate": 0.42, "home_adv": 1.10, "volatility": 0.15},  # Belgium Challenger Pro League
    "spain-laliga": {"avg_goals": 2.88, "u25_rate": 0.42, "btts_no_rate": 0.45, "draw_rate": 0.33, "home_win_rate": 0.42, "home_adv": 1.15, "volatility": 0.05},  # Spain - La Liga
    "venezuela-primera": {"avg_goals": 2.43, "u25_rate": 0.56, "btts_no_rate": 0.46, "draw_rate": 0.3, "home_win_rate": 0.41, "home_adv": 1.1, "volatility": 0.12},  # Venezuela - Primera Division
    # England — cup competitions score high (3.2-3.4) and vary wildly (giants
    # vs minnows, rotated lineups), so forcing them onto the 2.8 default makes
    # the model lean Under and bleed on Over 3.5 / Under 1.5.
    "england-fa-cup": {"avg_goals": 3.35, "u25_rate": 0.35, "btts_no_rate": 0.44, "draw_rate": 0.18, "home_win_rate": 0.45, "home_adv": 1.10, "volatility": 0.30},
    "england-fa-trophy": {"avg_goals": 3.26, "u25_rate": 0.35, "btts_no_rate": 0.40, "draw_rate": 0.21, "home_win_rate": 0.44, "home_adv": 1.10, "volatility": 0.30},
    "england-efl-cup": {"avg_goals": 2.89, "u25_rate": 0.47, "btts_no_rate": 0.47, "draw_rate": 0.18, "home_win_rate": 0.39, "home_adv": 1.10, "volatility": 0.25},
    "england-premier": {"avg_goals": 3.05, "u25_rate": 0.42, "btts_no_rate": 0.47, "draw_rate": 0.20, "home_win_rate": 0.48, "home_adv": 1.15, "volatility": 0.05},
    "england-championship": {"avg_goals": 3.00, "u25_rate": 0.44, "btts_no_rate": 0.35, "draw_rate": 0.27, "home_win_rate": 0.40, "home_adv": 1.10, "volatility": 0.10},
    "england-league-one": {"avg_goals": 3.00, "u25_rate": 0.44, "btts_no_rate": 0.40, "draw_rate": 0.27, "home_win_rate": 0.40, "home_adv": 1.10, "volatility": 0.15},
    "england-league-two": {"avg_goals": 2.65, "u25_rate": 0.52, "btts_no_rate": 0.48, "draw_rate": 0.28, "home_win_rate": 0.42, "home_adv": 1.10, "volatility": 0.15},
    "england-national": {"avg_goals": 2.85, "u25_rate": 0.46, "btts_no_rate": 0.42, "draw_rate": 0.22, "home_win_rate": 0.42, "home_adv": 1.10, "volatility": 0.20},
    "default":              {"avg_goals": 2.8, "u25_rate": 0.45, "btts_no_rate": 0.50, "draw_rate": 0.25, "home_win_rate": 0.45, "home_adv": 1.10, "volatility": 0.20},
}


def detect_league(text: str) -> str:
    """Detect league key from competition text."""
    t = text.lower()
    
    # Prefix matches (Forebet short codes)
    if t.startswith("br"):
        code = t[2:3].lower()
        if "u20" in t or "sub" in t: return "brazil-u20"
        if code in ("1", "a"): return "brazil-serie-a"
        if code in ("2", "b"): return "brazil-serie-b"
        if code in ("3", "c"): return "brazil-serie-c"
        if code in ("4", "d"): return "brazil-serie-d"
        return "brazil-serie-a"
    if t.startswith("ar"):
        if "res" in t: return "reserve-leagues"
        if "b nacional" in t or "2" in t: return "argentina-b-nacional"
        if "primera b" in t or "3" in t[:4]: return "argentina-primera-b"
        if "primera c" in t or "4" in t[:4]: return "argentina-primera-c"
        if "federal a" in t: return "argentina-federal-a"
        return "argentina-b-nacional"
    if t.startswith("es"):
        if "2" in t: return "spain-segunda"
        if "estonia" in t or "eesti" in t or "meistriliiga" in t: return "estonia"
        return "default"
    if t.startswith("at"):
        return "austria-landesliga"
    if t.startswith("cl"):
        if "2" in t or "b" in t: return "chile-primera-b"
        return "chile-primera"
    if t.startswith("uy"):
        if "2" in t: return "uruguay-segunda"
        return "uruguay-primera"
    if t.startswith("kr"):
        return "default"
    if t.startswith("se"):
        short = t[:4].lower()
        if "1" in short: return "sweden-allsvenskan"
        if "2" in short: return "sweden-superettan"
        if "3" in short: return "sweden-ettan"
        return "sweden-division-2"
    if t.startswith("fi"):
        short = t[:4].lower()
        if "1" in short: return "finland-veikkausliiga"
        if "2" in short: return "finland-ykkonen"
        return "finland-kakkonen"
    if t.startswith("ma"):
        return "morocco-botola"

    # Brazil
    if "brazil" in t or "brasil" in t:
        if " women" in t or "(w)" in t or " w " in t or t.endswith(" w"):
            return "women-football"
        if "u20" in t or "sub-20" in t or "sub 20" in t:
            return "brazil-u20"
        if "serie d" in t or "série d" in t:
            return "brazil-serie-d"
        if "serie c" in t or "série c" in t:
            return "brazil-serie-c"
        if "serie b" in t or "série b" in t:
            return "brazil-serie-b"
        if "serie a" in t or "série a" in t or "brasileir" in t:
            return "brazil-serie-a"
    # Argentina
    if "argentina" in t:
        if "primera b nacional" in t or "b nacional" in t or "primera nacional" in t:
            return "argentina-b-nacional"
        if "primera b" in t:
            return "argentina-primera-b"
        if "primera c" in t:
            return "argentina-primera-c"
        if "federal a" in t:
            return "argentina-federal-a"
    # Chile
    if "chile" in t:
        if "primera b" in t or "torneo transicion" in t:
            return "chile-primera-b"
        if "primera" in t:
            return "chile-primera"
    # USA
    if "usa" in t or "usl" in t:
        if "championship" in t:
            return "usl-championship"
        if "league one" in t:
            return "usl-league-one"
        if "league two" in t:
            return "usl-league-two"
        if "mls next pro" in t or "mls" in t:
            return "mls-next-pro"
    if "nwsl" in t or "national women" in t:
        return "nwsl"
    # Austria
    if "austria" in t or "österreich" in t:
        if "landesliga" in t or "oberliga" in t or "regionalliga" in t:
            return "austria-landesliga"
    # Uruguay
    if "uruguay" in t:
        if "segunda" in t:
            return "uruguay-segunda"
        if "primera" in t:
            return "uruguay-primera"
    # Ecuador
    if "ecuador" in t:
        if "serie b" in t:
            return "ecuador-serie-b"
        if "serie a" in t:
            return "ecuador-serie-a"
    # Peru
    if "peru" in t:
        return "peru-primera"
    # Paraguay
    if "paraguay" in t:
        if "segunda" in t:
            return "paraguay-segunda"
        return "paraguay-primera"
    # Sweden
    if "sweden" in t or "sverige" in t or "suecia" in t:
        if "allsvenskan" in t:
            return "sweden-allsvenskan"
        if "superettan" in t:
            return "sweden-superettan"
        if "ettan" in t or "division 2" in t:
            return "sweden-ettan"
        return "sweden-division-2"
    # Finland
    if "finland" in t or "finland" in t or "suomi" in t:
        if "veikkausliiga" in t:
            return "finland-veikkausliiga"
        if "ykkonen" in t or "ykkönen" in t:
            return "finland-ykkonen"
        return "finland-kakkonen"
    # Morocco
    if "morocco" in t or "botola" in t or "maroc" in t:
        return "morocco-botola"
    # Colombia
    if t.startswith("co"):
        if "2" in t[:4] or "b" in t[:4]: return "colombia-b"
        return "colombia-a"
    if "colombia" in t:
        if "primera b" in t or "segunda" in t: return "colombia-b"
        return "colombia-a"
    # Mexico
    if t.startswith("mx"):
        if "w" in t[:4]: return "women-football"
        if "2" in t[:4]: return "mexico-liga-de-expansion-mx"
        if "3" in t[:4] or "4" in t[:4]: return "mexico-liga-serie-a"
        return "mexico-liga-mx"
    if "mexico" in t or "mx" in t[:3]:
        if "liga mx women" in t or " women" in t: return "women-football"
        if "expansion" in t: return "mexico-liga-de-expansion-mx"
        if "premier" in t: return "mexico-liga-serie-a"
        if "liga mx" in t: return "mexico-liga-mx"
    # Venezuela
    if t.startswith("ve"):
        if "2" in t[:4]: return "default"
        return "venezuela-primera"
    if "venezuela" in t:
        if "segunda" in t: return "default"
        return "venezuela-primera"
    # Guatemala
    if t.startswith("gt"):
        if "1" in t[:4]: return "guatemala-liga-nacional"
        return "guatemala-primera"
    if "guatemala" in t:
        if "liga nacional" in t: return "guatemala-liga-nacional"
        if "primera" in t: return "guatemala-primera"
    # El Salvador
    if t.startswith("sv"):
        return "el-salvador-primera"
    if "el salvador" in t:
        return "el-salvador-primera"
    # Honduras
    if t.startswith("hn"):
        return "honduras-liga-nacional"
    if "honduras" in t:
        return "honduras-liga-nacional"
    # Nicaragua
    if t.startswith("ni"):
        return "nicaragua-primera"
    if "nicaragua" in t:
        return "nicaragua-primera"
    # Costa Rica
    if t.startswith("cr"):
        if "1" in t[:4]: return "default"
        return "costa-rica-liga-de-ascenso"
    if "costa rica" in t:
        if "ascenso" in t: return "costa-rica-liga-de-ascenso"
        return "default"
    # Panama
    if t.startswith("pa"):
        return "panama-football"
    if "panama" in t:
        return "panama-football"
    # Libya
    if t.startswith("ly"):
        return "libya-premier"
    if "libya" in t:
        return "libya-premier"
    # Sudan
    if t.startswith("sd"):
        return "sudan-premier"
    if "sudan" in t:
        return "sudan-premier"
    # Syria
    if t.startswith("sy"):
        return "syria-premier"
    if "syria" in t:
        return "syria-premier"
    # DR Congo
    if t.startswith("cd"):
        return "dr-congo-ligue-1"
    if "dr congo" in t:
        return "dr-congo-ligue-1"
    # Saudi Arabia
    if t.startswith("sa"):
        if "1" in t[:4]: return "default"
        return "saudi-arabia-1st"
    if "saudi" in t:
        if "professional" in t or "1st" in t: return "default"
        return "saudi-arabia-1st"
    # Turkey (Turkiye)
    if t.startswith("tr"):
        if "1" in t[:4]: return "default"
        if "2" in t[:4]: return "default"
        if "3" in t[:4]: return "turkiye-tff-3-lig"
        if "4" in t[:4]: return "turkiye-tff-3-lig"
        if "c" in t[-1:].lower(): return "default"
        return "turkiye-super-lig"
    if "turkiye" in t or "türkiye" in t or "turkey" in t:
        if "super lig" in t or "süper lig" in t:
            return "turkiye-super-lig"
        if "1. lig" in t or "tff 1" in t: return "default"
        if "2. lig" in t or "tff 2" in t: return "default"
        if "3. lig" in t or "tff 3" in t: return "turkiye-tff-3-lig"
        if "kupasi" in t: return "default"
        return "turkiye-super-lig"
    # Thailand
    if t.startswith("th"):
        if "1" in t[:4]: return "default"
        if "2" in t[:4]: return "default"
        if "3" in t[:4]: return "thailand-thai-3"
        if "c" in t[-1:].lower(): return "default"
        if "l" in t[-1:].lower(): return "default"
        return "thailand-thai-3"
    if "thailand" in t or "thai" in t:
        if "premier" in t or "league 1" in t: return "default"
        if "league 2" in t: return "default"
        if "league 3" in t: return "thailand-thai-3"
        if "fa cup" in t or "league cup" in t: return "default"
        return "thailand-thai-3"
    # Algeria
    if t.startswith("dz"):
        if "1" in t[:4]: return "default"
        return "algeria-ligue-2"
    if "algeria" in t or "algerie" in t:
        if "ligue 1" in t: return "default"
        return "algeria-ligue-2"
    # Spain
    if "spain" in t or "espana" in t or "espa" in t:
        if " women" in t or "(w)" in t or " w " in t or t.endswith(" w"):
            return "women-football"
        if "segunda" in t:
            return "spain-segunda"
        if "la liga" in t or "primera division" in t or "primer division" in t:
            return "spain-laliga"
        if "rfef" in t or "tercera" in t:
            return "spain-segunda"
    # Germany
    if ("german" in t or "deutschland" in t or "bundesliga" in t
            or "oberliga" in t or "regionalliga" in t):
        if " women" in t or "(w)" in t or " w " in t or t.endswith(" w"):
            return "women-football"
        if "2. bundesliga" in t or "zweite" in t:
            return "germany-2-bundesliga"
        if "regionalliga" in t or "oberliga" in t or "jugend" in t or "junior" in t:
            return "default"
        return "default"
    # Ireland / Rep. of Ireland
    if ("ireland" in t or "(irl)" in t):
        if " women" in t or "(w)" in t or " w " in t or t.endswith(" w"):
            return "women-football"
        if " preview" in t:  # future-proof
            return "ireland-premier"
        if "first division" in t:
            return "default"
        return "ireland-premier"
    # Poland
    if "poland" in t or "polska" in t or "ekstraklasa" in t:
        if " women" in t or "(w)" in t or " w " in t or t.endswith(" w"):
            return "women-football"
        if "2. liga" in t or "2 liga" in t:
            return "default"
        if "iii liga" in t or "3 liga" in t:
            return "default"
        if "central youth" in t or "junior" in t:
            return "default"
        if "ekstraklasa" in t or "1. liga" in t or "1 liga" in t:
            return "poland-ekstraklasa"
        return "poland-ekstraklasa"
    # Cyprus
    if "cyprus" in t or "kipro" in t:
        if " women" in t or "(w)" in t or " w " in t or t.endswith(" w"):
            return "women-football"
        if "second division" in t: return "default"
        return "cyprus-first"
    # Belgium
    if "belgium" in t or "belgique" in t or "belgie" in t or "vlaanderen" in t:
        if " women" in t or "(w)" in t or " w " in t or t.endswith(" w"):
            return "women-football"
        if "u21" in t or "u23" in t or "youth" in t or "junior" in t or "aa" in t:
            return "reserve-leagues"
        if "challenger" in t or "pro league" in t or "division 1" in t:
            return "belgium-challenger-pro"
        return "default"
    # England
    if "england" in t or "epl" in t or "english" in t:
        if (" w" in t or "women" in t or "wfc" in t or "(w)" in t or "/w " in t
                or "w s" in t):
            return "women-football"
        if "u21" in t or "u23" in t or "reserve" in t or "ii" in t:
            return "default"
        if "fa cup" in t:
            return "england-fa-cup"
        if "fa trophy" in t:
            return "england-fa-trophy"
        if "efl cup" in t or "league cup" in t:
            return "england-efl-cup"
        if "premier league" in t or "premiership" in t:
            return "england-premier"
        if "championship" in t:
            return "england-championship"
        if "league one" in t:
            return "england-league-one"
        if "league two" in t:
            return "england-league-two"
        if "national league" in t:
            return "england-national"
        return "england-premier"
    # Women's football — lower scoring on average
    if (" w" in t or " women" in t or " wfc " in t or " wfc" in t
        or t.endswith(" w") or t.endswith(" women")
        or "(w)" in t or "/w " in t):
        if "iceland" in t or "island" in t: return "iceland-women"
        if "sweden" in t or "sverige" in t or "suecia" in t: return "sweden-allsvenskan"
        return "women-football"
    # Iceland
    if "iceland" in t or "island" in t:
        if " w" in t or " women" in t or "(w)" in t: return "iceland-women"
        return "iceland"
    # Estonia
    if "estonia" in t or "eesti" in t:
        return "estonia"
    # Georgia
    if "georgia" in t or "sakartvelo" in t:
        return "georgia"
    # Lithuania
    if "lithuania" in t or "lietuva" in t:
        return "lithuania"
    # General Reserve / Youth catch-all
    if "reserve" in t or "u21" in t or "u23" in t or "juniors" in t:
        return "reserve-leagues"
    # Slugified-name fallback: an unclassified competition gets its own stats
    # bucket (keyed exactly like league_stats) instead of pooling into
    # "default", where one pooled row would vouch for every unmeasured league.
    try:
        import league_stats
        key = league_stats.league_key(text)
        if key:
            return key.replace(" ", "-")
    except Exception:
        pass
    return "default"


def get_profile(league_key: str) -> dict:
    return LEAGUE_PROFILES.get(league_key, LEAGUE_PROFILES["default"])


# ─────────────────────────────────────────────
# Analysis Engine
# ─────────────────────────────────────────────


# Runtime config helpers (prediction_config.json)
def _load_prediction_config() -> dict:
    import json
    from pathlib import Path
    try:
        return json.loads(
            (Path(__file__).parent / "seed" / "data" / "prediction_config.json")
            .read_text()
        )
    except Exception:
        return {}


def _rec_min():
    return _load_prediction_config().get("recent_fb_min_samples", _def_rec_min)

def _rec_k():
    return _load_prediction_config().get("recent_fb_cred_k", _def_rec_k)

def _rec_boost():
    return _load_prediction_config().get("recent_fb_max_boost", _def_rec_boost)


_def_odds_floors = {"Near Certain": 1.10, "High": 1.18,
                    "Medium-High": 1.28, "Medium": 1.50}


def _odds_floors():
    return _load_prediction_config().get("odds_floors", _def_odds_floors)


CONF_RANK = {"Near Certain": 0, "High": 1, "Medium-High": 2, "Medium": 3, "Low": 4}
CONF_LABELS = ["Near Certain", "High", "Medium-High", "Medium", "Low"]

# ── Auto-calibrated thresholds (improvement 10) ──
# These get updated from history.db calibration data on each run
CALIBRATED_THRESHOLDS = {
    "near_certain": 0.68,
    "near_certain_margin": 0.15,
    "high": 0.55,
    "high_margin": 0.12,
    "medium_high": 0.44,
    "medium_high_margin": 0.08,
    "medium": 0.38,
    "medium_margin": 0.04,
    "draw_medium_high": 0.36,
    "draw_medium_high_margin": 0.04,
    "draw_medium": 0.33,
}

# ── Per-market auto-calibrated thresholds ──
# Pooling all markets masks real per-market accuracy: the all-market High
# bucket sits near 68% while 1X2-only High is ~50% and BTTS-only ~45%. Each
# market's thresholds are therefore calibrated from its own calibration_log
# rows in _auto_calibrate_thresholds() and used where that market's confidence
# is assigned.  Initialized from the pooled values; only ever tightened.
_MARKET_THRESHOLDS = {
    market: dict(CALIBRATED_THRESHOLDS)
    for market in ("1X2", "O/U", "BTTS", "DC", "DNB", "default")
}
# First-half 3-Way is structurally draw-heavy and rarely pushes one outcome to
# 50%+, so it gets a dedicated, more generous profile. Confidence is also
# capped at Medium-High in the analysis until accuracy data accumulates.
_MARKET_THRESHOLDS["1H"] = {
    "near_certain": 0.58, "near_certain_margin": 0.14,
    "high": 0.46, "high_margin": 0.10,
    "medium_high": 0.40, "medium_high_margin": 0.07,
    "medium": 0.36, "medium_margin": 0.04,
    "draw_medium_high": 0.34, "draw_medium_high_margin": 0.04,
    "draw_medium": 0.32,
}

# Minimum estimated success probability for a match to qualify as a Banker
# bet (highest probability-of-success report).
# BANKER_MIN_PCT (minimum success probability for Banker bet) loaded from
# data/prediction_config.json at runtime; default 0.72.
_def_banker_min_pct = 0.72


def _banker_min_pct():
    return _load_prediction_config().get("banker_min_pct", _def_banker_min_pct)

def _get_league_difficulty(league: str) -> dict:
    """Difficulty of one exact competition, judged against its own base rates.

    The old implementation used ``LIKE '<country>%'`` and one absolute hit-rate
    threshold for every market.  That pooled the Premier League with the FA
    Cup, women's and reserve competitions, and treated a 40% 1X2 hit rate (high
    for a Draw-heavy sample) the same as a 40% DC hit rate (well below base).
    ``league_stats`` keeps the competition exact and scores the edge in points
    over the base rate of the selections actually picked.
    """
    try:
        import league_stats
        return league_stats.difficulty(league)
    except Exception:
        return {"level": "medium", "accuracy": 0, "matches": 0,
                "base_pct": 0, "edge_pts": 0, "reason": "Could not determine league difficulty",
                "grade": "unknown", "league_key": "unknown"}


# Full league name → Forebet prefix mapping (used in calibration_log)
_LEAGUE_TO_FOREBET_PREFIX = {
    "romania": "Ro", "argentina": "Ar", "australia": "Au", "brazil": "Br",
    "bolivia": "Bo", "chile": "Cl", "colombia": "Co", "costa rica": "Cr",
    "czech": "Cz", "denmark": "Dk", "ecuador": "Ec", "estonia": "Ee",
    "finland": "Fi", "georgia": "Ge", "guatemala": "Gt", "hungary": "Hu",
    "ireland": "Ie", "iceland": "Is", "israel": "Il", "kazakhstan": "Kz",
    "kenya": "Ke", "korea": "Kr", "kuwait": "Kw", "kyrgyzstan": "Kg",
    "lebanon": "Lb", "lithuania": "Lt", "latvia": "Lv", "moldova": "Md",
    "mexico": "Mx", "morocco": "Mo", "malawi": "Mw", "macedonia": "Mk",
    "nicaragua": "Ni", "norway": "No", "panama": "Pa", "peru": "Pe",
    "paraguay": "Py", "poland": "Pl", "russia": "Ru", "serbia": "Rs",
    "sweden": "Se", "slovenia": "Si", "slovakia": "Sk", "switzerland": "Ch",
    "scotland": "Sc", "el salvador": "Sv", "ukraine": "Ua", "usa": "Us",
    "uruguay": "Uy", "venezuela": "Ve", "zimbabwe": "Zw",
    "conmebol": "CS", "uefa champions": "CL", "uefa europa": "EL",
    "conference league": "ECL", "copa libertadores": "CL",
    "copa sudamericana": "CS", "caribbean": "Ca",
}


def _resolve_league_prefix(league: str) -> str:
    """Resolve a full league name (e.g. 'Romania Divizia A') to its Forebet prefix (e.g. 'Ro1').

    The calibration_log stores leagues as 'Ro1 Team1 Team2', so we need the
    short prefix to query it.  Falls back to extracting the first word if no
    mapping is found.
    """
    if not league:
        return ""
    t = league.lower().strip()

    # 1. Try known full-name → prefix mapping + optional division number
    for name, prefix in _LEAGUE_TO_FOREBET_PREFIX.items():
        if name in t:
            # Extract division number if present (e.g. "Divizia A" → 1, "Serie B" → 2)
            div_m = re.search(r'(?:serie|division|liga|league|division)\s*([1-9])', t)
            div_num = div_m.group(1) if div_m else ""
            # Some leagues have letter suffixes (e.g. BrC, AuN)
            letter_m = re.search(r'(?:cup|copa|taça|Shield|NPL|state)', t)
            letter = ""
            if "cup" in t or "copa" in t or "taça" in t:
                letter = "C"
            elif "npl" in t or "national premier" in t:
                letter = "N"
            elif "serie a" in t or "primera" in t or "division 1" in t:
                div_num = "1"
            elif "serie b" in t or "segunda" in t or "division 2" in t:
                div_num = "2"
            return f"{prefix}{letter or div_num}"

    # 2. Fallback: first word (handles "Ro1 ..." or "Ar3 ..." style inputs)
    m = re.match(r'^([A-Za-z]+\d?)\s', league or '')
    if m:
        return m.group(1)
    m2 = re.match(r'^([A-Za-z]+\d?)$', league or '')
    if m2:
        return m2.group(1)
    return ""


def _recent_rating(stat: dict) -> str:
    """Hot/warm/cold label for one base-relative league stat.

    One rule, shared by the card view's League (7d) badge and the
    ``--hot-leagues`` slate filter: hot needs at least 5 scored picks and a
    +5pt edge over the base rates of the selections actually picked.
    """
    if stat.get("n", 0) < 5:
        return "unknown"
    edge = stat.get("edge_pts", 0.0)
    if edge >= 5:
        return "hot"
    if edge >= -2:
        return "warm"
    return "cold"


def _get_league_recent_performance(league: str) -> dict:
    """Recent (7d) form of one exact competition, broken down by market.

    Raw hit rates are still printed for familiarity, but hot/warm/cold is now
    decided by the edge over the base rates of the selections actually picked.
    A 40% 1X2 week in a draw-heavy league is no longer "cold" by definition.
    """
    empty = {"overall": {"total": 0, "correct": 0, "pct": 0},
             "markets": {}, "rating": "unknown", "summary": "No recent data (7d)",
             "forebet": {"overall": {"total": 0, "correct": 0, "pct": 0},
                         "markets": {}, "measured": False}}
    try:
        import league_stats
        overall = league_stats.league_stat(league, days=7)
        if not overall["n"]:
            return empty
        markets = {}
        parts = []
        for mk in ("1X2", "O/U", "BTTS"):
            st = league_stats.market_stat(league, mk, days=7)
            if not st["n"]:
                continue
            markets[mk] = {"total": st["n"], "correct": st["correct"],
                           "pct": st["pct"], "edge_pts": st["edge_pts"],
                           "grade": st["grade"]}
            parts.append(f"{mk} {st['pct']:.0f}%({st['correct']}/{st['n']}, "
                         f"{st['edge_pts']:+.0f}pt)")
        edge = overall["edge_pts"]
        rating = _recent_rating(overall)
        summary = (f"Last 7d: {overall['pct']:.0f}% ({overall['correct']}/{overall['n']}, "
                   f"{edge:+.0f}pt vs base)" + (f" | {' '.join(parts)}" if parts else ""))
        result = {"overall": {"total": overall["n"], "correct": overall["correct"],
                              "pct": overall["pct"], "edge_pts": edge},
                  "markets": markets, "rating": rating, "summary": summary}
        # Forebet's OWN pick accuracy over the same window, for a like-for-like
        # model-vs-Forebet comparison (and to see where Forebet is the better
        # source).  Never invents a number: unmeasured stays n=0.
        result["forebet"] = _get_forebet_recent_performance(league)
        fb_ov = result["forebet"].get("overall", {})
        if result["forebet"].get("measured") and fb_ov.get("total", 0) > 0:
            result["forebet"]["model_vs_forebet_pts"] = (
                fb_ov["pct"] - result["overall"]["pct"])
        return result
    except Exception:
        return dict(empty, summary="Error loading data")


def _get_forebet_recent_performance(league: str, days: int = 7) -> dict:
    """Forebet's own pick accuracy (last N days) for one exact competition.

    Mirrors `_get_league_recent_performance`'s model series but scores
    Forebet's independent prediction.  Returns overall + per-market, plus
    `model_vs_forebet_pts` (Forebet pct − model pct; negative = model better).
    Unmeasured stays n=0; thin samples are flagged, never padded.
    """
    empty = {"overall": {"total": 0, "correct": 0, "pct": 0},
             "markets": {}, "measured": False}
    try:
        import league_stats
        overall = league_stats.forebet_stat(league, days=days)
        if not overall["n"]:
            return empty
        markets = {}
        for mk in ("1X2", "O/U", "BTTS"):
            st = league_stats.forebet_stat(league, market=mk, days=days)
            if not st["n"]:
                continue
            markets[mk] = {"total": st["n"], "correct": st["correct"], "pct": st["pct"]}
        return {"overall": {"total": overall["n"], "correct": overall["correct"],
                            "pct": overall["pct"]},
                "markets": markets, "measured": True}
    except Exception:
        return empty


def _source_stat_text(stat: dict) -> str:
    """`pct(correct/total)` or `—(0/0)` when that source has no measured rows."""
    if not stat or not stat.get("measured") or not stat.get("total", 0):
        return "—(0/0)"
    return f'{stat["pct"]:.0f}%({stat["correct"]}/{stat["total"]})'


def _recent_1x2_source_performance(league: str, source: str, days: int = 7) -> dict:
    """Per-league recent 1X2 accuracy for one independent prediction source."""
    return _recent_source_performance(league, source, market="1X2", days=days)


def _recent_source_performance(league: str, source: str, market: str = "1X2",
                               days: int = 7) -> dict:
    """Per-league recent 1X2/O/U accuracy for one independent prediction source.

    Series are deliberately not combined. Sources are `probability-model`
    (Forebet probabilities; `forebet_prob_*`, falling back to `forebet_*_pct`,
    `forebet_over25_pct`) and `ml-model` (`ml_prob_*`, `ml_prob_over/under`).
    O/U scores Over/Under 2.5. Exact-competition keying uses
    `league_stats.league_aliases`. Unmeasured stays n=0; nothing is padded.
    `_fixture_key` collapses duplicate URLs for the same fixture.
    """
    empty = {"total": 0, "correct": 0, "pct": 0.0, "measured": False, "market": market}
    try:
        import league_stats
        from database import get_db
        aliases = set(league_stats.league_aliases(league))
        if not aliases:
            return empty
        conn = get_db()
        rows = conn.execute(
            "SELECT id, league, forebet_url, created_at, "
            "actual_home_goals, actual_away_goals, actual_result, "
            "forebet_pred, forebet_prob_home, forebet_prob_draw, forebet_prob_away, "
            "forebet_home_pct, forebet_draw_pct, forebet_away_pct, forebet_over25_pct, "
            "ml_prob_home, ml_prob_draw, ml_prob_away, ml_prob_over, ml_prob_under "
            "FROM matches "
            "WHERE actual_home_goals IS NOT NULL AND actual_away_goals IS NOT NULL "
            "AND created_at >= datetime('now', ?)",
            (f"-{int(days)} days",),
        ).fetchall()
        conn.close()
    except Exception:
        return empty

    n = 0
    correct = 0
    seen = set()
    for r in rows:
        if not (set(league_stats.league_aliases(r["league"])) & aliases):
            continue
        fixture = league_stats._fixture_key(r["id"], r["forebet_url"])
        if fixture in seen:
            continue
        hg = r["actual_home_goals"]
        ag = r["actual_away_goals"]
        total_goals = hg + ag
        actual_1x2 = "H" if hg > ag else "A" if hg < ag else "D"
        actual_ou = total_goals > 2.5
        if source in ("probability-model", "forebet-model"):
            if market == "1X2":
                home = r["forebet_prob_home"] if r["forebet_prob_home"] is not None else r["forebet_home_pct"]
                draw = r["forebet_prob_draw"] if r["forebet_prob_draw"] is not None else r["forebet_draw_pct"]
                away = r["forebet_prob_away"] if r["forebet_prob_away"] is not None else r["forebet_away_pct"]
                pred_1x2 = _top_1x2_code(home, draw, away)
                ok = pred_1x2 == actual_1x2 if pred_1x2 is not None else None
            elif market == "O/U":
                if r["forebet_over25_pct"] is None:
                    ok = None
                else:
                    pred_ou = r["forebet_over25_pct"] > 50
                    ok = pred_ou == actual_ou
            else:
                ok = None
        elif source == "ml-model":
            if market == "1X2":
                pred_1x2 = _top_1x2_code(r["ml_prob_home"], r["ml_prob_draw"], r["ml_prob_away"])
                ok = pred_1x2 == actual_1x2 if pred_1x2 is not None else None
            elif market == "O/U":
                if r["ml_prob_over"] is None:
                    ok = None
                else:
                    under = r["ml_prob_under"] if r["ml_prob_under"] is not None else 1.0 - r["ml_prob_over"]
                    pred_ou = r["ml_prob_over"] > under
                    ok = pred_ou == actual_ou
            else:
                ok = None
        else:
            ok = None
        if ok is None:
            continue
        seen.add(fixture)
        n += 1
        correct += 1 if ok else 0
    if not n:
        return empty
    return {"total": n, "correct": correct, "pct": round(100.0 * correct / n, 1),
            "measured": True, "market": market}


def _get_league_market_accuracy(league: str, market: str) -> dict:
    """Get base-relative accuracy for one exact league+market combo.

    Returns the legacy ``total``/``correct``/``pct`` contract plus the measured
    ``base_pct`` and ``edge_pts``.  The 7-day window is kept for recent gating;
    unmeasured combinations stay at zero instead of borrowing a country pool.
    """
    try:
        import league_stats
        st = league_stats.market_stat(league, market, days=7)
        if st["n"] < 5:
            return {"total": st["n"], "correct": st["correct"], "pct": 0,
                    "base_pct": st["base_pct"], "edge_pts": 0, "grade": "unknown"}
        return {"total": st["n"], "correct": st["correct"], "pct": st["pct"],
                "base_pct": st["base_pct"], "edge_pts": st["edge_pts"],
                "grade": st["grade"]}
    except Exception:
        return {"total": 0, "correct": 0, "pct": 0}


def _pick_correct_for_result(market: str, pick: str, hg, ag) -> bool | None:
    """Evaluate whether a (market, pick) bet won given final score.
    Returns True/False, or None for a push (DNB on a draw)."""
    if hg is None or ag is None or not pick:
        return None
    outcome = "Home win" if hg > ag else "Away win" if hg < ag else "Draw"
    if market == "1X2":
        return pick == outcome
    if market == "O/U":
        total = hg + ag
        if "Over" in pick:
            return total > float(pick.split()[-1])
        if "Under" in pick:
            return total <= float(pick.split()[-1])
    if market == "BTTS":
        both = hg > 0 and ag > 0
        return (pick == "Yes" and both) or (pick == "No" and not both)
    if market == "DNB":
        if outcome == "Draw":
            return None  # push — stake returned
        return (pick == "Home" and outcome == "Home win") or (pick == "Away" and outcome == "Away win")
    if market == "DC":
        if pick == "1X":
            return outcome in ("Home win", "Draw")
        if pick == "X2":
            return outcome in ("Away win", "Draw")
        if pick == "12":
            return outcome in ("Home win", "Away win")
    return None


# ── Past-performance calibration for the DNB derived market ──
# The DNB isotonic map (refit cleanly from stored 1X2 probabilities) lives in
# calibration_params.json and is applied at prediction time with two safety
# guards: shrinkage toward the raw estimate for small training samples, and a
# hard cap on any single point's movement (stale-params guard). BTTS and DC
# deliberately get no map (measured worse on clean canonical rows), and
# 1X2 / O/U use the per-outcome / per-line maps from calibration_learner.
_ISOTONIC_CACHE = {}

# ── Per-league statistical experts ──────────────────────────────────────────
# Loaded lazily from data/league_experts.json (built by
# scripts/build_league_experts.py).  Each expert carries per-league base rates,
# component accuracies and a shrinkage-weighted calibration multiplier that
# scales the model's edge over the base rate in that league.  Leagues below the
# sample floor fall back to the global model — an unmeasured league is not a
# proven one.
_LEAGUE_EXPERTS_CACHE = None
_LEAGUE_EXPERTS_PATH = Path(__file__).parent / "data" / "league_experts.json"


def _load_league_experts() -> dict:
    """Load the league-experts ledger, cached in memory."""
    global _LEAGUE_EXPERTS_CACHE
    if _LEAGUE_EXPERTS_CACHE is not None:
        return _LEAGUE_EXPERTS_CACHE
    try:
        _LEAGUE_EXPERTS_CACHE = json.loads(_LEAGUE_EXPERTS_PATH.read_text())
    except Exception:
        _LEAGUE_EXPERTS_CACHE = {"experts": {}}
    return _LEAGUE_EXPERTS_CACHE


def _apply_league_calibration(data: dict, p_home: float, p_draw: float,
                              p_away: float) -> tuple:
    """Scale the model's edge over the base rate by the league expert.

    ``adjusted = base_rate + (calibrated - base_rate) * effective_mult`` where
    ``effective_mult = 1.0 + confidence * (multiplier - 1.0)``.  When a league
    has no expert (thin sample) or its multiplier is 1.0, probabilities are
    unchanged.  Results are re-normalised to sum to 1.0.

    Only applied to 1X2 probabilities; derived markets (O/U, BTTS) keep their
    own global calibration.
    """
    experts = _load_league_experts().get("experts", {})
    league_key = detect_league(data.get("league", "") or "")
    expert = experts.get(league_key)
    if not expert:
        return p_home, p_draw, p_away

    # Only apply expert calibration to specific named leagues.  The "default"
    # bucket is the catch-all for unrecognized leagues — damping edges there is
    # unjustified (an unmeasured league is not a proven one).
    if league_key == "default":
        return p_home, p_draw, p_away

    cal = expert.get("calibration") or {}
    multiplier = cal.get("multiplier")
    confidence = cal.get("confidence", 0.0)
    if multiplier is None or not confidence:
        return p_home, p_draw, p_away

    br = expert.get("base_rates") or {}
    base_home = br.get("home_win_rate")
    base_draw = br.get("draw_rate")
    base_away = br.get("away_win_rate")
    if base_home is None or base_draw is None or base_away is None:
        return p_home, p_draw, p_away

    effective_mult = 1.0 + confidence * (multiplier - 1.0)
    if abs(effective_mult - 1.0) < 1e-6:
        return p_home, p_draw, p_away

    adj_home = base_home + (p_home - base_home) * effective_mult
    adj_draw = base_draw + (p_draw - base_draw) * effective_mult
    adj_away = base_away + (p_away - base_away) * effective_mult

    # Clamp to [0, 1] and re-normalise.
    adj_home = max(0.0, min(1.0, adj_home))
    adj_draw = max(0.0, min(1.0, adj_draw))
    adj_away = max(0.0, min(1.0, adj_away))
    total = adj_home + adj_draw + adj_away
    if total <= 0:
        return p_home, p_draw, p_away
    return adj_home / total, adj_draw / total, adj_away / total


class _IsotonicMap:
    """Thin isotonic map reconstructed once and cached per market."""

    def __init__(self, md: dict):
        import numpy as np
        if "X_thresholds" in md:
            X = np.asarray(md["X_thresholds"], dtype=float)
            y = np.asarray(md["y_thresholds"], dtype=float)
        elif "X_train" in md and "y_train" in md:
            from sklearn.isotonic import IsotonicRegression
            ir = IsotonicRegression(increasing="auto", out_of_bounds="clip")
            ir.fit(np.asarray(md["X_train"], dtype=float),
                   np.asarray(md["y_train"], dtype=float))
            X, y = ir.X_thresholds_, ir.y_thresholds_
        else:
            X, y = None, None
        self.X = X
        self.Y = y
        self.n = int(md.get("n_samples") or 0)

    def predict(self, prob: float) -> float:
        import numpy as np
        if self.X is None or len(self.X) == 0:
            return None
        x = float(np.clip(prob, float(self.X[0]), float(self.X[-1])))
        return float(np.interp(x, self.X, self.Y))


def _market_calibrate(market: str, prob: float) -> float:
    """Apply the past-performance isotonic map for a derived market, with
    small-sample shrinkage and a ±0.12 per-point movement cap."""
    if prob is None or prob <= 0:
        return prob
    if market not in _ISOTONIC_CACHE:
        _m = None
        try:
            with (Path(__file__).parent / "calibration_params.json").open() as f:
                _store = json.load(f)
            _md = (_store.get("markets") or {}).get(market)
            if _md:
                _m = _IsotonicMap(_md)
        except Exception:
            _m = None
        _ISOTONIC_CACHE[market] = _m
    m = _ISOTONIC_CACHE[market]
    if m is None:
        return prob
    try:
        cal = m.predict(prob)
    except Exception:
        return prob
    if cal is None:
        return prob
    w = 1.0 if m.n >= 1200 else (0.4 + 0.6 * (m.n / 1200.0))
    cal = prob * (1 - w) + cal * w
    if abs(cal - prob) > 0.12:
        cal = prob + (0.12 if cal > prob else -0.12)
    return float(cal)


# ── First-half goal shares ──
# HT goals as a fraction of full-time goals, learned from history.db.  Only a
# few thousand tracked matches have HT scores, so per-league estimates are
# shrunk hard toward the global prior.
_HT_SHARES = None


def _first_half_shares(league_key: str) -> tuple:
    """Return (home_share, away_share) = fraction of FT goals scored before HT.

    Used to derive expected first-half goals from the full-match expected
    goals, which drives the 1H 3-Way market."""
    global _HT_SHARES
    if _HT_SHARES is None:
        shares = {"global": {"home": 0.40, "away": 0.40, "n": 0}}
        rows = []
        try:
            from database import get_db
            conn = get_db()
            rows = conn.execute(
                "SELECT league, actual_home_goals, actual_away_goals, "
                "ht_home_goals, ht_away_goals FROM matches "
                "WHERE ht_home_goals IS NOT NULL AND actual_home_goals IS NOT NULL "
                "AND actual_home_goals + actual_away_goals > 0").fetchall()
            conn.close()
        except Exception:
            rows = []
        sums = {}
        for r in rows:
            g = sums.setdefault("__global__", {"hh": 0, "hh_ft": 0, "ah": 0, "ah_ft": 0, "n": 0})
            g["hh"] += r["ht_home_goals"] or 0
            g["hh_ft"] += r["actual_home_goals"] or 0
            g["ah"] += r["ht_away_goals"] or 0
            g["ah_ft"] += r["actual_away_goals"] or 0
            g["n"] += 1
            lk = _resolve_league_prefix(r["league"] or "") or (r["league"] or "Unknown")
            s = sums.setdefault(lk, {"hh": 0, "hh_ft": 0, "ah": 0, "ah_ft": 0, "n": 0})
            s["hh"] += r["ht_home_goals"] or 0
            s["hh_ft"] += r["actual_home_goals"] or 0
            s["ah"] += r["ht_away_goals"] or 0
            s["ah_ft"] += r["actual_away_goals"] or 0
            s["n"] += 1
        glob = sums.get("__global__")
        if glob and glob["n"] > 20:
            if glob["hh_ft"]:
                shares["global"]["home"] = glob["hh"] / glob["hh_ft"]
            if glob["ah_ft"]:
                shares["global"]["away"] = glob["ah"] / glob["ah_ft"]
            shares["global"]["n"] = glob["n"]
        gh = shares["global"]
        for lk, s in sums.items():
            if lk == "__global__" or s["n"] < 15:
                continue
            lh = s["hh"] / s["hh_ft"] if s["hh_ft"] else gh["home"]
            la = s["ah"] / s["ah_ft"] if s["ah_ft"] else gh["away"]
            w = s["n"] / float(s["n"] + 40)
            shares[lk] = {"home": gh["home"] * (1 - w) + lh * w,
                          "away": gh["away"] * (1 - w) + la * w,
                          "n": s["n"]}
        _HT_SHARES = shares
    s = _HT_SHARES.get(league_key) or _HT_SHARES["global"]
    return (s["home"], s["away"])


def _model_market_strengths(market: str, min_samples: int = 10) -> dict:
    """Per-model per-market historical accuracy for the two models shown in the
    Best-alt comparison — FB (Forebet-based) and ML (ML-only).

    Uses clean model_market_accuracy rows first (exact model picks), falling
    back to calibration_log.forebet_correct (FB) and ml_league_accuracy (ML)
    proxies until the table accumulates enough samples. Pre-2026-11-29 rows
    are excluded because they recorded the weakest pick in each market.

    Returns dict:
        fb_acc, ml_acc  (fractional accuracy, or None when insufficient data)
        fb_n, ml_n      (sample counts)
        fb_w, ml_w      (normalized blend weights for combining probabilities)
    """
    import datetime
    from database import get_db
    prior = 0.50
    K = 30  # credibility pseudo-count: acc_eff = acc*(n/(n+K)) + prior*(1 - n/(n+K))
    result = {"fb_acc": None, "ml_acc": None, "fb_n": 0, "ml_n": 0,
              "fb_w": 0.5, "ml_w": 0.5}

    fb_acc = ml_acc = None
    fb_n = ml_n = 0

    # ── Exact per-model tracking (FB model pick vs ML model pick) ──
    # Rows written before 2026-11-29 recorded the LAST (weakest) candidate in
    # each market, not the model's best pick.  They are a corrupted cache, not
    # evidence, so fall back to the proxy ledgers until clean rows accumulate.
    try:
        conn = get_db()
        exact = conn.execute(
            "SELECT model, total, correct FROM model_market_accuracy "
            "WHERE market = ? AND last_updated >= '2026-11-29' AND total >= ?",
            (market, min_samples),
        ).fetchall()
        conn.close()
        for row in exact:
            acc = row["correct"] / row["total"] if row["total"] else None
            if row["model"] == "fb" and acc is not None:
                fb_acc, fb_n = acc, row["total"]
            elif row["model"] == "ml" and acc is not None:
                ml_acc, ml_n = acc, row["total"]
    except Exception:
        pass

    # ── Fallbacks until exact data is available ──
    if fb_acc is None:
        try:
            conn = get_db()
            cutoff = (datetime.datetime.now() - datetime.timedelta(days=120)).strftime("%Y-%m-%d")
            row = conn.execute("""
                SELECT COUNT(*) as n, SUM(forebet_correct) as c
                FROM calibration_log
                WHERE market = ? AND forebet_pred IS NOT NULL
                  AND forebet_correct IS NOT NULL AND created_at >= ?
            """, (market, cutoff)).fetchone()
            conn.close()
            if row and row["n"] >= min_samples:
                fb_n = row["n"]
                fb_acc = (row["c"] or 0) / row["n"]
        except Exception:
            pass
    if ml_acc is None:
        try:
            conn = get_db()
            row = conn.execute("""
                SELECT SUM(ml_total) as ml_total, SUM(ml_correct) as ml_correct
                FROM ml_league_accuracy WHERE market = ?
            """, (market,)).fetchone()
            conn.close()
            if row and row["ml_total"] >= min_samples:
                ml_n = row["ml_total"]
                ml_acc = (row["ml_correct"] or 0) / row["ml_total"]
        except Exception:
            pass

    result["fb_acc"], result["fb_n"] = fb_acc, fb_n
    result["ml_acc"], result["ml_n"] = ml_acc, ml_n

    def _blend(acc, n):
        if acc is None or n <= 0:
            return prior
        k = n / (n + K)
        return acc * k + prior * (1 - k)

    fb_eff = _blend(fb_acc, fb_n)
    ml_eff = _blend(ml_acc, ml_n)
    total = fb_eff + ml_eff
    result["fb_w"] = fb_eff / total
    result["ml_w"] = ml_eff / total
    return result


def _kelly_interpretation(kelly_pct: float) -> str:
    """Human-readable Kelly stake interpretation."""
    if kelly_pct <= 0:
        return "No edge"
    if kelly_pct < 1.0:
        return "Minimal edge — skip or paper trade"
    if kelly_pct < 2.0:
        return "Small edge — fractional stake"
    if kelly_pct < 3.5:
        return "Moderate edge — measured bet"
    if kelly_pct < 5.0:
        return "Strong edge — confident position"
    return "Very strong edge — max stake (5% cap)"


_CALIBRATED_ONCE = False


def _auto_calibrate_thresholds(force: bool = False):
    """Load calibration data from DB and conservatively adjust thresholds,
    per market.  Requires sufficient sample size and only tightens (raises)
    thresholds when overconfidence is detected — never loosens with small
    samples.

    Runs at most once per process.  Previously this rescanned ~60k
    ``calibration_log`` rows *and* re-applied the tightening step on **every
    match**, so per-link it cost ~115ms x N and ratcheted thresholds ever
    tighter across a slate (order-dependent).  The calibration inputs don't
    change during a run, so once-per-process matches the intended semantics
    (``backtest.py`` already no-ops it after a single call).  ``force=True``
    re-runs it.  Nothing in the calibration output depends on per-match data,
    so hoisting it out of the per-link loop changes no per-match inputs.
    """
    global _CALIBRATED_ONCE
    if _CALIBRATED_ONCE and not force:
        return
    try:
        from database import get_canonical_calibration_rows
        rows_raw = get_canonical_calibration_rows()
        total_pool = len(rows_raw)

        # Require minimum total pool to avoid noisy adjustments
        if total_pool < 50:
            return

        # Group the canonical rows by (market, confidence): one scored
        # pick per resolved match (its current primary).
        agg = {}
        for r in rows_raw:
            if r["correct"] is None:
                continue
            k = (r["market"] or "default", r["confidence"] or "")
            d = agg.setdefault(k, {"total": 0, "correct": 0})
            d["total"] += 1
            d["correct"] += int(r["correct"])
        rows = []
        for (market, conf), d in sorted(agg.items()):
            if d["total"] == 0:
                continue
            rows.append({
                "market": market,
                "confidence": conf,
                "total": d["total"],
                "pct": round(100.0 * d["correct"] / d["total"], 1),
            })

        adjusted = 0
        min_samples = 15  # Lowered from 25 — adjust sooner
        target_map = {
            "Near Certain": 0.78,
            "High": 0.65,
            "Medium-High": 0.55,
            "Medium": 0.50,
        }
        key_map = {
            "Near Certain": "near_certain",
            "High": "high",
            "Medium-High": "medium_high",
            "Medium": "medium",
        }
        cap_map = {"near_certain": 0.78, "high": 0.65, "medium_high": 0.55, "medium": 0.50}
        # 1X2-style markets are badly overconfident, so High gets a bigger step
        step_map = {"near_certain": 0.04, "high": 0.08, "medium_high": 0.03, "medium": 0.02}

        for row in rows:
            market = row["market"] or "default"
            key = key_map.get(row["confidence"])
            if key is None:
                continue
            store = _MARKET_THRESHOLDS.get(market) or _MARKET_THRESHOLDS["default"]
            if store is None:
                continue
            actual_pct = row["pct"] / 100.0
            target = target_map.get(row["confidence"], 0.50)
            n = row["total"]
            if n < min_samples:
                continue

            # Only tighten (raise thresholds) when overconfident
            # Never loosen (lower thresholds) automatically — that introduces risk
            if actual_pct < target - 0.03:
                store[key] = min(cap_map[key], store[key] + step_map[key])
                adjusted += 1

        # Validate hierarchy per market: Near_Certain > High > Medium-High > Medium
        for store in [CALIBRATED_THRESHOLDS] + list(_MARKET_THRESHOLDS.values()):
            nc = store["near_certain"]
            hi = store["high"]
            mh = store["medium_high"]
            me = store["medium"]
            if not (nc > hi > mh > me):
                store["near_certain"] = max(nc, hi + 0.05)
                store["high"] = max(hi, mh + 0.05)
                store["medium_high"] = max(mh, me + 0.05)
                adjusted += 1

        if adjusted:
            print(f"[calibrate] Thresholds tightened from {total_pool} calibration records ({adjusted} changes)",
                  file=sys.stderr, flush=True)
        _CALIBRATED_ONCE = True
    except Exception as e:
        print(f"[calibrate] Could not auto-calibrate: {e}", file=sys.stderr, flush=True)


def _ppg(form_str: str, dates: list = None, decay_days: float = 30.0) -> float:
    """Points per game from a form string like 'WDLDDL', with optional recency
    weighting. Most recent matches count more; older matches decay exponentially.

    Args:
        form_str: String of W/D/L results, most recent first.
        dates: Optional list of date strings (same length as form_str) for
               recency weighting. If None, equal weighting is used.
        decay_days: Half-life in days for recency decay (default 30).
    """
    chars = [c for c in form_str if c in "WDL"]
    if not chars:
        return 1.2

    if dates is None:
        # Equal weighting
        pts = sum(3 if c == "W" else 1 if c == "D" else 0 for c in chars)
        n = len(chars)
        return pts / n if n >= 3 else 1.2

    # Recency-weighted PPG
    total_weight = 0.0
    weighted_pts = 0.0
    for i, c in enumerate(chars):
        # Exponential decay: weight = 0.5 ^ (age_days / decay_days)
        try:
            age_days = _recency_weight_to_days(dates[i], decay_days)
        except (ValueError, TypeError, IndexError):
            age_days = decay_days  # treat as average age
        weight = 0.5 ** (age_days / decay_days) if age_days >= 0 else 1.0
        pts = 3 if c == "W" else 1 if c == "D" else 0
        weighted_pts += pts * weight
        total_weight += weight

    if total_weight == 0:
        return 1.2
    return weighted_pts / total_weight


def _recency_weight_to_days(date_str: str, decay_days: float = 30.0) -> float:
    """Convert a date string to days ago. Handles 'dd/mm/yyyy' format."""
    from datetime import datetime
    try:
        dt = datetime.strptime(date_str, "%d/%m/%Y")
        return max(0, (datetime.now() - dt).days)
    except (ValueError, TypeError):
        return decay_days  # default to average age if unparseable


def _form_rates(matches: list) -> dict:
    """Compute W/D/L rates from a list of form match dicts."""
    n = len(matches)
    if n == 0:
        return {"w": 0, "d": 0, "l": 0, "gf_avg": 0, "ga_avg": 0, "pts_avg": 0, "n": 0}
    w = sum(1 for m in matches if m.get("result") == "W")
    d = sum(1 for m in matches if m.get("result") == "D")
    l = n - w - d
    gf = sum(m.get("gf", 0) for m in matches)
    ga = sum(m.get("ga", 0) for m in matches)
    pts = w * 3 + d
    return {
        "w": w, "d": d, "l": l,
        "gf_avg": gf / n, "ga_avg": ga / n,
        "pts_avg": pts / n, "n": n,
        "wins": w, "draws": d, "losses": l,
        "gf_total": gf, "ga_total": ga, "gd": gf - ga,
    }


def build_form_analysis(data: dict) -> dict:
    """Build comprehensive form analysis from scraped match details.

    Analyzes:
      1. Last 6 overall matches for H and A teams
      2. Venue-specific: last 6 home for H, last 6 away for A
      3. Common opponents: compare goals vs shared opponents
      4. League standing differential (pos, GF, GA)
      5. Returns reasoning strings + signal for probability adjustment
    """
    hd = data.get("home_form_details", [])
    ad = data.get("away_form_details", [])

    result = {
        "reasoning": [],
        "signal": 0.0,
        "signal_parts": [],
    }

    if not hd and not ad:
        return result

    # ── Step 1: Overall form (last 6) ──
    h_last6 = hd[:6]
    a_last6 = ad[:6]
    h_overall = _form_rates(h_last6)
    a_overall = _form_rates(a_last6)

    if h_last6:
        result["reasoning"].append(
            f"H last 6: {h_overall['w']}W-{h_overall['d']}D-{h_overall['l']}L "
            f"({h_overall['gf_avg']:.1f}gf {h_overall['ga_avg']:.1f}ga, "
            f"{h_overall['pts_avg']:.1f} ppg)"
        )
    if a_last6:
        result["reasoning"].append(
            f"A last 6: {a_overall['w']}W-{a_overall['d']}D-{a_overall['l']}L "
            f"({a_overall['gf_avg']:.1f}gf {a_overall['ga_avg']:.1f}ga, "
            f"{a_overall['pts_avg']:.1f} ppg)"
        )

    # ── Step 2: Venue-specific form ──
    h_home_matches = [m for m in hd if m.get("venue") == "home"][:6]
    a_away_matches = [m for m in ad if m.get("venue") == "away"][:6]
    h_home = _form_rates(h_home_matches)
    a_away = _form_rates(a_away_matches)

    if h_home_matches:
        result["reasoning"].append(
            f"H at home: {h_home['w']}W-{h_home['d']}D-{h_home['l']}L "
            f"({h_home['gf_avg']:.1f}gf {h_home['ga_avg']:.1f}ga)"
        )
    if a_away_matches:
        result["reasoning"].append(
            f"A away: {a_away['w']}W-{a_away['d']}D-{a_away['l']}L "
            f"({a_away['gf_avg']:.1f}gf {a_away['ga_avg']:.1f}ga)"
        )

    # ── Step 3: Common opponents analysis ──
    h_opps = {m.get("opponent", "").lower().strip(): m for m in h_last6 if m.get("opponent")}
    a_opps = {m.get("opponent", "").lower().strip(): m for m in a_last6 if m.get("opponent")}
    common = set(h_opps.keys()) & set(a_opps.keys())

    if common:
        h_gd_common = 0
        a_gd_common = 0
        h_gf_common = 0
        a_gf_common = 0
        details = []
        for opp in sorted(common):
            hm = h_opps[opp]
            am = a_opps[opp]
            h_gd_common += hm.get("gf", 0) - hm.get("ga", 0)
            a_gd_common += am.get("gf", 0) - am.get("ga", 0)
            h_gf_common += hm.get("gf", 0)
            a_gf_common += am.get("gf", 0)
            details.append(
                f"  vs {opp[:25]}: H {hm['gf']}-{hm['ga']}({hm['result']}) "
                f"A {am['gf']}-{am['ga']}({am['result']})"
            )
        result["reasoning"].append(
            f"Common opponents ({len(common)}): H GD {h_gd_common:+d} vs A GD {a_gd_common:+d}"
        )
        result["reasoning"].extend(details)

        # Signal: positive = away advantage, negative = home advantage
        if len(common) >= 2:
            gd_diff = a_gd_common - h_gd_common
            sig = max(-0.5, min(0.5, gd_diff * 0.10))
            result["signal"] += sig
            if abs(sig) >= 0.05:
                fav = "A" if sig > 0 else "H"
                result["signal_parts"].append(
                    f"Common opp edge: {fav} (GD diff {gd_diff:+d}, sig {sig:+.2f})"
                )

    # ── Step 4: League standing differential ──
    h_pos = data.get("home_pos")
    a_pos = data.get("away_pos")
    h_gf = data.get("home_avg_goals_for")
    h_ga = data.get("home_avg_goals_against")
    a_gf = data.get("away_avg_goals_for")
    a_ga = data.get("away_avg_goals_against")

    if h_pos and a_pos:
        pos_gap = h_pos - a_pos  # negative = H is higher
        if abs(pos_gap) >= 3:
            sig = max(-0.3, min(0.3, pos_gap * 0.04))
            result["signal"] += sig
            fav = "H" if pos_gap < 0 else "A"
            result["reasoning"].append(
                f"Standing: H #{h_pos} vs A #{a_pos} "
                f"({_ord(abs(pos_gap))} place gap, fav {fav}, sig {sig:+.2f})"
            )
            result["signal_parts"].append(f"Standing edge: {fav} ({abs(pos_gap)} pos)")

    if h_gf and h_ga and a_gf and a_ga:
        h_gd = h_gf - h_ga
        a_gd = a_gf - a_ga
        gd_diff = a_gd - h_gd  # positive = A has better GD
        if abs(gd_diff) >= 0.3:
            sig = max(-0.25, min(0.25, gd_diff * 0.08))
            result["signal"] += sig
            fav = "H" if gd_diff < 0 else "A"
            result["reasoning"].append(
                f"Goal diff: H {h_gd:+.1f} vs A {a_gd:+.1f} "
                f"(diff {gd_diff:+.1f}, fav {fav}, sig {sig:+.2f})"
            )
            result["signal_parts"].append(f"GD edge: {fav} ({gd_diff:+.1f})")

    # ── Step 5: Form momentum (recent trend) ──
    if len(h_last6) >= 3:
        h_recent3 = h_last6[:3]
        h_older3 = h_last6[3:6] if len(h_last6) >= 6 else h_last6[3:]
        h_r3 = _form_rates(h_recent3)
        h_o3 = _form_rates(h_older3) if h_older3 else {"pts_avg": h_r3["pts_avg"]}
        if h_r3["pts_avg"] - h_o3["pts_avg"] > 0.5:
            result["reasoning"].append("H trending up (recent 3 better than older)")
        elif h_o3["pts_avg"] - h_r3["pts_avg"] > 0.5:
            result["reasoning"].append("H trending down (recent 3 worse than older)")

    if len(a_last6) >= 3:
        a_recent3 = a_last6[:3]
        a_older3 = a_last6[3:6] if len(a_last6) >= 6 else a_last6[3:]
        a_r3 = _form_rates(a_recent3)
        a_o3 = _form_rates(a_older3) if a_older3 else {"pts_avg": a_r3["pts_avg"]}
        if a_r3["pts_avg"] - a_o3["pts_avg"] > 0.5:
            result["reasoning"].append("A trending up (recent 3 better than older)")
        elif a_o3["pts_avg"] - a_r3["pts_avg"] > 0.5:
            result["reasoning"].append("A trending down (recent 3 worse than older)")

    # ── Summary signal ──
    if result["signal_parts"]:
        result["reasoning"].insert(0,
            f"Form analysis signal: {result['signal']:+.2f} "
            f"({'favors A' if result['signal'] > 0 else 'favors H' if result['signal'] < 0 else 'neutral'})"
        )

    return result


def _ord(n):
    """Ordinal suffix for a number."""
    if not n:
        return ""
    n = int(n)
    if 11 <= n % 100 <= 13:
        return f"{n}th"
    return f"{n}{'th' if n % 10 not in (1,2,3) else {1:'st',2:'nd',3:'rd'}[n%10]}"


def _val(v, default=1.2):
    return v if v is not None else default


def estimate_goals(data: dict, profile: dict) -> tuple:
    """Estimate expected home/away goals from available data."""
    hf, af = data.get("home_form", ""), data.get("away_form", "")
    h_f = _ppg(hf) if hf else None
    a_f = _ppg(af) if af else None

    hp, ap = data.get("home_pos"), data.get("away_pos")
    total_teams = max(hp or 20, ap or 20) + 5

    # Base expected goals from league average
    base = profile["avg_goals"] / 2.0
    h_adv = profile.get("home_adv", 1.15)
    a_adv = 2.0 - h_adv  # Balanced advantage

    exp_h = base * h_adv
    exp_a = base * a_adv

    # Adjust for form — ADDITIVE offsets to avoid multiplicative compounding.
    # Form signal maps to ±0.15 goals max, weighted by sample size.
    hf_len = sum(1 for c in hf if c in "WDL") if hf else 0
    af_len = sum(1 for c in af if c in "WDL") if af else 0
    if h_f is not None:
        # h_f ranges ~0.5 (bad) to ~2.0 (good); map to ±0.15 goal offset
        form_offset = max(-0.15, min(0.15, (h_f - 1.2) * 0.2))
        form_offset *= min(1.0, (hf_len / 6) ** 0.5)  # shrink for short form
        exp_h += form_offset
    if a_f is not None:
        form_offset = max(-0.15, min(0.15, (a_f - 1.2) * 0.2))
        form_offset *= min(1.0, (af_len / 6) ** 0.5)
        exp_a += form_offset

    # Adjust for standings — ADDITIVE offsets, not multiplicative.
    # Top team gets +0.1 goals, bottom team gets -0.1 goals.
    if hp and ap and total_teams:
        # Offensive: higher position → slightly more goals
        exp_h += (total_teams - hp) / total_teams * 0.15
        exp_a += (total_teams - ap) / total_teams * 0.15
        # Defensive: higher position → slightly fewer conceded
        exp_a -= (total_teams - hp) / total_teams * 0.10
        exp_h -= (total_teams - ap) / total_teams * 0.10

    # Override with actual avg goals data if available
    h_gf = data.get("home_avg_goals_for")
    a_gf = data.get("away_avg_goals_for")
    h_ga = data.get("home_avg_goals_against")
    a_ga = data.get("away_avg_goals_against")
    if h_gf:
        exp_h = (exp_h + h_gf) / 2
    if a_gf:
        exp_a = (exp_a + a_gf) / 2
    if h_ga:
        exp_a = (exp_a + h_ga) / 2
    if a_ga:
        exp_h = (exp_h + a_ga) / 2

    # Venue-specific goal averages (home-at-home, away-at-away).
    # These come from a SMALL sample (often 3-5 home/away games) and are noisy
    # (e.g. 3.7 GF from 3 home games). Shrink them toward the season/league mean
    # with a conservative weight rather than a 50/50 blend, so a hot/cold venue
    # streak can't dominate expected goals.
    hh_gf = data.get("home_home_avg_goals_for")
    hh_ga = data.get("home_home_avg_goals_against")
    aa_gf = data.get("away_away_avg_goals_for")
    aa_ga = data.get("away_away_avg_goals_against")
    venue_w = 0.15  # venue stats get at most 15% weight (small samples of 3-5 games)
    if hh_gf:
        exp_h = exp_h * (1 - venue_w) + hh_gf * venue_w
    if aa_gf:
        exp_a = exp_a * (1 - venue_w) + aa_gf * venue_w
    if hh_ga:
        exp_a = exp_a * (1 - venue_w) + hh_ga * venue_w
    if aa_ga:
        exp_h = exp_h * (1 - venue_w) + aa_ga * venue_w

    # Shots-on-target proxy for xG
    h_sot = data.get("home_shots_ontarget_pct")
    a_sot = data.get("away_shots_ontarget_pct")
    h_tsh = data.get("home_total_shots_pg")
    a_tsh = data.get("away_total_shots_pg")
    if h_sot and h_tsh:
        # Expected goals ≈ shots_on_target * ~0.32 (realistic SoT conversion rate)
        h_xg_proxy = h_tsh * (h_sot / 100.0) * 0.32
        exp_h = (exp_h + h_xg_proxy) / 2
    if a_sot and a_tsh:
        a_xg_proxy = a_tsh * (a_sot / 100.0) * 0.32
        exp_a = (exp_a + a_xg_proxy) / 2

    # ── No-goal / clean-sheet discount (mirrors poisson_predict) ──
    home_score_rate = (data.get("home_scored_pct") or 100) / 100.0
    away_score_rate = (data.get("away_scored_pct") or 100) / 100.0
    home_cs_rate = (data.get("home_clean_sheets_pct") or 0) / 100.0
    away_cs_rate = (data.get("away_clean_sheets_pct") or 0) / 100.0
    exp_h *= (1.0 - 0.5 * (1.0 - home_score_rate)) * (1.0 - 0.5 * away_cs_rate)
    exp_a *= (1.0 - 0.5 * (1.0 - away_score_rate)) * (1.0 - 0.5 * home_cs_rate)

    # H2H goal average adjustment
    h2h_avg = data.get("h2h_avg_total_goals")
    h2h_m = data.get("h2h_matches", 0) or 0
    if h2h_avg and h2h_m >= 3:
        league_avg = profile.get("avg_goals", 2.5)
        h2h_adj = h2h_avg / league_avg
        h2h_adj = max(0.8, min(1.2, h2h_adj))  # clamp
        h2h_adj = 1.0 + (h2h_adj - 1.0) * min(1.0, h2h_m / 6)
        exp_h *= h2h_adj
        exp_a *= h2h_adj

    # Volatility regression: higher volatility -> regress toward league mean.
    # Also apply a mild general shrinkage toward league mean so that teams with
    # small/volatile samples (e.g. a 6-game form streak) cannot produce extreme
    # expected goals. This is the primary guard against over-confident extremes.
    vol = profile.get("volatility", 0.1)
    shrink = 0.10 + vol  # baseline 10% shrinkage, more for volatile leagues
    exp_h = exp_h * (1.0 - shrink) + base * shrink
    exp_a = exp_a * (1.0 - shrink) + base * shrink

    # ── High-scoring league adjustment ──
    # For leagues with avg_goals > 3.0, allow higher expected goals when venue
    # stats support it (prevents underestimation in volatile high-scoring leagues)
    if profile.get("avg_goals", 2.5) > 3.0:
        # Check if venue stats show high-scoring tendency
        hh_gf_val = data.get("home_home_avg_goals_for")
        aa_gf_val = data.get("away_away_avg_goals_for")
        if hh_gf_val is not None and aa_gf_val is not None:
            venue_avg = (hh_gf_val + aa_gf_val) / 2.0
            # If venue average is significantly higher than current estimate, allow upward adjustment
            if venue_avg > exp_h + exp_a + 0.5:
                # Blend toward venue average (conservative: 25% weight)
                target_total = (exp_h + exp_a) * 0.75 + venue_avg * 0.25
                ratio = target_total / (exp_h + exp_a) if (exp_h + exp_a) > 0 else 1.0
                exp_h *= ratio
                exp_a *= ratio

    # Expected goals no longer hard-capped at 3.5; base-rate-adjusted
    # valuation in the O/U scoring layer handles overestimation.
    exp_h, exp_a = _cap_expected_goals(exp_h, exp_a, profile.get("avg_goals", 2.5))

    return max(0.1, exp_h), max(0.1, exp_a)


def _cap_expected_goals(exp_h: float, exp_a: float, league_avg: float = 2.5) -> tuple:
    """No-op cap retained for call-site compatibility.

    Previously this hard-capped total expected goals at 3.5, which distorted
    Over/Under probabilities and broke the base-rate valuation introduced
    in the bias-correction update. With base-rate-adjusted edge scoring,
    realistic goal totals are required; the cap is removed.
    """
    return exp_h, exp_a


from functools import lru_cache


@lru_cache(maxsize=100000)
def poisson_prob(goals: float, k: int) -> float:
    """P(X = k) for Poisson(goals).

    Memoized: the 1X2/O-U builders re-ask the same (goals, k) pairs hundreds of
    times per match (e.g. ``prob_home_win`` re-sums the away pmf for every home
    score, and ``analyze_ml_only`` re-inverts ML probabilities over a ~2.5k-point
    grid).  The value is a pure function of its arguments, so caching changes
    nothing numerically but removes ~most of the ~370k ``poisson_prob`` calls a
    single match triggers.
    """
    import math
    return math.exp(-goals) * (goals ** k) / math.factorial(k)


def poisson_cdf(goals: float, k: int) -> float:
    """P(X <= k) for Poisson(goals)."""
    return sum(poisson_prob(goals, i) for i in range(k + 1))


def prob_exact_score(exp_h: float, exp_a: float, h: int, a: int) -> float:
    return poisson_prob(exp_h, h) * poisson_prob(exp_a, a)


def prob_home_win(exp_h: float, exp_a: float) -> float:
    """P(Home win) from independent Poissons."""
    total = 0.0
    # Sum over reasonable score range (0-7 goals)
    for h in range(8):
        for a in range(8):
            if h > a:
                total += poisson_prob(exp_h, h) * poisson_prob(exp_a, a)
    return total


def prob_draw(exp_h: float, exp_a: float) -> float:
    total = 0.0
    for s in range(8):
        total += poisson_prob(exp_h, s) * poisson_prob(exp_a, s)
    return total


def prob_away_win(exp_h: float, exp_a: float) -> float:
    return 1.0 - prob_home_win(exp_h, exp_a) - prob_draw(exp_h, exp_a)


def prob_over(exp_h: float, exp_a: float, threshold: float) -> float:
    """P(Total goals > threshold)."""
    total = exp_h + exp_a
    return 1.0 - poisson_cdf(total, int(threshold))


def _ou_exp(exp_h: float, exp_a: float):
    """Regression-to-mean expected goals for O/U valuation only.

    Fitted on 1,676 settled matches: the model's implied exp total averages
    2.17 vs 2.68 actual (bias -0.51), worst on low-exp predictions (exp 2.0 ->
    actual 2.6). Linear fit corrected = 0.601*total + 1.373, fixed point 3.44.
    Applied only to the O/U Poisson probabilities (the calibrated ML signal and
    the displayed/logic exp_total stay on their own scales); both sides are
    scaled proportionally so the home/away split is preserved. Games already
    above the fixed point are left untouched rather than pulled back down.
    """
    total = exp_h + exp_a
    corrected = 0.601 * total + 1.373
    if corrected <= total or total <= 0:
        return exp_h, exp_a
    ratio = corrected / total
    return exp_h * ratio, exp_a * ratio


def prob_btts(exp_h: float, exp_a: float, rho: float = 0.0) -> float:
    """P(Both teams score), with optional Dixon-Coles goal correlation adjustment.
    When rho < 0 (typical -0.12), reduces BTTS probability because low-scoring
    draws are less likely than independent Poisson suggests."""
    import math
    p_h_scores = 1.0 - math.exp(-exp_h)
    p_a_scores = 1.0 - math.exp(-exp_a)
    if rho < 0:
        p_both_zero = math.exp(-exp_h - exp_a)
        return p_h_scores * p_a_scores + rho * p_both_zero
    return p_h_scores * p_a_scores


def pick_from_odds(odds: tuple, our_prob: float, label_h: str, label_a: str):
    """Pick the side with best odds value vs our probability."""
    o_h, o_a = odds
    if not o_h or not o_a:
        return "", "Low", 0

    implied_h = 1.0 / o_h
    implied_a = 1.0 / o_a
    value_h = (our_prob - implied_h) / implied_h if implied_h > 0 else 0
    value_a = ((1 - our_prob) - implied_a) / implied_a if implied_a > 0 else 0

    if value_h > value_a and value_h > 0.05:
        return label_h, _value_to_conf(value_h, o_h), value_h
    elif value_a > value_h and value_a > 0.05:
        return label_a, _value_to_conf(value_a, o_a), value_a
    return "", "Low", 0


def _value_to_conf(value: float, odds: float) -> str:
    nc = CALIBRATED_THRESHOLDS["near_certain"]
    hi = CALIBRATED_THRESHOLDS["high"]
    mh = CALIBRATED_THRESHOLDS["medium_high"]
    if odds < 1.25 and value > nc:
        return "Near Certain"
    if odds < 1.50 or value > hi:
        return "High"
    if odds < 1.70 or value > mh:
        return "Medium-High"
    if value > 0.05:
        return "Medium"
    return "Low"


def conv_label(score: int) -> str:
    """Convert 0-100 conviction score to confidence label."""
    if score >= 85:
        return "Near Certain"
    if score >= 70:
        return "High"
    if score >= 55:
        return "Medium-High"
    if score >= 40:
        return "Medium"
    return "Low"


def _load_ml_model():
    """Lazy-load the trained ML model (auto-trains if needed).

    Single-row inference on a handful of features does not benefit from
    joblib's per-call worker pools; models are saved with ``n_jobs=-1`` which
    spawns and tears down a pool on *every* ``predict_proba`` (~20 pools per
    match).  Forcing ``n_jobs=1`` on the inference estimators cuts per-match
    analysis time ~4-5x with byte-identical probabilities.
    """
    global _ML_MODEL
    if _ML_MODEL is None:
        try:
            from ml_model import MLPredictor
            _ML_MODEL = MLPredictor.load(auto_train=True)
            _force_inference_n_jobs_1(_ML_MODEL)
        except Exception as e:
            print(f"[ml] Failed to load ML model: {e}")
            _ML_MODEL = None
    return _ML_MODEL if _ML_MODEL and _ML_MODEL.is_trained else None


_INFERENCE_MODEL_ATTRS = (
    "rf_model_1x2", "gb_model_1x2", "xgb_model_1x2", "lgb_model_1x2",
    "cal_rf_1x2", "cal_gb_1x2", "cal_xgb_1x2", "cal_lgb_1x2",
    "rf_model_ou", "gb_model_ou", "xgb_model_ou", "lgb_model_ou",
    "cal_rf_ou", "cal_gb_ou", "cal_xgb_ou", "cal_lgb_ou",
    "rf_model_btts", "gb_model_btts", "xgb_model_btts", "lgb_model_btts",
    "cal_rf_btts", "cal_gb_btts", "cal_xgb_btts", "cal_lgb_btts",
    "lgb_model_ou15", "lgb_model_ou35", "cal_lgb_ou15", "cal_lgb_ou35",
)


def _force_inference_n_jobs_1(ml_model) -> None:
    """Set n_jobs=1 on every inference estimator (and calibrated inners).

    Parallelism only helps for large batches; for one-row inference it adds
    pool spawn/teardown overhead and nested joblib contention.  Numerical
    results are unchanged.  Best-effort: never raises.
    """
    def _one(obj):
        if obj is None:
            return
        try:
            obj.n_jobs = 1
        except Exception:
            pass
        try:
            obj.set_params(n_jobs=1)
        except Exception:
            pass
        # CalibratedClassifierCV: calibrated_classifiers_[i].estimator
        for c in (getattr(obj, "calibrated_classifiers_", None) or []):
            _one(getattr(c, "estimator", None))
        _one(getattr(obj, "estimator", None))

    for name in _INFERENCE_MODEL_ATTRS:
        _one(getattr(ml_model, name, None))


def _get_dynamic_weights(league_key: str, market: str = "1X2"):
    """Get dynamic ensemble weights from DB tracking (improvement 3)."""
    try:
        from database import get_dynamic_weights
        return get_dynamic_weights(league=league_key, market=market)
    except Exception:
        return None


# Recent-7d Forebet-lead weighting.  Conservative on purpose (house rules:
# ignore samples < MIN_SAMPLES; credibility-shrink; cap).  It can only RAISE
# the `forebet` weight, never lower it, and only when Forebet is measurably
# ahead in this exact competition over a sufficient recent sample.
# _rec_min() (minimum scored picks for recent form) loaded from
# data/prediction_config.json at runtime; default 25 (house floor).
_def_rec_min = 25
# _rec_k() (empirical-Bayes shrinkage constant) loaded from
# data/prediction_config.json at runtime; default 120.0.
_def_rec_k = 120.0
# _rec_boost() (max boost from forebet weight) loaded from
# data/prediction_config.json at runtime; default 0.50 (+50%).
_def_rec_boost = 0.50


def _apply_recent_forebet_lead(dynamic_weights, league_label: str,
                               market: str = "1X2", days: int = 7):
    """Boost `forebet` weight when Forebet's 7d pick beats ours in this league.

    Compares Forebet's own accuracy vs our accuracy for the SAME exact
    competition + market over the SAME window (`league_stats`).  A boost is
    applied only if BOTH series have n >= _rec_min() AND Forebet
    is ahead; it is shrunk by n/(n+K) and capped.  Everything else passes
    through unchanged; `ensemble_predict` re-normalises.  Never reduces the
    forebet weight here.  Returns a copy; input is not mutated.
    """
    if not dynamic_weights:
        return dynamic_weights   # no DB weights to adjust; leave market defaults
    base = dict(dynamic_weights)
    try:
        import league_stats
        window = int(days)
        model = league_stats.market_stat(league_label, market, days=window)
        forebet = league_stats.forebet_stat(league_label, market=market, days=window)
        n_model = model.get("n", 0)
        n_fb = forebet.get("n", 0)
        n = min(n_model, n_fb)
        if (n >= _rec_min() and forebet.get("measured")
                and model.get("measured")):
            lead = forebet.get("pct", 0.0) - model.get("pct", 0.0)
            if lead > 0:
                shrink = (n / (n + _rec_k())) * min(lead / 100.0, _rec_boost())
                boost = min(_rec_boost(), shrink)
                cur = base.get("forebet", 0.25)
                base["forebet"] = cur * (1.0 + boost)
                # ensemble_predict uses the measured profile as its base weight
                # and only honours this explicit evidence-gated boost.
                base["_forebet_boost_factor"] = 1.0 + boost
    except Exception:
        pass
    return base or None


def _load_calibration_biases():
    """Lazy-load bias corrections from calibration_learner."""
    global _BIAS_CORRECTIONS_LOADED
    if not _BIAS_CORRECTIONS_LOADED:
        _BIAS_CORRECTIONS_LOADED = True
    return _BIAS_CORRECTIONS_LOADED


def _apply_bias_corrections(league_key: str, p_home: float, p_draw: float, p_away: float,
                             p_over: float, p_under: float) -> tuple:
    """Apply learned bias corrections to probabilities for a league."""
    try:
        from calibration_learner import apply_all_bias_corrections, MIN_BIAS_SAMPLES
        probs_1x2 = {"Home win": p_home, "Draw": p_draw, "Away win": p_away}
        probs_ou = {"Over": p_over, "Under": p_under}
        corrected_1x2, corrected_ou = apply_all_bias_corrections(
            league_key, probs_1x2, probs_ou, min_samples=MIN_BIAS_SAMPLES
        )
        return (
            corrected_1x2["Home win"],
            corrected_1x2["Draw"],
            corrected_1x2["Away win"],
            corrected_ou["Over"],
            corrected_ou["Under"],
        )
    except Exception:
        return p_home, p_draw, p_away, p_over, p_under


def _outcome_calibrate_1x2(p_home: float, p_draw: float, p_away: float) -> tuple:
    """Per-outcome isotonic calibration for 1X2 (Home/Draw/Away each own map),
    renormalised. Falls back to raw when maps are missing."""
    try:
        from calibration_learner import apply_outcome_calibration
        cal = apply_outcome_calibration(
            "1X2", {"Home win": p_home, "Draw": p_draw, "Away win": p_away})
        return cal["Home win"], cal["Draw"], cal["Away win"]
    except Exception:
        return p_home, p_draw, p_away


def _outcome_calibrate_ou_line(thresh: float, p_over: float):
    """Per-line Over isotonic calibration (Under is the complement).
    Returns calibrated P(Over), or None when no map exists for the line."""
    try:
        from calibration_learner import apply_outcome_calibration
        cal = apply_outcome_calibration("O/U", {f"Over {thresh}": p_over, f"Under {thresh}": 1.0 - p_over})
        return cal.get(f"Over {thresh}")
    except Exception:
        return None


def _maybe_auto_calibrate():
    """Run automated learning on startup:
    1. Scrape results for past unreviewed matches
    2. Analyze calibration bias
    3. Retrain ML model if enough new data accumulated
    This enables continuous learning without manual intervention.
    """
    try:
        try:
            from auto_learn import step_scrape_results, step_calibrate
        except ImportError:
            from scripts.auto_learn import step_scrape_results, step_calibrate
        from database import get_calibration_data_for_retraining
        stats = get_calibration_data_for_retraining()

        # Step 1: Scrape results for past predictions
        scrape = step_scrape_results(days_back=14, delay=0.3, max_matches=200)
        if scrape["updated"] > 0:
            print(f"[auto-learn] Updated {scrape['updated']} match results from Forebet")

        # Step 2: Analyze calibration if enough entries
        if stats["total_calibration_entries"] >= 50:
            step_calibrate()
    except Exception:
        pass


# ─────────────────────────────────────────────
# Transitive Common-Opponent Analysis
# ─────────────────────────────────────────────

def _team_names_match(a: str, b: str) -> bool:
    """Fuzzy team name matching via substring."""
    if not a or not b:
        return False
    al, bl = a.lower().strip(), b.lower().strip()
    return al in bl or bl in al


def _recency_weight(date_str: str, decay_days: float = 30) -> float:
    """Weight recent results higher (exponential decay)."""
    if not date_str:
        return 0.5
    try:
        dt = datetime.strptime(date_str, "%d/%m/%Y")
        days_ago = (datetime.now() - dt).days
        return max(0.2, min(1.0, 1.0 - days_ago / decay_days))
    except (ValueError, TypeError):
        return 0.5


def _venue_h2h_prior(data: dict, exp_h: float, exp_a: float, ml_signal_weights=None):
    """Venue-specific pairwise ("bogey team") H2H prior blended into exp goals.

    The last-H2H persistence handles a single recent meeting; this generalises
    it to the full pair record broken out by venue.  A team that owns the
    fixture at THIS venue (≥3 meetings at home, win share >0.66) gets a small
    expected-goal shift — enough to flip coin-flips toward the historical
    owner, never enough to override a strong model read.

    Returns (exp_h, exp_a, reason|None).
    """
    h2h = data.get("h2h_details") or []
    if not h2h and data.get("h2h_matches"):
        return exp_h, exp_a, None
    home_team = (data.get("home_team") or "").strip()
    if not home_team:
        return exp_h, exp_a, None

    at_home = [d for d in h2h if d.get("venue") == "home"]
    if len(at_home) < 3:
        return exp_h, exp_a, None

    n = len(at_home)
    wins = sum(1 for d in at_home if d.get("result") == "W")
    draws = sum(1 for d in at_home if d.get("result") == "D")
    losses = n - wins - draws
    win_share = (wins + 0.5 * draws) / n if n else 0.0

    # A ~10% overall shift for decisive ownership, capped at 0.15 goals/side,
    # scaled down by how small the sample is.
    edge = abs(win_share - 0.5)
    if edge < 0.16:  # 0.66+ win share threshold ≈ bogey territory
        return exp_h, exp_a, None
    strength = min(1.0, n / 6.0)
    _w = ml_signal_weights.get("h2h", 1.0) if ml_signal_weights else 1.0
    shift = min(0.15, (edge - 0.16) * 0.55 * strength * _w)
    if shift < 0.03:
        return exp_h, exp_a, None

    if win_share > 0.5:
        exp_h = min(exp_h + shift, 3.4)
        exp_a = max(exp_a - shift * 0.3, 0.05)
        owner, opp = home_team, (data.get("away_team") or "?".strip())
        reason = (f"[H2H-VENUE] {owner} own this fixture at home "
                  f"({wins}W-{draws}D-{losses}L in last {n} home meetings, "
                  f"share {win_share:.0%}) — +{shift:.2f} exp goals")
    else:
        exp_a = min(exp_a + shift, 3.4)
        exp_h = max(exp_h - shift * 0.3, 0.05)
        owner, opp = (data.get("away_team") or "?".strip()), home_team
        reason = (f"[H2H-VENUE] {owner} own this fixture at {home_team}'s ground "
                  f"({losses}L-{draws}D-{wins}W in last {n} home meetings, "
                  f"share {win_share:.0%}) — +{shift:.2f} away exp goals")
    return exp_h, exp_a, reason


def _injury_goal_adjustment(data: dict, exp_h: float, exp_a: float) -> tuple:
    """Role-weighted injury adjustment: shrink scoring power, inflate conceding.

    Striker/key/keeper absences hit expected goals harder than squad rotation:
    F 1.5x, K/defender 1.2x, key players 2x, midfielder 1x, per absence.  Small
    per-position fractional deltas keep the cap tight (0.30 goals/side).
    """
    def _impact(prefix):
        total = data.get(f"{prefix}_injured_total", 0) or 0
        if not total:
            return 0.0
        fwd = data.get(f"{prefix}_forwards_out", 0) or 0
        mid = data.get(f"{prefix}_midfielders_out", 0) or 0
        dfn = data.get(f"{prefix}_defenders_out", 0) or 0
        gkp = data.get(f"{prefix}_keepers_out", 0) or 0
        key = data.get(f"{prefix}_key_players_out", 0) or 0
        return (
            fwd * 0.045
            + mid * 0.030
            + dfn * 0.036
            + gkp * 0.040
            + key * 0.015
        )

    home_miss = _impact("home")   # hurts home scoring
    away_miss = _impact("away")   # hurts away scoring
    # Defensive absences also raise what the OPPONENT scores (approximated by
    # half the missing side's own impact, biased by defenders/keepers).
    def _defensive_hit(prefix):
        dfn = data.get(f"{prefix}_defenders_out", 0) or 0
        gkp = data.get(f"{prefix}_keepers_out", 0) or 0
        return (dfn + gkp) * 0.030

    home_d = _defensive_hit("home")   # home concedes more
    away_d = _defensive_hit("away")   # away concedes more

    adj_h = min(0.30, max(0.0, home_miss / 3.0 + away_d / 2.0))
    adj_a = min(0.30, max(0.0, away_miss / 3.0 + home_d / 2.0))
    if adj_h + adj_a < 0.03:
        return exp_h, exp_a, None
    exp_h = max(0.15, exp_h - adj_h + away_d / 2.0 * 0.4)
    exp_a = max(0.15, exp_a - adj_a + home_d / 2.0 * 0.4)
    reason = (f"[INJURY] {data.get('home_team','?')} missing "
              f"{data.get('home_injured_total',0)} ({data.get('home_forwards_out',0)}F/"
              f"{data.get('home_midfielders_out',0)}M/{data.get('home_defenders_out',0)}D/"
              f"{data.get('home_keepers_out',0)}K) vs {data.get('away_team','?')} missing "
              f"{data.get('away_injured_total',0)} ({data.get('away_forwards_out',0)}F/"
              f"{data.get('away_midfielders_out',0)}M/{data.get('away_defenders_out',0)}D/"
              f"{data.get('away_keepers_out',0)}K)")
    return exp_h, exp_a, reason


def _modal_scoreline_draw_boost(exp_h: float, exp_a: float, p_draw: float) -> float:
    """Boost the draw when the modal scoreline IS a draw (0-0 / 1-1)."""
    if exp_h <= 0.05 or exp_a <= 0.05:
        return p_draw
    from math import exp as _exp
    phi_h = _exp(-exp_h)
    phi_a = _exp(-exp_a)
    p00 = phi_h * phi_a
    p11 = (exp_h * phi_h) * (exp_a * phi_a)
    p_draw_mass = p00 + p11
    total = exp_h + exp_a
    neutral = abs(exp_h - exp_a) <= 0.25  # tighter neutral
    low_scoring = total < 2.5  # tighter
    if not (neutral and low_scoring and p_draw_mass >= 0.20):  # higher threshold
        return p_draw
    boost = min(0.03, (p_draw_mass - 0.20) * 0.20)  # smaller boost
    new_d = min(0.48, p_draw + boost)
    return max(p_draw, new_d)


def _get_team_form_details(data: dict, side: str) -> list:
    """Get form match details for a side, preferring scraped data over DB.

    side: 'home' or 'away'
    Returns list of dicts with opponent, venue, gf, ga, result, date.
    """
    team_name = data.get(f"{side}_team", "")
    if not team_name:
        return []

    # Primary source: scraped form details from the Forebet page
    scraped = data.get(f"{side}_form_details")
    if scraped and len(scraped) >= 3:
        return scraped

    # Fallback: query the DB for actual historical results
    return _get_team_results_from_db(team_name, limit=30)


def _get_team_results_from_db(team_name: str, limit: int = 8) -> list:
    """Get recent match results for a team from the DB (history)."""
    from database import get_db
    try:
        conn = get_db()
        cur = conn.cursor()
        cur.execute("""
            SELECT home_team, away_team, actual_home_goals, actual_away_goals,
                   match_date
            FROM matches
            WHERE (home_team LIKE ? ESCAPE '\\' OR away_team LIKE ? ESCAPE '\\')
              AND actual_home_goals IS NOT NULL
              AND actual_away_goals IS NOT NULL
            ORDER BY id DESC
            LIMIT ?
        """, (f'%{team_name}%', f'%{team_name}%', limit))
        rows = cur.fetchall()
        conn.close()

        results = []
        seen = set()
        for row in rows:
            home = row["home_team"] or ""
            away = row["away_team"] or ""
            hg = row["actual_home_goals"]
            ag = row["actual_away_goals"]
            date = row["match_date"] or ""

            # Deduplicate by scoreline
            key = (home, away, hg, ag)
            if key in seen:
                continue
            seen.add(key)

            if team_name.lower() in home.lower():
                results.append({
                    "opponent": away,
                    "venue": "home", "gf": int(hg), "ga": int(ag),
                    "result": "W" if hg > ag else "D" if hg == ag else "L",
                    "date": date,
                })
            elif team_name.lower() in away.lower():
                results.append({
                    "opponent": home,
                    "venue": "away", "gf": int(ag), "ga": int(hg),
                    "result": "W" if ag > hg else "D" if ag == hg else "L",
                    "date": date,
                })
        return results[:limit]
    except Exception:
        return []


def _last_h2h_outcome(data: dict) -> dict | None:
    """Most recent head-to-head meeting outcome from the home team's perspective.

    Prefers scraped h2h_details (built oldest→newest, so last = most recent);
    falls back to the most recent actual meeting found in history.db.
    Returns None when no prior meeting is known.  Keys: result ("W"/"D"/"L"),
    score ("gf-ga" from home perspective), total_goals, date.
    """
    home_team = (data.get("home_team") or "").strip()
    away_team = (data.get("away_team") or "").strip()
    if not home_team or not away_team:
        return None

    details = data.get("h2h_details") or []
    if details:
        last = details[-1]
        res = last.get("result")
        if res in ("W", "D", "L"):
            gf = last.get("goals_for", 0)
            ga = last.get("goals_against", 0)
            return {
                "result": res,
                "score": f"{gf}-{ga}",
                "total_goals": int(last.get("total_goals") or (gf + ga)),
                "date": last.get("date") or "",
            }

    from database import get_db
    try:
        conn = get_db()
        cur = conn.cursor()
        cur.execute("""
            SELECT home_team, away_team, actual_home_goals, actual_away_goals, match_date
            FROM matches
            WHERE actual_home_goals IS NOT NULL AND actual_away_goals IS NOT NULL
              AND ((home_team = ? AND away_team = ?) OR (home_team = ? AND away_team = ?))
            ORDER BY id DESC
            LIMIT 1
        """, (home_team, away_team, away_team, home_team))
        row = cur.fetchone()
        conn.close()
        if row:
            hg, ag = int(row["actual_home_goals"]), int(row["actual_away_goals"])
            if row["home_team"] == home_team:
                res = "W" if hg > ag else "D" if hg == ag else "L"
                score = f"{hg}-{ag}"
            else:
                res = "W" if ag > hg else "D" if ag == hg else "L"
                score = f"{ag}-{hg}"
            return {"result": res, "score": score, "date": row["match_date"] or "",
                    "total_goals": hg + ag}
    except Exception:
        pass
    return None


def _transitive_common_opponent_analysis(data: dict) -> dict:
    """
    Transitive common-opponent analysis.

    Core insight:
      If Team A (home) lost at home to X, but Team B (away) beat X,
      then B has a transitive edge over A — "what X did to A, B did to X."

    Also checks the reverse (away team's away losses → home team beat that opponent)
    and pure common-opponent performance comparison.

    Returns:
      {"signal": float, "confidence": str, "reasoning": list, "prediction": str|None}
      signal > 0  → favors away team; signal < 0 → favors home team
    """
    home_team = data.get("home_team", "")
    away_team = data.get("away_team", "")
    if not home_team or not away_team:
        return {"signal": 0.0, "confidence": "Low", "reasoning": [], "prediction": None}

    home_form = _get_team_form_details(data, "home")
    away_form = _get_team_form_details(data, "away")

    if not home_form or not away_form:
        return {"signal": 0.0, "confidence": "Low", "reasoning": [], "prediction": None}

    reasoning = []
    signal = 0.0
    signals_found = 0

    # -- Signal 1: Home team's home losses → away team beat that opponent --
    home_home_losses = [m for m in home_form if m["venue"] == "home" and m["result"] == "L"]

    for hl in home_home_losses:
        opponent = hl["opponent"]
        if not opponent:
            continue
        for aw in away_form:
            if aw["result"] == "W" and _team_names_match(aw["opponent"], opponent):
                margin = (hl["ga"] - hl["gf"]) + (aw["gf"] - aw["ga"])
                recency = (_recency_weight(hl["date"]) + _recency_weight(aw["date"])) / 2
                venue_bonus = 1.2 if aw["venue"] == "away" else 1.0
                strength = (0.30 + 0.08 * min(margin, 3)) * recency * venue_bonus
                signal += strength
                signals_found += 1
                reasoning.append(
                    f"[TRANS] {home_team} lost {hl['gf']}-{hl['ga']} at home to {opponent}, "
                    f"but {away_team} beat them {aw['gf']}-{aw['ga']} ({aw['venue']})"
                )
                break

    # -- Signal 2: Away team's away losses → home team beat that opponent --
    away_away_losses = [m for m in away_form if m["venue"] == "away" and m["result"] == "L"]

    for al in away_away_losses:
        opponent = al["opponent"]
        if not opponent:
            continue
        for hw in home_form:
            if hw["result"] == "W" and _team_names_match(hw["opponent"], opponent):
                margin = (al["ga"] - al["gf"]) + (hw["gf"] - hw["ga"])
                recency = (_recency_weight(al["date"]) + _recency_weight(hw["date"])) / 2
                venue_bonus = 1.2 if hw["venue"] == "home" else 1.0
                strength = -(0.30 + 0.08 * min(margin, 3)) * recency * venue_bonus
                signal += strength
                signals_found += 1
                reasoning.append(
                    f"[TRANS-R] {away_team} lost {al['gf']}-{al['ga']} away to {opponent}, "
                    f"but {home_team} beat them {hw['gf']}-{hw['ga']} ({hw['venue']})"
                )
                break

    # -- Signal 3: Pure common-opponent performance comparison --
    home_opp_map = {}
    for m in home_form:
        opp = m["opponent"]
        if opp not in home_opp_map:
            home_opp_map[opp] = []
        home_opp_map[opp].append(m)

    away_opp_map = {}
    for m in away_form:
        opp = m["opponent"]
        if opp not in away_opp_map:
            away_opp_map[opp] = []
        away_opp_map[opp].append(m)

    home_opp_set = set(home_opp_map.keys())
    away_opp_set = set(away_opp_map.keys())
    common_opps = home_opp_set & away_opp_set

    for opp in common_opps:
        h_results = home_opp_map[opp]
        a_results = away_opp_map[opp]

        h_score = sum(m["gf"] - m["ga"] for m in h_results)
        a_score = sum(m["gf"] - m["ga"] for m in a_results)

        diff = a_score - h_score
        if abs(diff) < 1:
            continue

        capped = max(-3, min(3, diff))
        sig = 0.08 * capped
        signal += sig
        signals_found += 1

        if diff > 0:
            reasoning.append(
                f"[TRANS-C] {away_team} (GD {a_score:+d}) outperforms {home_team} (GD {h_score:+d}) vs {opp}"
            )
        else:
            reasoning.append(
                f"[TRANS-C] {home_team} (GD {h_score:+d}) outperforms {away_team} (GD {a_score:+d}) vs {opp}"
            )

    # -- Signal 4: League position advantage (when contradicting form) --
    hp = data.get("home_pos")
    ap = data.get("away_pos")
    if hp is not None and ap is not None:
        pos_gap = hp - ap  # positive → away is higher ranked
        if abs(pos_gap) >= 3:
            capped = max(-5, min(5, pos_gap))
            pos_sig = capped * 0.03
            signal += pos_sig
            signals_found += 1
            if pos_gap > 0:
                reasoning.append(
                    f"[TRANS-P] {away_team} (#{ap}) {abs(pos_gap)} positions above {home_team} (#{hp}) — standing advantage"
                )
            else:
                reasoning.append(
                    f"[TRANS-P] {home_team} (#{hp}) {abs(pos_gap)} positions above {away_team} (#{ap}) — standing advantage"
                )

    abs_sig = abs(signal)
    if abs_sig >= 1.0:
        confidence = "High"
    elif abs_sig >= 0.55:
        confidence = "Medium-High"
    elif abs_sig >= 0.25:
        confidence = "Medium"
    else:
        confidence = "Low"

    # -- Draw signal 1: weak/no clear edge from common opponents --
    draw_signal = 0.0
    if signals_found > 0 and abs_sig < 0.25:
        draw_signal = 0.12
        reasoning.append(
            f"[TRANS-D] Common opponents show no clear edge ({abs_sig:.2f}) — evenly matched"
        )

    # -- Draw signal 2: H2H draw rate --
    h2h_m = data.get("h2h_matches", 0) or 0
    h2h_d = data.get("h2h_draws", 0) or 0
    h2h_draw_rate = h2h_d / h2h_m if h2h_m >= 5 else 0.0
    if h2h_draw_rate >= 0.35:
        draw_signal = max(draw_signal, h2h_draw_rate * 0.15)
        if signals_found == 0:
            reasoning.append(
                f"[TRANS-D] No common opponents found — H2H draw rate {h2h_draw_rate:.0%} ({h2h_d}/{h2h_m} matches)"
            )
        else:
            reasoning.append(
                f"[TRANS-D] H2H draw rate {h2h_draw_rate:.0%} ({h2h_d}/{h2h_m} matches)"
            )

    if signal > 0:
        prediction = "Away win"
    else:
        prediction = "Home win"

    return {
        "signal": signal,
        "confidence": confidence,
        "reasoning": reasoning,
        "prediction": prediction,
        "draw_signal": draw_signal,
    }


def _common_opponent_scoring_analysis(data: dict) -> dict:
    """Analyze scoring consistency and defensive vulnerability against common opponents.

    Key insights from Forebet analysis:
    1. Scoring consistency: Did each team score against shared opponents?
    2. Defensive vulnerability: How many goals conceded against common opponents?
    3. BTTS rate: Did both teams score in common opponent matches?
    4. O/U rate: Did matches against common opponents go over 2.5 goals?

    Returns dict with:
    - home_scoring_rate: float (0-1) - % of common opponent matches where home team scored
    - away_scoring_rate: float (0-1) - % of common opponent matches where away team scored
    - home_defense_vulnerability: float - avg goals conceded per match vs common opponents
    - away_defense_vulnerability: float - avg goals conceded per match vs common opponents
    - btts_rate: float (0-1) - % of common opponent matches where both teams scored
    - over25_rate: float (0-1) - % of common opponent matches with >2.5 goals
    - home_scoring_consistency: str - "High"/"Medium"/"Low"
    - away_scoring_consistency: str - "High"/"Medium"/"Low"
    - reasoning: list - human-readable insights
    """
    home_team = data.get("home_team", "")
    away_team = data.get("away_team", "")

    home_form = _get_team_form_details(data, "home")
    away_form = _get_team_form_details(data, "away")

    result = {
        "home_scoring_rate": 0.0,
        "away_scoring_rate": 0.0,
        "home_defense_vulnerability": 0.0,
        "away_defense_vulnerability": 0.0,
        "btts_rate": 0.0,
        "over25_rate": 0.0,
        "home_scoring_consistency": "Unknown",
        "away_scoring_consistency": "Unknown",
        "reasoning": [],
        "home_team": home_team,
        "away_team": away_team,
    }

    if not home_form or not away_form:
        return result

    # Build opponent maps
    home_opp_map = {}
    for m in home_form:
        opp = m["opponent"]
        if opp not in home_opp_map:
            home_opp_map[opp] = []
        home_opp_map[opp].append(m)

    away_opp_map = {}
    for m in away_form:
        opp = m["opponent"]
        if opp not in away_opp_map:
            away_opp_map[opp] = []
        away_opp_map[opp].append(m)

    common_opps = set(home_opp_map.keys()) & set(away_opp_map.keys())

    if not common_opps:
        return result

    # Analyze scoring against common opponents
    home_scored_count = 0
    home_conceded_total = 0
    away_scored_count = 0
    away_conceded_total = 0
    btts_count = 0
    over25_count = 0
    total_matches = 0

    for opp in common_opps:
        h_matches = home_opp_map[opp]
        a_matches = away_opp_map[opp]

        # Use most recent match against each common opponent
        h_match = max(h_matches, key=lambda m: m.get("date", ""))
        a_match = max(a_matches, key=lambda m: m.get("date", ""))

        h_gf = h_match.get("gf", 0)
        h_ga = h_match.get("ga", 0)
        a_gf = a_match.get("gf", 0)
        a_ga = a_match.get("ga", 0)

        # Scoring consistency
        if h_gf > 0:
            home_scored_count += 1
        if a_gf > 0:
            away_scored_count += 1

        # Defensive vulnerability
        home_conceded_total += h_ga
        away_conceded_total += a_ga

        # BTTS check (did both teams score in their respective matches?)
        if h_gf > 0 and a_gf > 0:
            btts_count += 1

        # O/U check (combined goals from both matches)
        total_goals = h_gf + h_ga + a_gf + a_ga
        if total_goals > 2.5:
            over25_count += 1

        total_matches += 1

    if total_matches == 0:
        return result

    # Calculate rates
    result["home_scoring_rate"] = home_scored_count / total_matches
    result["away_scoring_rate"] = away_scored_count / total_matches
    result["home_defense_vulnerability"] = home_conceded_total / total_matches
    result["away_defense_vulnerability"] = away_conceded_total / total_matches
    result["btts_rate"] = btts_count / total_matches
    result["over25_rate"] = over25_count / total_matches

    # Consistency labels
    result["home_scoring_consistency"] = (
        "High" if result["home_scoring_rate"] >= 0.8 else
        "Medium" if result["home_scoring_rate"] >= 0.5 else
        "Low"
    )
    result["away_scoring_consistency"] = (
        "High" if result["away_scoring_rate"] >= 0.8 else
        "Medium" if result["away_scoring_rate"] >= 0.5 else
        "Low"
    )

    # Generate reasoning
    result["reasoning"].append(
        f"[SCORING] vs {len(common_opps)} common opponents: "
        f"{home_team} scored in {home_scored_count}/{total_matches} ({result['home_scoring_rate']:.0%}), "
        f"{away_team} scored in {away_scored_count}/{total_matches} ({result['away_scoring_rate']:.0%})"
    )

    if result["home_defense_vulnerability"] > 1.5 or result["away_defense_vulnerability"] > 1.5:
        result["reasoning"].append(
            f"[DEFENSE] Vulnerable defenses: {home_team} concedes {result['home_defense_vulnerability']:.1f}/game, "
            f"{away_team} concedes {result['away_defense_vulnerability']:.1f}/game vs common opponents"
        )

    if result["btts_rate"] >= 0.7:
        result["reasoning"].append(
            f"[BTTS] High BTTS rate ({result['btts_rate']:.0%}) against common opponents — both teams score consistently"
        )

    if result["over25_rate"] >= 0.7:
        result["reasoning"].append(
            f"[O/U] High O2.5 rate ({result['over25_rate']:.0%}) against common opponents — expect goals"
        )

    # Hidden strength detection: team that scores despite losing
    if result["home_scoring_rate"] >= 0.8 and data.get("home_form", "").count("L") >= 3:
        result["reasoning"].append(
            f"[HIDDEN] {home_team} scores consistently ({result['home_scoring_rate']:.0%}) despite poor record — dangerous underdog"
        )

    if result["away_scoring_rate"] >= 0.8 and data.get("away_form", "").count("L") >= 3:
        result["reasoning"].append(
            f"[HIDDEN] {away_team} scores consistently ({result['away_scoring_rate']:.0%}) despite poor record — dangerous underdog"
        )

    return result


def _common_opponent_strength(data: dict) -> dict:
    """Derive attack/defense strength multipliers from head-to-head form vs the
    SAME opponents (the fairest available strength comparison).

    For each common opponent O, we have:
      H scored gf_H vs O, conceded ga_H vs O   (home team's view)
      A scored gf_A vs O, conceded ga_A vs O   (away team's view)
    Per-game goal difference vs O:  gd_H = gf_H - ga_H,  gd_A = gf_A - ga_A.
    If gd_H > gd_A, the home team is relatively stronger (it out-scored/out-defended
    the same opposition), so we nudge exp_h up and exp_a down proportionally — and
    vice-versa. This makes expected goals reflect "scores X against THIS opponent"
    rather than just adding two independent season rates together.

    Returns {"h_mult": float, "a_mult": float, "reason": str|None}.
    """
    home_form = _get_team_form_details(data, "home")
    away_form = _get_team_form_details(data, "away")
    if not home_form or not away_form:
        return {"h_mult": 1.0, "a_mult": 1.0, "reason": None}

    home_opp = {}
    for m in home_form:
        if m.get("opponent"):
            home_opp.setdefault(m["opponent"], []).append(m)
    away_opp = {}
    for m in away_form:
        if m.get("opponent"):
            away_opp.setdefault(m["opponent"], []).append(m)

    common = set(home_opp) & set(away_opp)
    if not common:
        return {"h_mult": 1.0, "a_mult": 1.0, "reason": None}

    h_gd = 0.0
    a_gd = 0.0
    n = 0
    for opp in common:
        h_g = sum(m["gf"] - m["ga"] for m in home_opp[opp])
        a_g = sum(m["gf"] - m["ga"] for m in away_opp[opp])
        h_gd += h_g
        a_gd += a_g
        n += 1

    if n == 0:
        return {"h_mult": 1.0, "a_mult": 1.0, "reason": None}

    # Average per-common-opponent goal difference gap (home relative to away)
    gap = (h_gd - a_gd) / n  # positive → home stronger
    # Gentle scaling: each 1.0 GD gap → ±10% on the relevant rate (clamped)
    scale = max(-0.30, min(0.30, gap * 0.10))
    h_mult = 1.0 + scale
    a_mult = 1.0 - scale
    reason = (f"Common-opp strength: H GD {h_gd:+.1f}/{n} vs A GD {a_gd:+.1f}/{n} "
              f"→ H×{h_mult:.2f} A×{a_mult:.2f}")
    return {"h_mult": h_mult, "a_mult": a_mult, "reason": reason}


def compute_ml_odds(data: dict) -> dict:
    """Compute independent ML odds from match data without using Forebet odds.
    
    Returns:
        dict with ml_1x2_odds, ml_ou_odds, ml_btts_odds, ml_dc_odds
        and underlying probabilities
    """
    ml_model = _load_ml_model()
    if not ml_model:
        return {}
    
    # Get ML predictions from the model
    ml_pred = ml_model.predict_from_row(data)
    
    # Extract probabilities
    ml_prob_home = ml_pred.get("ml_prob_home", 0.33)
    ml_prob_draw = ml_pred.get("ml_prob_draw", 0.33)
    ml_prob_away = ml_pred.get("ml_prob_away", 0.33)
    ml_prob_over = ml_pred.get("ml_prob_over", 0.5)
    ml_prob_under = ml_pred.get("ml_prob_under", 0.5)
    
    # Compute decimal odds (fair odds, no margin)
    def prob_to_odds(prob, min_prob=0.01):
        """Convert probability to decimal odds."""
        prob = max(prob, min_prob)
        return round(1 / prob, 2)
    
    # 1X2 odds
    ml_1x2_odds = {
        "home": prob_to_odds(ml_prob_home),
        "draw": prob_to_odds(ml_prob_draw),
        "away": prob_to_odds(ml_prob_away)
    }
    
    # O/U odds
    ml_ou_odds = {
        "over": prob_to_odds(ml_prob_over),
        "under": prob_to_odds(ml_prob_under)
    }
    
    # BTTS estimate (using form and scoring data)
    home_scored = data.get("home_scored_pct", 50) or 50
    away_scored = data.get("away_scored_pct", 50) or 50
    home_conceded = data.get("home_conceded_pct", 50) or 50
    away_conceded = data.get("away_conceded_pct", 50) or 50
    
    # Simple BTTS model: scoring-rate product blended with Forebet's
    # match-level BTTS forecast (primary signal) when available.
    fb_match_btts = data.get("forebet_btts_yes_pct")
    raw_btts = (home_scored / 100 * away_scored / 100)
    if fb_match_btts is not None:
        ml_prob_btts_yes = max(0.15, min(0.85, raw_btts * 0.55 + (fb_match_btts / 100.0) * 0.45))
    else:
        ml_prob_btts_yes = max(0.15, min(0.85, raw_btts * 1.2))
    ml_prob_btts_no = 1 - ml_prob_btts_yes
    
    ml_btts_odds = {
        "yes": prob_to_odds(ml_prob_btts_yes),
        "no": prob_to_odds(ml_prob_btts_no)
    }
    
    # DC odds (Double Chance)
    ml_prob_1x = ml_prob_home + ml_prob_draw
    ml_prob_12 = ml_prob_home + ml_prob_away
    ml_prob_x2 = ml_prob_draw + ml_prob_away
    
    ml_dc_odds = {
        "1X": prob_to_odds(ml_prob_1x),
        "12": prob_to_odds(ml_prob_12),
        "X2": prob_to_odds(ml_prob_x2)
    }
    
    # DNB odds (Draw No Bet)
    ml_prob_dnb_home = ml_prob_home / (ml_prob_home + ml_prob_away) if (ml_prob_home + ml_prob_away) > 0 else 0.5
    ml_prob_dnb_away = ml_prob_away / (ml_prob_home + ml_prob_away) if (ml_prob_home + ml_prob_away) > 0 else 0.5
    
    ml_dnb_odds = {
        "home": prob_to_odds(ml_prob_dnb_home),
        "away": prob_to_odds(ml_prob_dnb_away)
    }
    
    return {
        "ml_1x2": {
            "probs": {"home": ml_prob_home, "draw": ml_prob_draw, "away": ml_prob_away},
            "odds": ml_1x2_odds
        },
        "ml_ou": {
            "probs": {"over": ml_prob_over, "under": ml_prob_under},
            "odds": ml_ou_odds
        },
        "ml_btts": {
            "probs": {"yes": ml_prob_btts_yes, "no": ml_prob_btts_no},
            "odds": ml_btts_odds
        },
        "ml_dc": {
            "probs": {"1X": ml_prob_1x, "12": ml_prob_12, "X2": ml_prob_x2},
            "odds": ml_dc_odds
        },
        "ml_dnb": {
            "probs": {"home": ml_prob_dnb_home, "away": ml_prob_dnb_away},
            "odds": ml_dnb_odds
        },
        "ml_prediction": ml_pred.get("ml_prediction"),
        "ml_ou_prediction": ml_pred.get("ml_ou_prediction")
    }


def analyze_ml_only(data: dict, main_btts_yes: float = None,
                    ml_pred: dict = None) -> dict:
    """Run a complete ML-only analysis pipeline with draw signal, form analysis,
    venue stats, and synthesis adjustments — independent of Forebet odds.

    main_btts_yes: the main model's blended BTTS-Yes probability, used to gate
    the ML model's BTTS Yes pick on two-model agreement (None = standalone).

    ml_pred: optional precomputed ``MLPredictor.predict_from_row(data)`` output.
    The caller (``analyze_from_data``) already obtains exactly this dict from
    ``ensemble_predict``; reusing it avoids a second full ML inference per match
    (the whole ``predict_from_row`` tree was previously run twice per match).
    When None it is computed here, so standalone calls are unchanged.

    Returns a dict structured identically to analyze_from_data() output.
    """
    reasoning = []
    ml_model = _load_ml_model()
    if not ml_model:
        return {}

    if ml_pred is None:
        ml_pred = ml_model.predict_from_row(data)
    ph = ml_pred.get("ml_prob_home", 0.33)
    pd = ml_pred.get("ml_prob_draw", 0.33)
    pa = ml_pred.get("ml_prob_away", 0.33)
    p_over = ml_pred.get("ml_prob_over", 0.5)
    p_under = ml_pred.get("ml_prob_under", 0.5)

    # ── Convert 1X2 probabilities to expected goals ──
    best_exp_h, best_exp_a = 1.5, 1.2
    best_err = 1e9
    for eh_i in range(5, 60):
        eh = eh_i / 10.0
        for ea_i in range(3, 50):
            ea = ea_i / 10.0
            p_h_test = prob_home_win(eh, ea)
            p_d_test = prob_draw(eh, ea)
            p_a_test = prob_away_win(eh, ea)
            err = abs(p_h_test - ph) + abs(p_a_test - pa) + abs(p_d_test - pd)
            if err < best_err:
                best_err = err
                best_exp_h, best_exp_a = eh, ea
    exp_h, exp_a = best_exp_h, best_exp_a

    # ── Blend with venue stats (same as estimate_goals) ──
    # Venue stats are small-sample (3-5 games) but ground the model in reality.
    venue_w = 0.25  # ML-only gets more venue weight since inversion can be wild
    hh_gf = data.get("home_home_avg_goals_for")
    hh_ga = data.get("home_home_avg_goals_against")
    aa_gf = data.get("away_away_avg_goals_for")
    aa_ga = data.get("away_away_avg_goals_against")
    if hh_gf is not None:
        exp_h = exp_h * (1 - venue_w) + hh_gf * venue_w
    if aa_gf is not None:
        exp_a = exp_a * (1 - venue_w) + aa_gf * venue_w
    if hh_ga is not None:
        exp_a = exp_a * (1 - venue_w) + hh_ga * venue_w
    if aa_ga is not None:
        exp_h = exp_h * (1 - venue_w) + aa_ga * venue_w

    # Shots-on-target xG proxy
    h_sot = data.get("home_shots_ontarget_pct")
    a_sot = data.get("away_shots_ontarget_pct")
    h_tsh = data.get("home_total_shots_pg")
    a_tsh = data.get("away_total_shots_pg")
    if h_sot and h_tsh:
        h_xg = h_tsh * (h_sot / 100.0) * 0.32
        exp_h = (exp_h + h_xg) / 2
    if a_sot and a_tsh:
        a_xg = a_tsh * (a_sot / 100.0) * 0.32
        exp_a = (exp_a + a_xg) / 2

    # No-goal / clean-sheet discount
    home_score_rate = (data.get("home_scored_pct") or 100) / 100.0
    away_score_rate = (data.get("away_scored_pct") or 100) / 100.0
    home_cs_rate = (data.get("home_clean_sheets_pct") or 0) / 100.0
    away_cs_rate = (data.get("away_clean_sheets_pct") or 0) / 100.0
    exp_h *= (1.0 - 0.5 * (1.0 - home_score_rate)) * (1.0 - 0.5 * away_cs_rate)
    exp_a *= (1.0 - 0.5 * (1.0 - away_score_rate)) * (1.0 - 0.5 * home_cs_rate)
    exp_h = max(exp_h, 0.1)
    exp_a = max(exp_a, 0.1)

    # ── Venue-seeded H2H pairwise prior (bogey-team ownership) ──
    _adj_fired = False
    _adj_reasons = []
    exp_h, exp_a, _vhh = _venue_h2h_prior(data, exp_h, exp_a)
    if _vhh:
        _adj_reasons.append(_vhh)
        _adj_fired = True

    # Re-derive 1X2 from the adjusted goals and blend gently with the ML probs;
    # without this the H2H signal could never move the primary pick.
    if _adj_fired:
        _ph2 = prob_home_win(exp_h, exp_a)
        _pd2 = prob_draw(exp_h, exp_a)
        _pa2 = max(0.0, 1.0 - _ph2 - _pd2)
        _blend = 0.30
        ph = ph * (1 - _blend) + _ph2 * _blend
        pd = pd * (1 - _blend) + _pd2 * _blend
        pa = pa * (1 - _blend) + _pa2 * _blend
        _t = ph + pd + pa
        ph, pd, pa = ph / _t, pd / _t, pa / _t

    exp_total = exp_h + exp_a

    # ── BTTS from scoring data (trained BTTS head when available) ──
    if ml_pred.get("ml_prob_btts_yes") is not None:
        p_btts_yes = ml_pred["ml_prob_btts_yes"]
    else:
        home_scored = (data.get("home_scored_pct", 50) or 50) / 100.0
        away_scored = (data.get("away_scored_pct", 50) or 50) / 100.0
        fb_match_btts = data.get("forebet_btts_yes_pct")
        if fb_match_btts is not None:
            p_btts_yes = min(0.85, max(0.15, home_scored * away_scored * 0.55 + (fb_match_btts / 100.0) * 0.45))
        else:
            p_btts_yes = min(0.85, max(0.15, home_scored * away_scored * 1.2))
    p_btts_no = 1 - p_btts_yes

    # DC / DNB from 1X2
    p_1x, p_x2, p_12 = ph + pd, pd + pa, ph + pa
    p_dnb_h = ph / (ph + pa) if (ph + pa) > 0 else 0.5
    p_dnb_a = pa / (ph + pa) if (ph + pa) > 0 else 0.5

    # ── Volatility ──
    league_key = detect_league(data.get("league", ""))
    profile = get_profile(league_key)
    vol = profile.get("volatility", 0.1)

    # Empirical per-league base rates (learned from history.db) — O/U
    # confidence is measured against the market's base rate, not 50%.
    base_rates = get_base_rates(data.get("league", ""))

    # ── Form analysis from string ──
    hf, af = data.get("home_form", ""), data.get("away_form", "")
    h_ppg = _ppg(hf) if hf else 1.0
    a_ppg = _ppg(af) if af else 1.0
    fsig = (a_ppg - h_ppg) / 3.0

    def _form_stats(form_str):
        """Parse form string into W/D/L counts and ppg."""
        w = sum(1 for c in form_str[:6] if c == "W")
        d = sum(1 for c in form_str[:6] if c == "D")
        l = sum(1 for c in form_str[:6] if c == "L")
        n = w + d + l
        ppg = (w * 3 + d) / n if n else 1.0
        return {"w": w, "d": d, "l": l, "n": n, "ppg": ppg}

    h_stats = _form_stats(hf)
    a_stats = _form_stats(af)

    # ── Form reasoning ──
    form_reasoning = []
    form_reasoning.extend(_adj_reasons)
    if hf:
        form_reasoning.append(
            f"H last 6: {h_stats['w']}W-{h_stats['d']}D-{h_stats['l']}L "
            f"({h_stats['ppg']:.1f} ppg)"
        )
    if af:
        form_reasoning.append(
            f"A last 6: {a_stats['w']}W-{a_stats['d']}D-{a_stats['l']}L "
            f"({a_stats['ppg']:.1f} ppg)"
        )

    # Venue-specific form from DB columns
    hh_gf = data.get("home_home_avg_goals_for")
    hh_ga = data.get("home_home_avg_goals_against")
    aa_gf = data.get("away_away_avg_goals_for")
    aa_ga = data.get("away_away_avg_goals_against")
    if hh_gf is not None:
        form_reasoning.append(f"H at home: {hh_gf:.1f}GF/{hh_ga:.1f}GA")
    if aa_gf is not None:
        form_reasoning.append(f"A away: {aa_gf:.1f}GF/{aa_ga:.1f}GA")

    # Trending (recent 3 vs older 3)
    if len(hf) >= 3:
        h_r3 = _form_stats(hf[:3])
        h_o3 = _form_stats(hf[3:6]) if len(hf) >= 6 else h_r3
        if h_r3["ppg"] - h_o3["ppg"] > 0.5:
            form_reasoning.append("H trending up (recent 3 better than older)")
        elif h_o3["ppg"] - h_r3["ppg"] > 0.5:
            form_reasoning.append("H trending down (recent 3 worse than older)")
    if len(af) >= 3:
        a_r3 = _form_stats(af[:3])
        a_o3 = _form_stats(af[3:6]) if len(af) >= 6 else a_r3
        if a_r3["ppg"] - a_o3["ppg"] > 0.5:
            form_reasoning.append("A trending up (recent 3 better than older)")
        elif a_o3["ppg"] - a_r3["ppg"] > 0.5:
            form_reasoning.append("A trending down (recent 3 worse than older)")

    # ── Draw tendency & draw signal factors ──
    _draw_factors = []
    h_d_count = sum(1 for c in hf[:6] if c == "D")
    a_d_count = sum(1 for c in af[:6] if c == "D")

    # Factor 1: Home team has ≥3 draws
    if h_d_count >= 3:
        _draw_factors.append(f"H:{h_d_count}D")

    # Factor 2: Away team has ≥3 draws
    if a_d_count >= 3:
        _draw_factors.append(f"A:{a_d_count}D")

    # Factor 3: Expected goals differential ≤ 0.3
    exp_diff = abs(exp_h - exp_a)
    if exp_diff <= 0.3 and exp_h + exp_a > 0:
        _draw_factors.append(f"expΔ{exp_diff:.1f}")

    # Factor 4: Form signal neutral (|signal| ≤ 0.15)
    if abs(fsig) <= 0.15:
        _draw_factors.append("form-neutral")

    # Factor 5: Venue low-scoring
    if hh_gf is not None and aa_gf is not None:
        if hh_gf <= 0.8 and aa_gf <= 0.8:
            _draw_factors.append("venue-low")

    # Factor 6: Home O15 rate < 50%
    h_ou15 = data.get("home_over15_pct")
    if h_ou15 is not None and h_ou15 < 50:
        _draw_factors.append(f"O15:{h_ou15}%")

    # Factor 7: Home BTTS rate < 40%
    btts_h = data.get("home_btts_yes_pct")
    if btts_h is not None and btts_h < 40:
        _draw_factors.append(f"BTTS:{btts_h}%")

    # Factor 8: Home CS rate > 30%
    cs_h = data.get("home_clean_sheets_pct")
    if cs_h is not None and cs_h > 30:
        _draw_factors.append(f"CS:{cs_h}%")

    # Factor 9: Home has ≥2D in venue-specific stats (from form string)
    if h_d_count >= 2 and a_d_count >= 1:
        _draw_factors.append("form-draws")

    # Draw tendency detection
    top_prob = max(ph, pd, pa)
    top_pick = "Home win" if ph == top_prob else ("Away win" if pa == top_prob else "Draw")
    margin = top_prob - pd if top_pick != "Draw" else 0
    _draw_tendency = False
    if top_pick != "Draw" and pd >= 0.28 and margin <= 0.12:
        _draw_tendency = True

    # Boost draw when multiple factors align
    p_draw_boosted = pd
    # Require stronger signal - >=4 factors, smaller boost to avoid false positives
    if len(_draw_factors) >= 4 and top_pick != "Draw":
        _draw_boost = min(len(_draw_factors) * 0.015, 0.045)
        p_draw_boosted = min(pd + _draw_boost, 0.52)
    # If 3 factors but already high draw prob, minimal boost only
    elif len(_draw_factors) == 3 and top_pick != "Draw" and pd >= 0.32:
        p_draw_boosted = min(pd + 0.02, 0.50)

    # Modal-scoreline draw boost: when the most likely result IS a drawn
    # scoreline (0-0/1-1 cluster, strength-neutral)
    _modal_boosted = _modal_scoreline_draw_boost(exp_h, exp_a, p_draw_boosted)
    # Only apply modal boost if we already have some draw signal
    if _modal_boosted > p_draw_boosted + 0.001 and len(_draw_factors) >= 3:
        p_draw_boosted = _modal_boosted
        reasoning.append(
            f"⚠ Modal scoreline is a draw ({prob_draw(exp_h, exp_a):.0%} 1X2 draw) — "
            f"draw boosted to {p_draw_boosted:.0%}"
        )

    # ── Build candidates ──
    candidates = []

    def add(market, pick, conf, reason, model_prob=None, odds=None):
        candidates.append({
            "market": market, "pick": pick, "confidence": conf,
            "rank": 0, "reason": reason, "model_prob": model_prob,
            "implied_prob": None, "value_ratio": None,
            "_always_show": True, "odds": odds,
        })

    def prob_to_odds(prob, min_p=0.01):
        return round(1 / max(prob, min_p), 2)

    # ── 1X2 with draw signal ──
    # ML-only 1X2 is historically unreliable (CV accuracy ~47-50%).
    # Cap at Medium-High: only the main (blended) ensemble gets Near Certain/High.
    _mkt_thresh = _MARKET_THRESHOLDS["1X2"]
    for name, prob in [("Home win", ph), ("Away win", pa)]:
        if prob >= _mkt_thresh["medium_high"]:
            conf = "Medium-High"  # Cap ML-only 1X2 at Medium-High (was Near Certain)
        elif prob >= _mkt_thresh["medium"]:
            conf = "Medium"
        else: conf = "Low"
        add("1X2", name, conf, f"ML model {prob:.0%}", model_prob=prob,
            odds=prob_to_odds(prob))

    # Draw with boosted probability when draw signal is present
    draw_conf = "Medium" if pd >= 0.32 else "Low"
    if len(_draw_factors) >= 4:
        if p_draw_boosted >= 0.40: draw_conf = "Medium-High"
        elif p_draw_boosted >= 0.34: draw_conf = "Medium"
    elif len(_draw_factors) == 3:
        if p_draw_boosted >= 0.42: draw_conf = "Medium-High"
        elif p_draw_boosted >= 0.36: draw_conf = "Medium"
    add("1X2", "Draw", draw_conf, f"ML model {pd:.0%} ({'+'.join(_draw_factors[:3]) if _draw_factors else 'no signal'})",
        model_prob=p_draw_boosted, odds=prob_to_odds(p_draw_boosted))

    # ── DNB ──
    # DNB is historically the weakest market (25.8% at Near Certain). Cap
    # ML-only DNB at Medium-High — never High/Near Certain.
    if vol < 0.25:
        if ph > pa + 0.08:
            if p_dnb_h >= 0.55: conf = "Medium-High"  # capped from High
            elif p_dnb_h >= 0.50: conf = "Medium"
            elif p_dnb_h >= 0.46: conf = "Medium"
            else: conf = "Low"
            add("DNB", "Home", conf, "derived from ML", model_prob=p_dnb_h,
                odds=prob_to_odds(p_dnb_h))
        elif pa > ph + 0.10:
            if p_dnb_a >= 0.58: conf = "Medium-High"  # capped from High
            elif p_dnb_a >= 0.52: conf = "Medium"
            elif p_dnb_a >= 0.48: conf = "Medium"
            else: conf = "Low"
            add("DNB", "Away", conf, "derived from ML", model_prob=p_dnb_a,
                odds=prob_to_odds(p_dnb_a))

    # ── DC ──
    dc_thresh = 0.72
    if p_1x > dc_thresh:
        if p_1x > 0.92:
            dc_conf = "Near Certain"
        elif p_1x > 0.86:
            dc_conf = "High"
        elif p_1x > 0.82:
            dc_conf = "Medium-High"
        else:
            dc_conf = "Medium"
        add("DC", "1X", dc_conf, "derived from ML",
            model_prob=p_1x, odds=prob_to_odds(p_1x))
    if p_x2 > dc_thresh:
        if p_x2 > 0.92:
            dc_conf = "Near Certain"
        elif p_x2 > 0.86:
            dc_conf = "High"
        elif p_x2 > 0.82:
            dc_conf = "Medium-High"
        else:
            dc_conf = "Medium"
        add("DC", "X2", dc_conf, "derived from ML",
            model_prob=p_x2, odds=prob_to_odds(p_x2))
    if p_12 > 0.86 and pd < 0.22:
        if p_12 > 0.95:
            dc_conf = "Near Certain"
        elif p_12 > 0.90:
            dc_conf = "High"
        elif p_12 > 0.86:
            dc_conf = "Medium-High"
        else:
            dc_conf = "Medium"
        add("DC", "12", dc_conf, "derived from ML",
            model_prob=p_12, odds=prob_to_odds(p_12))

    # ── O/U multi-threshold ──
    _oe_h, _oe_a = _ou_exp(exp_h, exp_a)
    _poisson_u15 = 1.0 - prob_over(_oe_h, _oe_a, 1.5)
    _poisson_u35 = 1.0 - prob_over(_oe_h, _oe_a, 3.5)
    for thresh, label_u, label_o in [(1.5, "Under 1.5", "Over 1.5"),
                                       (2.5, "Under 2.5", "Over 2.5"),
                                       (3.5, "Under 3.5", "Over 3.5")]:
        if thresh == 2.5:
            p_o = p_over
            p_u = p_under
            # Enforce monotonicity: P(U1.5) <= P(U2.5) <= P(U3.5)
            # The ML ensemble probability for 2.5 may disagree with the
            # Poisson-derived probabilities for 1.5/3.5; clamp it to the
            # Poisson bounds to preserve mathematical consistency.
            p_u = max(_poisson_u15, min(_poisson_u35, p_u))
            p_o = 1.0 - p_u
        else:
            p_o = prob_over(_oe_h, _oe_a, thresh)
            p_u = 1.0 - p_o
        val_o, val_u = p_o - pick_base_rate(base_rates, "O/U", label_o), \
                       p_u - pick_base_rate(base_rates, "O/U", label_u)

        # Value-based direction: emit whichever side has positive edge vs the
        # league base rate. (The old `p_o > p_u` gate silently required the
        # Over side to pass 50%, which capped the model at Under 3.5 — Over 3.5
        # never appeared between its 31% base rate and 50%.)
        if val_o > 0:
            ou_pick, ou_val = label_o, val_o
        elif val_u > 0:
            ou_pick, ou_val = label_u, val_u
        else:
            continue

        if ou_val > 0.45: ou_conf = "Near Certain"
        elif ou_val > 0.35: ou_conf = "High"
        elif ou_val > 0.18: ou_conf = "Medium-High"
        elif ou_val > 0.10: ou_conf = "Medium"
        else: ou_conf = "Low"

        if vol >= 0.25 and ou_conf in ("Near Certain", "High"):
            ou_conf = "Medium-High"
        if thresh == 3.5 and "Under" in ou_pick and exp_total > 4.0:
            ou_conf = "Low"
        if thresh == 1.5:
            if ou_conf not in ("Near Certain", "High", "Medium-High"):
                ou_conf = "Medium-High"
            if exp_total < 2.0: ou_conf = "Low"
            elif exp_total < 2.5 and ou_conf == "Low":
                ou_conf = "Medium"

        _ou_mp = p_o if "Over" in ou_pick else p_u
        add("O/U", ou_pick, ou_conf, f"ML exp {exp_total:.1f}g model {_ou_mp:.0%}" + (" (ML direct)" if thresh == 2.5 else ""),
            model_prob=_ou_mp, odds=prob_to_odds(_ou_mp))

    # ── High O/U lines (4.5 / 5.5) — Over side only ──
    # 3.5 was the model's ceiling, so games expected to score 4+ had no market.
    # Under 4.5/5.5 add nothing over Under 3.5, so only the Over side is emitted.
    for thresh in (4.5, 5.5):
        _oe_h, _oe_a = _ou_exp(exp_h, exp_a)
        p_o_h = prob_over(_oe_h, _oe_a, thresh)
        val_o_h = p_o_h - pick_base_rate(base_rates, "O/U", f"Over {thresh}")
        if val_o_h <= 0:
            continue
        if val_o_h > 0.45: ou_conf_h = "Near Certain"
        elif val_o_h > 0.35: ou_conf_h = "High"
        elif val_o_h > 0.18: ou_conf_h = "Medium-High"
        elif val_o_h > 0.10: ou_conf_h = "Medium"
        else: ou_conf_h = "Low"
        if not _high_line_measured(f"Over {thresh}", ou_conf_h):
            continue
        add("O/U", f"Over {thresh}", ou_conf_h,
            f"ML exp {exp_total:.1f}g model {p_o_h:.0%}o",
            model_prob=p_o_h, odds=prob_to_odds(p_o_h))

    # ── BTTS ──
    # Emit BTTS Yes only where BOTH models agree (each >=52%). Standalone runs
    # (no main-model signal) keep the ML model's own signal.
    if p_btts_yes >= 0.52 and (main_btts_yes is None or main_btts_yes >= 0.52):
        btts_conf = "Medium-High" if p_btts_yes > 0.62 else "Medium"
        add("BTTS", "Yes", btts_conf, f"ML {p_btts_yes:.0%}", model_prob=p_btts_yes,
            odds=prob_to_odds(p_btts_yes))
    # BTTS No is historically -EV (backtest ~45% hit). Emit only on a strong
    # signal and cap at Medium so it stays a backup, never the primary.
    if p_btts_no >= 0.58:
        add("BTTS", "No", "Medium", f"ML {p_btts_no:.0%}", model_prob=p_btts_no,
            odds=prob_to_odds(p_btts_no))

    # ── Synthesis ──
    # League reliability factor ──
    _ld = _get_league_difficulty(data.get("league", ""))
    if _ld.get("grade") == "weak":
        reasoning.append(f"⚠ {_ld.get('reason', 'Below-base-rate competition')}")

    # ── Common-opponent strength ──
    _cos = _common_opponent_strength(data)
    if _cos["reason"]:
        reasoning.append(f"⚠ {_cos['reason']}")

    # ── Transitive common-opponent analysis ──
    _trans = _transitive_common_opponent_analysis(data)
    if _trans and _trans.get("reasoning"):
        for tr in _trans["reasoning"]:
            reasoning.append(tr)

    # Draw tendency warning
    if _draw_tendency:
        reasoning.append(f"⚠ Draw tendency: {pd:.0%} vs {top_pick} {top_prob:.0%} (margin {margin:.0%})")

    # Draw signal warning
    if len(_draw_factors) >= 3:
        reasoning.append(f"⚠ Draw signal ({len(_draw_factors)}f): {', '.join(_draw_factors)}")

    reasoning.append(f"── ML-Only Synthesis ──")

    # Build MatchContext for synthesis
    _synth_ctx = None
    try:
        from synthesis import MatchContext, synthesize, build_synthesis_rationale, context_from_pred
        _synth_ctx = context_from_pred(
            {"_poisson_probs": (ph, pd, pa), "_exp_goals": (exp_h, exp_a),
             "_volatility": vol, "_warnings": []},
            data, vol=vol, form_signal=fsig,
            draw_tendency=_draw_tendency, draw_factors=len(_draw_factors),
            top_pick=top_pick, margin=margin,
        )
        _synth_ctx.p_over25, _synth_ctx.p_under25 = p_over, 1.0 - p_over
        _synth_ctx.p_btts_yes, _synth_ctx.p_btts_no = p_btts_yes, 1.0 - p_btts_yes
        p_1x, p_x2, p_12 = ph + pd, pd + pa, ph + pa
        _synth_ctx.p_1x, _synth_ctx.p_x2, _synth_ctx.p_12 = p_1x, p_x2, p_12
        candidates = synthesize(_synth_ctx, candidates, ml_only=True)
        _synth_rationale = build_synthesis_rationale(_synth_ctx, candidates, candidates[0])
        reasoning.append(_synth_rationale)
        method_parts = ["ml-only"]
    except Exception as e:
        reasoning.append(f"(ML synthesis error: {e})")
        candidates.sort(key=lambda c: c.get("model_prob") or 0, reverse=True)
        _synth_rationale = None
        method_parts = ["ml-odds"]

    primary = candidates[0] if candidates else {"pick": "—", "market": "—", "confidence": "Low"}

    # BTTS No is historically -EV — never let it become the primary pick here either.
    if primary.get("market") == "BTTS" and primary.get("pick") == "No":
        fallback = next((c for c in candidates if c is not primary and not (c["market"] == "BTTS" and c["pick"] == "No")), None)
        if fallback:
            primary = fallback
        else:
            primary["confidence"] = "Low"

    primary = _demote_unmeasured_primary(primary, candidates, reasoning)

    # ── Picks summary ──
    picks_summary = []
    for c in candidates[:5]:
        star = "★" if c["confidence"] in ("Near Certain", "High") else "☆" if c["confidence"] == "Medium-High" else ""
        picks_summary.append(f"{star}{c['market']}: {c['pick']} ({c['confidence']})")

    # ── Synthform summary line (like the Forebet-based one) ──
    try:
        _top = candidates[0] if candidates else None
        _top_comp = _top.get("components", {}) if _top else {}
        _top_dv = _top.get("decision_value", 0) if _top else 0
        _top_pick = f"{_top['market']}: {_top['pick']}" if _top else "—"

        # Form direction and synthesis direction
        if fsig > 0.12:
            _form_dir, _form_strength = "away", f"+{fsig:.2f}"
        elif fsig < -0.12:
            _form_dir, _form_strength = "home", f"{fsig:.2f}"
        else:
            _form_dir, _form_strength = "balanced", "neutral"

        _syn_dir = "balanced"
        if _synth_ctx:
            if _synth_ctx.p_home > _synth_ctx.p_away + 0.10:
                _syn_dir = "home"
            elif _synth_ctx.p_away > _synth_ctx.p_home + 0.10:
                _syn_dir = "away"
            elif abs(_synth_ctx.p_home - _synth_ctx.p_away) <= 0.10:
                _syn_dir = "balanced"

        _synth_consensus = 0.0
        if _synth_ctx:
            _synth_consensus = _synth_ctx.form_signal

        _top_edge = None
        if _top and _top.get("model_prob"):
            implied = 1.0 / _top.get("odds", 2.0) if _top.get("odds") else 0.5
            if implied > 0:
                _top_edge = _top["model_prob"] - implied

        if _top_edge is not None and _top_edge > 0.02:
            _driver = f"model edge vs market +{_top_edge:.0%}"
        elif _top and _top.get("market") == "O/U":
            _driver = f"expected total {exp_total:.1f}g (model {_top_comp.get('prob', 0):.0%})"
        else:
            _driver = f"model probability {_top_comp.get('prob', 0):.0%}"

        if _form_dir == _syn_dir and _form_dir != "balanced":
            _lead = (f"Synthesis and recent form align on the {_form_dir} side "
                     f"({_form_strength} on form, consensus {_synth_consensus:+.2f}); ")
        elif _form_dir == "balanced":
            _lead = (f"Recent form is balanced, so the call rests on the holistic synthesis "
                     f"(consensus {_synth_consensus:+.2f}); ")
        elif _syn_dir == "balanced":
            _lead = (f"Synthesis is inconclusive, so recent form ({_form_dir}, {_form_strength}) "
                     f"decides; ")
        else:
            _lead = (f"Synthesis favours {_syn_dir} while recent form favours {_form_dir} "
                     f"— the split keeps conviction modest; ")

        _1x2_picks = [c for c in candidates if c["market"] == "1X2" and c["pick"] in ("Home win", "Away win")]
        _best_1x2 = _1x2_picks[0] if _1x2_picks else None
        if _best_1x2 and _top and _top["market"] != "1X2":
            _top_dv_val = _top.get("decision_value", 0)
            _1x2_dv_val = _best_1x2.get("decision_value", 0)
            _cov_diff = _top.get("coverage", 1) - _best_1x2.get("coverage", 1)
            if _cov_diff > 0:
                _driver += f" (O/U covers {_top.get('coverage', 1)} outcomes vs 1X2's 1)"
            elif _top_dv_val > _1x2_dv_val:
                _driver += f" (scored {_top_dv_val:.2f} vs {_best_1x2['pick']} {_1x2_dv_val:.2f})"

        _combo = (f"⟁SYNTHFORM⟁ {_form_dir} side ({_form_strength} form, "
                  f"{_synth_consensus:+.2f} consensus); settles on "
                  f"{_top_pick} ({_top['confidence']}, dv {_top_dv:.2f}).")

        _1x2_picks_all = [c for c in candidates if c["market"] == "1X2"]
        if _1x2_picks_all:
            _best_1x2_all = _1x2_picks_all[0]
            _1x2_prob = _best_1x2_all.get("model_prob")
            if _1x2_prob:
                _combo += f" 1X2: {_best_1x2_all['pick']} ({_1x2_prob:.0%})."

        reasoning.append("")
        reasoning.append(_combo)
    except Exception:
        pass

    # ── Form analysis section ──
    reasoning.append("")
    reasoning.append("── Form Analysis ──")
    reasoning.extend(form_reasoning)

    # ── Odds dict ──
    ml_odds_1x2 = {"home": prob_to_odds(ph), "draw": prob_to_odds(pd), "away": prob_to_odds(pa)}
    ml_odds_ou = {"over": prob_to_odds(p_over), "under": prob_to_odds(p_under)}
    ml_odds_btts = {"yes": prob_to_odds(p_btts_yes), "no": prob_to_odds(p_btts_no)}
    ml_odds_dc = {"1X": prob_to_odds(p_1x), "12": prob_to_odds(p_12), "X2": prob_to_odds(p_x2)}
    ml_odds_dnb = {"home": prob_to_odds(p_dnb_h), "away": prob_to_odds(p_dnb_a)}

    # ── Kelly Criterion for ML top pick ──
    ml_kelly = 0.0
    ml_top_prob = primary.get("model_prob")
    ml_top_odds = primary.get("odds")
    if ml_top_prob and ml_top_odds and ml_top_odds > 1.0:
        ml_implied = 1.0 / ml_top_odds
        ml_edge = ml_top_prob - ml_implied
        if ml_edge > 0:
            ml_kelly_f = ml_edge / (ml_top_odds - 1)
            ml_kelly = round(min(ml_kelly_f * 0.25, 0.05), 4)

    return {
        "pick": primary["pick"],
        "market": primary["market"],
        "confidence": primary["confidence"],
        "all_picks": candidates,
        "picks_summary": picks_summary,
        "reasoning": reasoning,
        "_exp_goals": (exp_h, exp_a),
        "_method": "+".join(method_parts),
        "_kelly_stake": ml_kelly,
        "_ml_odds": {
            "ml_1x2": {"probs": {"home": ph, "draw": pd, "away": pa}, "odds": ml_odds_1x2},
            "ml_ou": {"probs": {"over": p_over, "under": p_under}, "odds": ml_odds_ou},
            "ml_btts": {"probs": {"yes": p_btts_yes, "no": p_btts_no}, "odds": ml_odds_btts},
            "ml_dc": {"probs": {"1X": p_1x, "12": p_12, "X2": p_x2}, "odds": ml_odds_dc},
            "ml_dnb": {"probs": {"home": p_dnb_h, "away": p_dnb_a}, "odds": ml_odds_dnb},
            "ml_prediction": ml_pred.get("ml_prediction"),
            "ml_ou_prediction": ml_pred.get("ml_ou_prediction"),
        },
        "_synthesis_rationale": _synth_rationale if "_synth_rationale" in dir() else None,
        "_synthesis_ranked": [
            {"market": c["market"], "pick": c["pick"], "confidence": c["confidence"],
             "decision_value": c.get("decision_value"), "components": c.get("components")}
            for c in candidates[:6]
        ],
    }


def _get_ml_signal_weights(ml_model) -> dict:
    """Get ML-derived signal weights for FB model adjustments.

    Returns weights for how much each FB signal should be adjusted
    based on the ML model's learned feature importances.
    """
    try:
        from ml_model import get_feature_importance_weights
        return get_feature_importance_weights(ml_model)
    except Exception:
        return {}


# ── Derby detection ─────────────────────────────────────────────
# Known derby city/region patterns (lowercase). If both team names
# contain any matching pattern, the match is flagged as a derby.
_DERBY_REGIONS = [
    "newcastle", "sydney", "melbourne", "brisbane", "perth", "adelaide",
    "hobart", "canberra", "geelong", "gold coast", "sunshine coast",
    "wollongong", "central coast", "north shore", "western sydney",
    "eastern suburbs", "inner west", "northern beaches",
    "manchester", "liverpool", "london", "birmingham", "leeds", "sheffield",
    "glasgow", "edinburgh", "cardiff", "swansea", "bristol",
    "madrid", "barcelona", "seville", "valencia", "bilbao",
    "milan", "rome", "turin", "naples", "florence",
    "munich", "berlin", "dortmund", "hamburg", "frankfurt",
    "paris", "marseille", "lyon", "toulouse",
    "buenos aires", "sao paulo", "rio de janeiro", "bogota", "lima",
    "istanbul", "ankara", "izmir",
    "cairo", "alexandria", "cape town", "johannesburg",
    # Common local derivations
    "united", "city", "fc", "rovers", "wanderers", "rangers",
]

# City name extraction patterns (team name → city/region)
_CITY_PATTERNS = [
    (r'\b(Newcastle)\b', "newcastle"),
    (r'\b(Sydney)\b', "sydney"),
    (r'\b(Melbourne)\b', "melbourne"),
    (r'\b(Brisbane)\b', "brisbane"),
    (r'\b(Perth)\b', "perth"),
    (r'\b(Adelaide)\b', "adelaide"),
    (r'\b(Geelong)\b', "geelong"),
    (r'\b(Gold\s*Coast)\b', "gold coast"),
    (r'\b(Wollongong)\b', "wollongong"),
    (r'\b(Central\s*Coast)\b', "central coast"),
    (r'\b(Kahibah)\b', "newcastle"),  # Kahibah is a suburb of Newcastle
    (r'\b(Belmont)\b', "newcastle"),  # Belmont Swansea is in Newcastle area
    (r'\b(Swansea)\b', "newcastle"),  # Swansea is near Newcastle
    (r'\b(Lake\s*Macquarie)\b', "newcastle"),  # Lake Macquarie is in Newcastle area
    (r'\b(Charlestown)\b', "newcastle"),  # Charlestown is in Newcastle
    (r'\b(Valentine)\b', "newcastle"),  # Valentine is in Newcastle
    (r'\b(Edgeworth)\b', "newcastle"),  # Edgeworth is in Newcastle
    (r'\b(Adamstown)\b', "newcastle"),  # Adamstown is in Newcastle
    (r'\b(Broadmeadow)\b', "newcastle"),  # Broadmeadow is in Newcastle
    (r'\b(Cooks\s*Hill)\b', "newcastle"),  # Cooks Hill is in Newcastle
    (r'\b(Maitland)\b', "newcastle"),  # Maitland is near Newcastle
    (r'\b(Manchester)\b', "manchester"),
    (r'\b(Liverpool)\b', "liverpool"),
    (r'\b(Arsenal)\b', "london"),
    (r'\b(Tottenham)\b', "london"),
    (r'\b(West\s*Ham)\b', "london"),
    (r'\b(Chelsea)\b', "london"),
    (r'\b(Crystal\s*Palace)\b', "london"),
    (r'\b(Fulham)\b', "london"),
    (r'\b(QPR)\b', "london"),
    (r'\b(Milan)\b', "milan"),
    (r'\b(Inter)\b', "milan"),
    (r'\b(Real)\b', "madrid"),
    (r'\b(Atletico)\b', "madrid"),
    (r'\b(Barcelona)\b', "barcelona"),
    (r'\b(Espanyol)\b', "barcelona"),
    (r'\b(Boca)\b', "buenos aires"),
    (r'\b(River)\b', "buenos aires"),
    (r'\b(Corinthians)\b', "sao paulo"),
    (r'\b(Palmeiras)\b', "sao paulo"),
    (r'\b(Sao\s*Paulo)\b', "sao paulo"),
]


def _extract_team_region(team_name: str) -> str:
    """Extract city/region from team name using pattern matching."""
    import re
    if not team_name:
        return ""
    team_lower = team_name.lower()
    for pattern, region in _CITY_PATTERNS:
        if re.search(pattern, team_lower, re.IGNORECASE):
            return region
    return ""


def _detect_derby(data: dict) -> dict:
    """Detect if a match is a derby based on team locations.

    Returns dict with:
    - is_derby: bool
    - region: str (the shared region)
    - warning: str (visible warning message)
    """
    home_team = data.get("home_team", "")
    away_team = data.get("away_team", "")
    league = data.get("league", "")

    home_region = _extract_team_region(home_team)
    away_region = _extract_team_region(away_team)

    is_derby = False
    region = ""
    warning = ""

    if home_region and away_region and home_region == away_region:
        is_derby = True
        region = home_region
        warning = (f"🏟 DERBY: {home_team} vs {away_team} — local rivalry in {region.title()}. "
                   f"Form matters less in derbies; surprises are common.")
    elif home_region and away_region and home_region != away_region:
        # Check if regions are known to be nearby (e.g., Newcastle suburbs)
        # For now, just flag if same league and both have city patterns
        pass

    return {
        "is_derby": is_derby,
        "region": region,
        "warning": warning,
        "home_region": home_region,
        "away_region": away_region,
    }


def _high_line_measured(pick: str, conf: str) -> bool:
    """True when the ledger measures a high-line O/U pick as RELIABLE.

    Over 4.5 / Over 5.5 are emitted from a model probability that is never
    checked against outcomes. Measured on ex-ante history, Over 4.5 hits 17.2%
    against an 18.4% base rate, so the emitter must not offer it unless the
    ledger shows an edge. With no ledger there is no measurement, so the
    emitter keeps its previous behaviour.
    """
    try:
        import reliable_report as _rr
    except Exception:
        return True
    ledger = _rr.load_ledger()
    if not ledger:
        return True
    tier = _rr.classify_pick(pick, conf, ledger, market="O/U")["tier"]
    return tier == _rr.TIER_RELIABLE


# ── Primary-pick correction rules ──
# Both rules below decide which side a settled 1X2 fixture should be called on,
# and both are measurable against history.db. They are module-level functions
# (not inline) so tests can drive them directly and an offline replay can
# re-apply them to stored ex-ante probabilities.
#
# Measured on 10,145 resolved 1X2 rows with stored ML + Poisson probabilities,
# split at 2026-09-06 (early / late = the honest out-of-time expectation):
#
#   published pick as shipped        43.8%  (43.0 / 45.5)
#   + _demote_draw_primary           48.9%  (48.1 / 50.4)
#   + both rules                     49.7%  (49.2 / 50.7)
#   reference: ML argmax             49.9%  (49.5 / 50.7)
#   reference: Forebet's own pick    45.3%  (44.9 / 46.0)
#
# The two rules are worth ~6 pts on their own. They attack the two ways the
# ensemble was degrading its own components: Draw primaries (25.8% over 3,095
# rows) and side overrides of the ML (27.6% over the 39% of rows where the two
# disagreed, against 54.3% where they agreed).


def _demote_draw_primary(primary: dict, candidates: list, reasoning: list,
                          add, p_home: float, p_draw: float, p_away: float) -> dict:
    """Never let a 1X2 Draw stand as the primary pick.

    Measured on 9,145 ex-ante 1X2 picks (Jul-Oct 2026): published Draw picks
    hit 25.6% against a 24.1% base rate (edge +1.5 pts, i.e. none), while the
    model's own Home/Away call on the same matches hit 43.4%+ (49.8% for the
    ML H/A rule over all 1X2 rows). The ML draw probability never exceeds
    ~0.32, so it is almost never the argmax; a Draw primary is demoted to the
    side the model favours, at Low confidence (measured Low H/A hit: 36.5%),
    so the reliability gate decides whether it is published.

    Returns *primary* unchanged unless it is a 1X2 Draw.
    """
    if not (primary.get("market") == "1X2" and primary.get("pick") == "Draw"):
        return primary
    _side = "Home win" if (p_home or 0) >= (p_away or 0) else "Away win"
    _alt = next((c for c in candidates if c is not primary
                 and c.get("market") == "1X2" and c.get("pick") == _side), None)
    if _alt is None:
        _n_before = len(candidates)
        add("1X2", _side, "Low",
            f"draw demoted: model draw {p_draw:.0%} never beats the side ({_side})",
            model_prob=(p_home if _side == "Home win" else p_away))
        _alt = next((c for c in candidates[_n_before:]
                     if c.get("market") == "1X2" and c.get("pick") == _side), None)
    if _alt is None:
        _alt = next((c for c in candidates if c is not primary
                     and not (c.get("market") == "1X2" and c.get("pick") == "Draw")), None)
    if _alt is not None:
        primary = _alt
        reasoning.append("⚠ 1X2 Draw demoted: no measured edge for draw picks")
    return primary


def _cap_conf_for_draw_risk(conf: str, p_draw: float, margin: float) -> str:
    """Cap 1X2 side confidence when a high draw probability is unpriced.

    Re-measured on 15,679 resolved Home/Away picks (Dec 2026): the draw-risk
    gradient is smooth — p_draw 0.28-0.30 hits 43.8% (n=1,961) and >=0.30 hits
    ~41-43%, against a 51.7% baseline, and a clear margin does not rescue it
    (39.8-47.3% across every margin band at p_draw>=0.28).  The 0.28-0.30 band
    was previously uncapped at margins >0.10, which is where most of the
    26/12 slate's draw-killed losses sat.
    """
    if p_draw >= 0.28:
        if conf in ("Near Certain", "High", "Medium-High"):
            return "Medium"
    return conf


def _apply_ml_side_override(primary: dict, candidates: list, reasoning: list,
                            add, ml: dict) -> dict:
    """Let the ML pick the 1X2 side when it disagrees confidently.

    On ex-ante Jul-Oct 2026 rows where the ensemble's Home/Away side differs
    from the ML's side, the ensemble hit 33.5% and the ML 41.8% (854 rows);
    the gap is present in both halves of the period and widens with the ML's
    margin. Override only when the ML margin is >= 5 pts. The switched pick is
    labelled Low: its confidence has not been measured, so the reliability
    gate decides whether it is published.

    Returns *primary* unchanged when there is no ML, no 1X2 side pick, or the
    ML margin is under 5 pts.
    """
    if not (primary.get("market") == "1X2"
            and primary.get("pick") in ("Home win", "Away win") and ml):
        return primary
    _mh = ml.get("ml_prob_home")
    _ma = ml.get("ml_prob_away")
    if _mh is None or _ma is None or abs(_mh - _ma) < 0.05:
        return primary
    _ml_side = "Home win" if _mh >= _ma else "Away win"
    if _ml_side == primary["pick"]:
        return primary
    _alt = next((c for c in candidates if c is not primary
                 and c.get("market") == "1X2" and c.get("pick") == _ml_side), None)
    if _alt is None:
        _n_before = len(candidates)
        add("1X2", _ml_side, "Low",
            f"ML side {_ml_side} (margin {abs(_mh - _ma):.0%}) over ensemble {primary['pick']}",
            model_prob=(_mh if _ml_side == "Home win" else _ma))
        _alt = next((c for c in candidates[_n_before:]
                     if c.get("market") == "1X2" and c.get("pick") == _ml_side), None)
    if _alt is not None:
        primary = _alt
        reasoning.append(f"⚠ 1X2 side set to ML ({_ml_side}): ML margin {abs(_mh - _ma):.0%}")
    return primary


_CONF_STEP_DOWN = {"Near Certain": "High", "High": "Medium-High",
                   "Medium-High": "Medium", "Medium": "Low", "Low": "Low"}


def _cap_conf_if_unmeasured(market: str, pick: str, conf: str) -> str:
    """Step *conf* down until its ledger bucket is measurable, else Low.

    The reliability gate only measures (market, pick, confidence) buckets
    with >= min_samples resolved matches; a HELD bucket is one the pipeline
    cannot vouch for. Confidence buckets are measured independently, so a
    pick unmeasurable at Medium-High may still be measurable at Medium —
    step down one label at a time and keep the highest measurable one.
    With no ledger the confidence is returned unchanged (nothing is
    measurable, but nothing is disproven either — callers that need a hard
    gate should check the tier themselves).
    """
    try:
        import reliable_report as _rr
        ledger = _rr.load_ledger()
    except Exception:
        return conf
    if not ledger:
        return conf
    # No measurable slice at all still means "Low" here: the caller wants a
    # label to print, not a signal to change its mind.  ``_demote_...`` is
    # the caller that needs the difference, hence the None-able helper.
    return _best_measurable_confidence(market, pick, conf, ledger) or "Low"


def _best_measurable_confidence(market: str, pick: str, confidence: str,
                                ledger):
    """Highest confidence at or below *confidence* the ledger can measure.

    Returns ``None`` when the selection is unmeasured at *every* confidence,
    which is the only case where switching markets is justified.  Confidence
    buckets are measured independently: ``DC 1X @ High`` may carry 112
    samples while ``DC 1X`` overall carries 1,871 — a thin slice, not an
    unmeasured selection.
    """
    import reliable_report as _rr
    cur = confidence or "Low"
    seen = set()
    while cur not in seen:
        seen.add(cur)
        if _rr.classify_pick(pick, cur, ledger, market=market)["tier"] != _rr.TIER_HELD:
            return cur
        cur = _CONF_STEP_DOWN.get(cur, "Low")
    return None


def _demote_unmeasured_primary(primary: dict, candidates: list,
                               reasoning: list) -> dict:
    """Prefer a measurable market over an unmeasurable one for the primary pick.

    The reliability ledger only measures buckets with >= min_samples resolved
    history; anything thinner is HELD — shown, never recommended. When
    synthesis crowns a HELD candidate primary (e.g. a 1H pick whose
    half-time buckets sit at n=18 while HT scores are still scarce), the
    card's headline pick is one the pipeline itself cannot vouch for.

    A HELD *bucket* is not the same as an unmeasured *selection*, though.  If
    the selection survives at some lower confidence, keep it and step the
    label down (``DC 1X: High -> Medium-High``) — the swap only fires for a
    selection unmeasured at every confidence.  Measured on the 19/12 slate
    this distinction is the whole difference: all 135 demotions were thin
    slices of measured selections, and swapping them cost 56.7% -> 45.4% on
    those fixtures (McNemar p=0.043) while moving almost nothing against each
    pick's own base rate, because DC lands ~57-76% by definition and 1X2 home
    ~43%.

    Otherwise, if a non-``_always_show`` candidate's bucket is measurable
    (RELIABLE or WATCH), swap to the best-ranked measurable one and say so.
    With no ledger, or when every candidate is equally unmeasured, the pick
    stands.
    """
    if primary.get("market") in (None, "—"):
        return primary
    try:
        import reliable_report as _rr
        ledger = _rr.load_ledger()
    except Exception:
        return primary
    if not ledger:
        return primary

    # 1H is exempt: its buckets read HELD only because half-time scores are
    # scarce, and swapping it for a full-time market was the quarantine that
    # has been lifted. Everything else still gets the thin-slice / swap logic.
    if primary.get("market") == "1H":
        return primary

    def _tier(c):
        return _rr.classify_pick(c.get("pick") or "", c.get("confidence") or "",
                                 ledger, market=c.get("market"))["tier"]

    if _tier(primary) != _rr.TIER_HELD:
        return primary

    # Thin slice of a measured selection: relabel, don't replace.
    _conf0 = primary.get("confidence") or ""
    _stepped = _best_measurable_confidence(primary.get("market") or "",
                                           primary.get("pick") or "",
                                           _conf0, ledger)
    if _stepped is not None and _stepped != _conf0:
        reasoning.append(
            f"⚠ Primary confidence stepped down: {primary.get('market')}: "
            f"{primary.get('pick')} has no measured history at {_conf0} "
            f"(thin slice); kept the selection at {_stepped}, where the "
            f"ledger can measure it")
        primary["confidence"] = _stepped
        return primary

    # ``_always_show`` marks the auto-filled 1X2 completions in
    # analyze_from_data — synthetic confidence, not synthesis output — so they
    # are skipped when real candidates exist.  analyze_ml_only flags every
    # candidate the same way (there it means "show in the report"), so fall
    # back to the whole list rather than never demoting there.
    pool = [c for c in candidates if not c.get("_always_show")] or candidates
    for c in pool:
        if c is primary:
            continue
        if _tier(c) != _rr.TIER_HELD:
            reasoning.append(
                f"⚠ Primary pick demoted: {primary.get('market')}: "
                f"{primary.get('pick')} has no measured history (HELD); "
                f"promoted {c.get('market')}: {c.get('pick')} "
                f"({c.get('confidence')}) which the ledger can measure")
            return c
    return primary


def analyze_from_data(data: dict, use_ml: bool = False) -> dict:
    """Analyze all markets, recommend highest-conviction pick.
    
    When use_ml=True, replaces the simple Poisson model with the enhanced
    attack/defense strength model and blends with ML probabilities.
    Uses Dixon-Coles bivariate Poisson for goal correlation (improvement 4).
    Uses dynamic ensemble weights from DB (improvement 3).
    """
    league_key = detect_league(data.get("league", ""))
    profile = get_profile(league_key)

    # ── Match Context: motivation, reserve sides, cup stage, table data ──
    _ctx = get_match_context(forebet_url=data.get("forebet_url"))
    if _ctx:
        # Use competition-aware base rates when context is available
        base_rates = get_context_aware_base_rates(
            data.get("league", ""),
            competition_type=_ctx.get("competition_type"),
            motivation_class=_ctx.get("motivation_class"),
        )
    else:
        base_rates = get_base_rates(data.get("league", ""))
        _ctx = {}

    reasoning = []
    candidates = []

    # ── League reliability factor ──
    # Measured edge over the base rate of the picked selection decides this,
    # not a raw hit rate pooled across every market in a country.  A league at
    # its own base rate needs no damping; a measured negative edge does.
    _ld = _get_league_difficulty(data.get("league", ""))
    try:
        import league_stats
        league_reliability, _league_grade = league_stats.reliability_factor(
            data.get("league", ""))
        # Per-market damping: a competition can be reliable in 1X2 and
        # measured-weak in O/U (or vice versa).  Where the exact
        # competition+market has a measured grade (n >= MIN_SAMPLES) it
        # decides; an unmeasured market keeps the league-wide factor so a
        # thin O/U history in a strong league is not punished beyond today.
        _rel_by_market = {}
        for _mk in ("O/U", "BTTS"):
            _mst = league_stats.market_stat(data.get("league", ""), _mk)
            if _mst["grade"] != "unknown":
                _rel_by_market[_mk] = (
                    1.0 if _mst["grade"] in ("reliable", "at_base") else 0.7)
            else:
                _rel_by_market[_mk] = league_reliability
    except Exception:
        league_reliability, _league_grade = 0.7, "unknown"
        _rel_by_market = {"O/U": 0.7, "BTTS": 0.7}

    # ── Load league-market accuracy for recent performance gating ──
    _league_mkt_acc = {}
    for _mk in ("1X2", "O/U", "BTTS"):
        _acc = _get_league_market_accuracy(data.get("league", ""), _mk)
        if _acc.get("total", 0) >= 5:
            _league_mkt_acc[_mk] = _acc
    if _ld.get("grade") == "weak":
        reasoning.append(f"⚠ {_ld.get('reason', 'Below-base-rate competition')}")

    # ── Derby detection: flag local rivalries ──
    derby = _detect_derby(data)
    if derby["is_derby"]:
        reasoning.append(derby["warning"])

    hf, af = data.get("home_form", ""), data.get("away_form", "")

    # Recency-weighted form: use match context form dates when available
    _h_form_dates = _ctx.get("form_home_dates") if _ctx else None
    _a_form_dates = _ctx.get("form_away_dates") if _ctx else None
    h_ppg = _ppg(hf, _h_form_dates) if hf else None
    a_ppg = _ppg(af, _a_form_dates) if af else None
    hp, ap = data.get("home_pos"), data.get("away_pos")
    hm_ = data.get("h2h_matches", 0)
    hw_ = data.get("h2h_home_wins", 0) if hm_ >= 3 else 0
    ha_ = data.get("h2h_away_wins", 0) if hm_ >= 3 else 0

    # Auto-calibrate thresholds from DB (improvement 10)
    _auto_calibrate_thresholds()

    # ── Form analysis (runs early to inform predictions) ──
    form_analysis = build_form_analysis(data)

    # ── ML-enhanced probability computation ──
    ml_model = _load_ml_model() if use_ml else None
    _ml_from_ensemble = None
    method_parts = []
    # Accumulates how strongly the adjustment signals fired; drives the
    # single final blend weight between ML/DC base and exp-derived probs.
    signal_blend = 0.0

    # ── ML-derived signal weights (from feature importances) ──
    ml_signal_weights = _get_ml_signal_weights(ml_model) if ml_model else {}
    ml_ensemble_agreement = 0.5
    ml_feature_quality = 0.85

    if ml_model:
        from ml_model import poisson_predict, ensemble_predict, get_ensemble_agreement, get_feature_quality_score
        # Use enhanced attack/defense Poisson with Dixon-Coles
        enhanced = poisson_predict(data, profile, use_dixon_coles=True)
        p_home = enhanced["prob_home"]
        p_draw = enhanced["prob_draw"]
        p_away = enhanced["prob_away"]
        p_over = enhanced["prob_over"]
        p_under = enhanced["prob_under"]
        exp_h = enhanced["exp_home_goals"]
        exp_a = enhanced["exp_away_goals"]
        exp_total = exp_h + exp_a
        method_parts.append("dc-poisson")

        # Get ML ensemble agreement and feature quality
        ml_ensemble_agreement = get_ensemble_agreement(ml_model, data)
        ml_feature_quality = get_feature_quality_score(ml_model, data)

        # ── Common-opponent strength: scale exp by how each team performed vs
        # the SAME opponents (fairer than adding two independent season rates). ──
        _cos = _common_opponent_strength(data)
        if _cos["reason"]:
            exp_h = max(0.1, exp_h * _cos["h_mult"])
            exp_a = max(0.1, exp_a * _cos["a_mult"])
            exp_total = exp_h + exp_a
            signal_blend = min(0.65, signal_blend + 0.12)
            reasoning.append(f"⚠ {_cos['reason']}")

        # Get dynamic weights from DB (improvement 3)
        dynamic_weights = _get_dynamic_weights(league_key)
        # Conservative recent-7d boost: where Forebet is measurably beating our
        # own picks in THIS exact competition, lean a little harder on Forebet.
        dynamic_weights = _apply_recent_forebet_lead(
            dynamic_weights, data.get("league", ""), market="1X2", days=7)

        # Blend with ML model using market-specific weights
        ensemble = ensemble_predict(data, profile, ml_model, dynamic_weights=dynamic_weights, league=league_key, market="1X2")
        p_home = ensemble["prob_home"]
        p_draw = ensemble["prob_draw"]
        p_away = ensemble["prob_away"]
        p_over = ensemble["prob_over"]
        p_under = ensemble["prob_under"]
        _ml_from_ensemble = ensemble.get("_ml")
        method_parts.append(f"ml({getattr(ml_model, 'cv_accuracy_1x2', 0):.2f})")
        if dynamic_weights:
            method_parts.append("dyn-weights")
        # Track forebet component separately for accuracy tracking
        fb_h_raw_check = (data.get("forebet_home_pct") or 0)
        fb_d_raw_check = (data.get("forebet_draw_pct") or 0)
        fb_a_raw_check = (data.get("forebet_away_pct") or 0)
        if fb_h_raw_check + fb_d_raw_check + fb_a_raw_check > 0:
            method_parts.append("fb-weights")

        # ── Form signal: shift expected goals only (probabilities recomputed once at end) ──
        # ML feature importances weight: higher ML importance → stronger form signal
        # Derby penalty: form matters less in local derbies (reduces form impact by 40%)
        _form_weight = ml_signal_weights.get("form", 1.0) if ml_signal_weights else 1.0
        if derby["is_derby"]:
            _form_weight *= 0.6  # Reduce form impact in derbies
        fsig = form_analysis.get("signal", 0.0)
        if abs(fsig) >= 0.05:
            shift = fsig * 0.08 * _form_weight
            exp_h -= shift
            exp_a += shift
            exp_h = max(exp_h, 0.05)
            exp_a = max(exp_a, 0.05)
            signal_blend = min(0.65, signal_blend + abs(fsig) * _form_weight)
            method_parts.append("form")

        # ── Away win probability boost when form strongly favors away ──
        # Prevents systematic under-prediction of away wins
        if fsig > 0.20:
            away_boost = min(fsig * 0.10, 0.08)  # Max 8% boost
            p_away = min(p_away + away_boost, 0.65)
            # Renormalize
            total_p = p_home + p_draw + p_away
            p_home /= total_p
            p_draw /= total_p
            p_away /= total_p

        # Concordance boost: Forebet + Poisson agreement
        fb_h_raw = (data.get("forebet_home_pct") or 0) / 100.0
        fb_d_raw = (data.get("forebet_draw_pct") or 0) / 100.0
        fb_a_raw = (data.get("forebet_away_pct") or 0) / 100.0
        fb_total_raw = fb_h_raw + fb_d_raw + fb_a_raw
        if fb_total_raw > 0:
            fb_h_n = fb_h_raw / fb_total_raw
            fb_d_n = fb_d_raw / fb_total_raw
            fb_a_n = fb_a_raw / fb_total_raw
            fb_probs = {"Home win": fb_h_n, "Draw": fb_d_n, "Away win": fb_a_n}
            fb_top = max(fb_probs, key=fb_probs.get)
            our_probs = {"Home win": p_home, "Draw": p_draw, "Away win": p_away}
            our_top = max(our_probs, key=our_probs.get)
            # Pure-ML direction (from the ensemble's ML component) for agreement gating
            _ml_comp = _ml_from_ensemble or {}
            _ml_pick = None
            if _ml_comp:
                _ml_dir = max(("Home", "Draw", "Away"),
                              key={"Home": _ml_comp.get("ml_prob_home", 0),
                                   "Draw": _ml_comp.get("ml_prob_draw", 0),
                                   "Away": _ml_comp.get("ml_prob_away", 0)}.get)
                _ml_pick = {"Home": "Home win", "Draw": "Draw", "Away": "Away win"}[_ml_dir]
            if fb_top == our_top and fb_probs[fb_top] > 0.50:
                # Boost only when the ML component also agrees — otherwise the
                # Poisson-only top pick would get amplified against both models
                if _ml_pick is None or _ml_pick == our_top:
                    boost = 0.05 if fb_probs[fb_top] > 0.60 else 0.03
                    if fb_top == "Home win":
                        p_home = min(p_home + boost, 0.95)
                    elif fb_top == "Draw":
                        p_draw = min(p_draw + boost, 0.95)
                    else:
                        p_away = min(p_away + boost, 0.95)
                    total_p = p_home + p_draw + p_away
                    p_home /= total_p
                    p_draw /= total_p
                    p_away /= total_p
                    method_parts.append("concordance")
            elif fb_top != our_top and fb_probs[fb_top] > 0.55:
                # Forebet confidently disagrees with our top pick → symmetric
                # penalty instead of the previous no-op (added 08/03). Dampens
                # the top prob without blindly shifting toward Forebet.
                if our_top == "Home win":
                    p_home = max(p_home - 0.03, 0.05)
                elif our_top == "Draw":
                    p_draw = max(p_draw - 0.03, 0.05)
                else:
                    p_away = max(p_away - 0.03, 0.05)
                total_p = p_home + p_draw + p_away
                p_home /= total_p
                p_draw /= total_p
                p_away /= total_p
                method_parts.append("fb-disagree")
    else:
        # Enhanced Poisson with Dixon-Coles even without ML
        from ml_model import poisson_predict as ml_poisson_predict
        try:
            enhanced = ml_poisson_predict(data, profile, use_dixon_coles=True)
            p_home = enhanced["prob_home"]
            p_draw = enhanced["prob_draw"]
            p_away = enhanced["prob_away"]
            p_over = enhanced["prob_over"]
            p_under = enhanced["prob_under"]
            exp_h = enhanced["exp_home_goals"]
            exp_a = enhanced["exp_away_goals"]
            exp_total = exp_h + exp_a
            method_parts.append("dc-poisson")
        except Exception:
            # Original simple Poisson model
            exp_h, exp_a = estimate_goals(data, profile)
            exp_total = exp_h + exp_a
            p_home = prob_home_win(exp_h, exp_a)
            p_draw = prob_draw(exp_h, exp_a)
            p_away = prob_away_win(exp_h, exp_a)

            # Draw inflation (reduced to avoid over-predicting draws)
            draw_rate = profile.get("draw_rate", 0.25)
            draw_boost = 0.03 if exp_total < 2.5 else 0.02  # Reduced from 0.07/0.04
            if draw_rate >= 0.32:
                draw_boost += 0.02  # Reduced from 0.04
            p_draw += draw_boost

            # Re-normalize
            total_p = p_home + p_draw + p_away
            p_home /= total_p
            p_draw /= total_p
            p_away /= total_p
            method_parts.append("simple-poisson")

        # ── Form signal (non-ML path): shift expected goals only ──
        fsig = form_analysis.get("signal", 0.0)
        if abs(fsig) >= 0.05:
            shift = fsig * 0.08
            exp_h -= shift
            exp_a += shift
            exp_h = max(exp_h, 0.05)
            exp_a = max(exp_a, 0.05)
            signal_blend = min(0.65, signal_blend + abs(fsig))
            method_parts.append("form")

        # ── Away win probability boost when form strongly favors away (non-ML path) ──
        if fsig > 0.20:
            away_boost = min(fsig * 0.10, 0.08)
            p_away = min(p_away + away_boost, 0.65)
            total_p = p_home + p_draw + p_away
            p_home /= total_p
            p_draw /= total_p
            p_away /= total_p

    # ── Transitive common-opponent analysis: adjust expected goals ──
    _trans_analysis = _transitive_common_opponent_analysis(data)
    trans_adjusted = False
    draw_adjusted = False
    trans_signal = 0.0  # default; only overridden when transitivity fires

    # ── Common opponent scoring analysis (BTTS/O/U insights) ──
    _scoring_analysis = _common_opponent_scoring_analysis(data)
    if _scoring_analysis["reasoning"]:
        for r in _scoring_analysis["reasoning"]:
            reasoning.append(r)

    if _trans_analysis and _trans_analysis["reasoning"]:
        trans_signal = _trans_analysis.get("signal", 0.0)
        trans_conf = _trans_analysis.get("confidence", "Low")
        trans_weight = {"High": 0.30, "Medium-High": 0.20, "Medium": 0.12}.get(trans_conf, 0.0)
        # ML H2H feature importance weight
        _h2h_weight = ml_signal_weights.get("h2h", 1.0) if ml_signal_weights else 1.0
        trans_weight *= _h2h_weight
        abs_sig = min(abs(trans_signal), 1.0)
        if trans_weight > 0 and abs_sig >= 0.15:
            shift = trans_weight * abs_sig * 0.15
            if trans_signal < 0:
                exp_h += shift
                exp_a = max(exp_a - shift * 0.3, 0.05)
            else:
                exp_a += shift
                exp_h = max(exp_h - shift * 0.3, 0.05)
            signal_blend = min(0.65, signal_blend + trans_weight * abs_sig)
            method_parts.append("trans")
            trans_adjusted = True

        # -- Away win probability floor when trans signal favors away --
        # When trans signal strongly favors away, ensure away win prob isn't suppressed
        if trans_signal > 0.25 and trans_conf in ("High", "Medium-High", "Medium"):
            # Boost away win probability floor based on trans signal strength
            away_floor = 0.25 + min(trans_signal * 0.15, 0.15)  # Floor 25-40%
            if p_away < away_floor:
                p_away = away_floor
                # Renormalize
                total_p = p_home + p_draw + p_away
                p_home /= total_p
                p_draw /= total_p
                p_away /= total_p
                method_parts.append("trans-away-boost")

        # -- Draw tendency: reduce expected-goals gap when teams are evenly matched --
        draw_signal_val = _trans_analysis.get("draw_signal", 0.0)
        if draw_signal_val > 0 and trans_conf not in ("High", "Medium-High"):
            exp_avg = (exp_h + exp_a) / 2
            gap = abs(exp_h - exp_a)
            reduction = gap * draw_signal_val * 0.3
            if exp_h > exp_a:
                exp_h = max(exp_h - reduction, exp_avg)
                exp_a = min(exp_a + reduction, exp_avg)
            else:
                exp_a = max(exp_a - reduction, exp_avg)
                exp_h = min(exp_h + reduction, exp_avg)
            signal_blend = min(0.65, signal_blend + min(0.5, draw_signal_val * 0.3))
            method_parts.append("draw")
            draw_adjusted = True

    # ── Last-H2H persistence (1X2 + total goals) ──
    # 383 historical meetings: decisive last-H2H results persist (68% repeat for
    # home wins, 52% for away wins), the last meeting's total goals persist
    # (O2.5 repeats 64% vs 37% base), and a last-H2H draw lifts the draw rate
    # (47% vs 16% base — handled after the probability blend). Strength decays
    # with age and scales with the ML model's feature importance.
    _lho = _last_h2h_outcome(data)
    if _lho:
        _h2h_rec = _recency_weight(_lho["date"], decay_days=365)
        # Hard gate: only within the 1-year decay window. The recency clamp
        # (floor 0.2) would otherwise keep stale meetings alive indefinitely.
        _h2h_in_window = False
        try:
            _h2h_dt = datetime.strptime(_lho["date"], "%d/%m/%Y")
            _h2h_in_window = (datetime.now() - _h2h_dt).days <= 365
        except (ValueError, TypeError):
            _h2h_in_window = _h2h_rec >= 0.75
        if not _h2h_in_window:
            _lho = None
    _lho_home = data.get("home_team", "")
    _lho_away = data.get("away_team", "")

    # 1X2: decisive last meeting persists → shift expected goals
    if _lho and _lho["result"] in ("W", "L"):
        _h2h_w = ml_signal_weights.get("h2h", 1.0) if ml_signal_weights else 1.0
        _h2h_shift = 0.08 * _h2h_rec * _h2h_w
        if _h2h_shift > 0.01:
            if _lho["result"] == "W":
                exp_h = min(exp_h + _h2h_shift, 3.2)
                exp_a = max(exp_a - _h2h_shift * 0.25, 0.05)
            else:
                exp_a = min(exp_a + _h2h_shift, 3.2)
                exp_h = max(exp_h - _h2h_shift * 0.25, 0.05)
            signal_blend = min(0.65, signal_blend + min(0.05, _h2h_shift * 1.25))
            method_parts.append("h2h-last")
            _lho_verb = "won" if _lho["result"] == "W" else "lost"
            reasoning.append(
                f"[H2H-LAST] {_lho_home} {_lho_verb} last H2H vs {_lho_away} "
                f"({_lho['score']}) — decisive H2H outcomes persist"
            )

    # O/U: last meeting's total goals persist → scale both expected goals together
    if _lho and _lho.get("total_goals"):
        _ou_w = ml_signal_weights.get("goals", 1.0) if ml_signal_weights else 1.0
        _ou_strength = _h2h_rec * _ou_w
        if _ou_strength > 0.05:
            if _lho["total_goals"] > 2.5:
                _ou_factor = 1.0 + 0.10 * _ou_strength
            elif _lho["total_goals"] < 2.5:
                _ou_factor = 1.0 - 0.10 * _ou_strength
            else:
                _ou_factor = None
            if _ou_factor:
                exp_h = min(exp_h * _ou_factor, 3.2)
                exp_a = min(exp_a * _ou_factor, 3.2)
                # Cap the blend contribution — h2h-ou is a weak prior, must not
                # override the ML/DC base (added 08/03, inflated signal_blend)
                signal_blend = min(0.65, signal_blend + min(0.06, 0.15 * _ou_strength))
                method_parts.append("h2h-ou")
                reasoning.append(
                    f"[H2H-OU] Last H2H had {_lho['total_goals']} goals — "
                    f"{'Over' if _lho['total_goals'] > 2.5 else 'Under'} 2.5 tendency"
                )

    # ── Venue-seeded PAIRWISE H2H prior (complements the single last-meeting) ──
    # Bogey-team ownership: a side that decisively owns THIS fixture at THIS
    # venue owns a slice of tomorrow's expected goals too.
    _vreason = None
    exp_h, exp_a, _vreason = _venue_h2h_prior(data, exp_h, exp_a, ml_signal_weights)
    if _vreason:
        reasoning.append(_vreason)
        signal_blend = min(0.65, signal_blend + min(0.05, 0.08))
        method_parts.append("h2h-venue")

    # ── Role-weighted injury adjustment ──
    _ireason = None
    exp_h, exp_a, _ireason = _injury_goal_adjustment(data, exp_h, exp_a)
    if _ireason:
        reasoning.append(_ireason)
        signal_blend = min(0.65, signal_blend + min(0.05, 0.08))
        method_parts.append("injury")

    # ── Single final probability recompute from adjusted expected goals ──
    # Every signal above only modified exp_h/exp_a; now derive probabilities once
    # and blend with the ML/DC base, weighted by how strongly the signals fired.
    # This removes the repeated prob↔goal round-tripping that produced extremes.
    exp_total = exp_h + exp_a
    _ph = prob_home_win(exp_h, exp_a)
    _pd = prob_draw(exp_h, exp_a)
    _pa = prob_away_win(exp_h, exp_a)
    _po = prob_over(*_ou_exp(exp_h, exp_a), 2.5)
    _pu = 1.0 - _po
    _tp = _ph + _pd + _pa
    if _tp > 0:
        _ph /= _tp
        _pd /= _tp
        _pa /= _tp
    # ML ensemble agreement adjusts blend weight: high agreement → trust signals more
    _agree_boost = (ml_ensemble_agreement - 0.5) * 0.08  # ±4% max adjustment
    # ── Ensemble weight adjustment by league-market recent accuracy ──
    # If ML has been more accurate than Poisson in this league-market recently,
    # boost the ML blend weight;反之 reduce it
    _mkt_acc = _league_mkt_acc.get("1X2", {})
    _ensemble_adj = 0.0
    if _mkt_acc.get("total", 0) >= 5:
        _mkt_edge = float(_mkt_acc.get("edge_pts", 0) or 0)
        if _mkt_edge >= 10:
            _ensemble_adj = 0.04  # measured edge, trust the ensemble more
        elif _mkt_edge <= -5:
            _ensemble_adj = -0.04  # below base, lean toward Poisson
    _w = min(0.65, signal_blend + _agree_boost + _ensemble_adj)
    p_home = p_home * (1 - _w) + _ph * _w
    p_draw = p_draw * (1 - _w) + _pd * _w
    p_away = p_away * (1 - _w) + _pa * _w
    p_over = p_over * (1 - _w) + _po * _w
    p_under = 1.0 - p_over

    # ── Last-H2H draw persistence ──
    # A last-H2H draw lifts the draw rate (47% vs 16% base). Applied to the
    # blended probabilities, scaled by recency and ML draw feature importance.
    if _lho and _lho["result"] == "D":
        _d_w = ml_signal_weights.get("draw", 1.0) if ml_signal_weights else 1.0
        _d_strength = 0.12 * _h2h_rec * _d_w
        if _d_strength > 0.01:
            p_draw = min(p_draw + _d_strength, 0.55)
            _tp2 = p_home + p_draw + p_away
            if _tp2 > 0:
                p_home /= _tp2
                p_draw /= _tp2
                p_away /= _tp2
            method_parts.append("h2h-draw")
            reasoning.append(
                f"[H2H-DRAW] Last H2H was a draw ({_lho['score']}) — draws persist ~3x base rate"
            )

    # ── Apply learned bias corrections from calibration learning ──
    _load_calibration_biases()
    p_home_bias, p_draw_bias, p_away_bias, p_over_bias, p_under_bias = \
        _apply_bias_corrections(league_key, p_home, p_draw, p_away, p_over, p_under)
    bias_applied = (
        abs(p_home - p_home_bias) > 0.005 or
        abs(p_over - p_over_bias) > 0.005
    )
    if bias_applied:
        method_parts.append("bias-corrected")
        p_home, p_draw, p_away = p_home_bias, p_draw_bias, p_away_bias
        p_over, p_under = p_over_bias, p_under_bias

    # ── League reliability damping on O/U probabilities ──
    # Unreliable leagues (thin/erratic history) are where the worst O/U
    # overconfidence buckets live (Paraguay Intermedia, Ecuador Serie A,
    # Kazakhstan...). Damp toward 0.5 like pipeline.py does — capping the
    # confidence label alone left the stated probability untouched.
    # Per-market factor: a league measured weak *in O/U* is damped even when
    # its pooled record looks fine, and a strong O/U record is not dragged
    # down by an unrelated weak market.
    if _rel_by_market["O/U"] < 1.0:
        p_over = p_over * _rel_by_market["O/U"] + 0.5 * (1 - _rel_by_market["O/U"])
        p_under = 1.0 - p_over

    # ── Apply per-outcome isotonic calibration (improvement 13, revised) ──
    # One curve per outcome (Home/Draw/Away), fit on every resolved match and
    # renormalised — replaces both the dead apply_calibration("1X2") no-op and
    # the picked-side single-curve that collapsed to ~0.33. O/U keeps the
    # regression-to-mean expected-goals correction in _ou_exp; its per-line
    # curves are applied inside the multi-threshold loop below.
    p_home, p_draw, p_away = _outcome_calibrate_1x2(p_home, p_draw, p_away)

    # Re-normalize 1X2 after calibration
    total_1x2 = p_home + p_draw + p_away
    if total_1x2 > 0:
        p_home /= total_1x2
        p_draw /= total_1x2
        p_away /= total_1x2

    # ── Per-league expert calibration ──
    # Scale the model's edge over the base rate by the league expert's
    # shrinkage-weighted multiplier.  Thin leagues (no expert) are unchanged.
    p_home, p_draw, p_away = _apply_league_calibration(data, p_home, p_draw, p_away)

    # ── Modal-scoreline draw boost ──
    # When the modal outcome IS a drawn scoreline (0-0/1-1 cluster, neutral
    # matchup), a side pick is a coin flip — lift the draw share a touch so the
    # primary isn't a value-bleeding 1X2 coin toss.
    _mdo = data.get("_exp_goals")
    _meh, _mea = _mdo if _mdo else (exp_h, exp_a)
    _modal_draw = _modal_scoreline_draw_boost(_meh, _mea, p_draw)
    # Only apply if already has draw signal (>=3 factors equivalent?) - skip for safety
    if _modal_draw > p_draw + 0.001:
        p_draw = _modal_draw
        _tp2 = p_home + p_draw + p_away
        if _tp2 > 0:
            p_home /= _tp2
            p_draw /= _tp2
            p_away /= _tp2
        reasoning.append(
            f"⚠ Modal scoreline is a draw (0-0/1-1 cluster, neutral matchup) — "
            f"draw share lifted to {p_draw:.0%}"
        )

    # ── Match Context signal: motivation, reserve sides, pro/amateur, table ──
    # Applied after all model-based adjustments as an overlay. Signal is in
    # [-1, 1] where positive favors home. Translates to a probability shift
    # of up to ±0.12 on the top outcome, scaled by context confidence.
    if _ctx:
        _csig = compute_context_signal(_ctx)
        if _csig["confidence"] > 0.10 and abs(_csig["signal"]) > 0.05:
            _ctx_shift = _csig["signal"] * _csig["confidence"] * 0.12
            if _ctx_shift > 0:
                p_home = min(p_home + _ctx_shift, 0.90)
            else:
                p_away = min(p_away + abs(_ctx_shift), 0.90)
            _tp_ctx = p_home + p_draw + p_away
            if _tp_ctx > 0:
                p_home /= _tp_ctx
                p_draw /= _tp_ctx
                p_away /= _tp_ctx
            method_parts.append("context")
            for _r in _csig["reasons"]:
                reasoning.append(f"[CTX] {_r}")

    # ── Odds-based value infrastructure ──
    odds_h = data.get("odds_home")
    odds_d = data.get("odds_draw")
    odds_a = data.get("odds_away")
    odds_o25 = data.get("odds_over25")
    odds_u25 = data.get("odds_under25")
    odds_btts_y = data.get("odds_btts_yes")
    odds_btts_n = data.get("odds_btts_no")

    def _pick_odds(market: str, pick: str):
        if market == "1X2":
            return {"Home win": odds_h, "Draw": odds_d, "Away win": odds_a}.get(pick)
        if market == "DNB":
            return {"Home": odds_h, "Away": odds_a}.get(pick)
        if market == "DC":
            if pick == "1X" and odds_h and odds_d:
                return 1.0 / (1.0/odds_h + 1.0/odds_d)
            if pick == "X2" and odds_a and odds_d:
                return 1.0 / (1.0/odds_a + 1.0/odds_d)
            if pick == "12" and odds_h and odds_a:
                return 1.0 / (1.0/odds_h + 1.0/odds_a)
        if market == "O/U":
            return {"Over 0.5": None, "Under 0.5": None,
                    "Over 1.5": None, "Under 1.5": None,
                    "Over 2.5": odds_o25, "Under 2.5": odds_u25,
                    "Over 3.5": None, "Under 3.5": None}.get(pick)
        if market == "BTTS":
            return {"Yes": odds_btts_y, "No": odds_btts_n}.get(pick)
        return None

    # Minimum odds floor by confidence level — prevents value destruction
    # ODDS_FLOORS is loaded from seed/data/prediction_config.json via _odds_floors().
    def _value_adjust(conf: str, market: str, pick: str):
        """Return adjusted confidence or None to skip the pick based on odds value."""
        po = _pick_odds(market, pick)
        if po is None or po <= 1.0:
            return conf  # No market odds available — trust model
        implied = 1.0 / po
        # Cap confidence if odds are too low for that level
        for level, floor in sorted(_odds_floors().items(), key=lambda x: CONF_RANK[x[0]]):
            if CONF_RANK.get(conf, 99) <= CONF_RANK[level] and po < floor:
                conf = level
        # Skip Medium picks with odds below floor (no lower level to downgrade to)
        if conf == "Medium" and po < _odds_floors().get("Medium", 1.5):
            return None
        return conf

    def add(market: str, pick: str, conf: str, reason: str = "", model_prob: float = None):
        conf = _value_adjust(conf, market, pick)
        if conf is None:
            return

        # ── Skip bad league-market combos ──
        # Judged against the base rate of this exact competition's picks, not
        # an absolute hit rate that means different things in each market.
        _acc = _league_mkt_acc.get(market, {})
        _acc_edge = float(_acc.get("edge_pts", 0) or 0)
        if _acc.get("total", 0) >= 10 and _acc_edge <= -10:
            reasoning.append(f"⚠ Skipped {market}: {_acc_edge:+.0f}pts vs base "
                             f"({_acc['total']} recent picks)")
            return

        # ── Confidence dampening for below-base league-markets ──
        if _acc.get("total", 0) >= 5 and _acc_edge <= -5:
            conf_rank = CONF_RANK.get(conf, 99)
            if conf_rank <= CONF_RANK["High"]:  # Near Certain or High
                conf = "Medium-High"
                reason += f" [damped: {market} {_acc_edge:+.0f}pts vs base]"
            elif conf == "Medium-High" and _acc_edge <= -10:
                conf = "Medium"
                reason += f" [damped: {market} {_acc_edge:+.0f}pts vs base]"

        rank = CONF_RANK.get(conf, 99)
        po = _pick_odds(market, pick)
        implied_prob = 1.0 / po if po and po > 1.0 else None
        value_ratio = model_prob / implied_prob if (model_prob and implied_prob) else None
        candidates.append({
            "market": market, "pick": pick, "confidence": conf,
            "rank": rank, "reason": reason,
            "model_prob": model_prob, "implied_prob": implied_prob,
            "value_ratio": value_ratio,
        })

    # ── 1X2 (model-driven from Poisson probabilities) ──
    probs = [("Home win", p_home), ("Draw", p_draw), ("Away win", p_away)]
    probs.sort(key=lambda x: x[1], reverse=True)
    top_pick, top_prob = probs[0]
    second_prob = probs[1][1]
    margin = top_prob - second_prob

    best_12 = ""
    best_12_conf = "Low"
    best_12_reason = ""

    # Use calibrated thresholds (improvement 10) — 1X2 has its own
    # per-market store, tightened from 1X2-only accuracy in
    # _auto_calibrate_thresholds (pooled High ~68% masks 1X2 High ~50%).
    _mkt_thresh = _MARKET_THRESHOLDS["1X2"]
    nc_thresh = _mkt_thresh["near_certain"]
    nc_margin = _mkt_thresh["near_certain_margin"]
    hi_thresh = _mkt_thresh["high"]
    hi_margin = _mkt_thresh["high_margin"]
    mh_thresh = _mkt_thresh["medium_high"]
    mh_margin = _mkt_thresh["medium_high_margin"]
    med_thresh = _mkt_thresh["medium"]
    med_margin = _mkt_thresh["medium_margin"]

    # ML ensemble agreement adjustment: high agreement → slightly lower thresholds
    # (easier to reach higher confidence), low agreement → raise thresholds
    _agree_adj = (ml_ensemble_agreement - 0.5) * 0.03  # ±1.5% max adjustment
    nc_thresh = max(0.55, nc_thresh - _agree_adj)
    hi_thresh = max(0.45, hi_thresh - _agree_adj)
    mh_thresh = max(0.35, mh_thresh - _agree_adj)

    # Draws are harder to predict — use tighter thresholds
    if top_pick == "Draw":
        draw_mh = _mkt_thresh["draw_medium_high"]
        draw_mh_margin = _mkt_thresh["draw_medium_high_margin"]
        draw_med = _mkt_thresh["draw_medium"]
        if top_prob >= draw_mh and margin >= draw_mh_margin:
            best_12_conf = "Medium-High"
        elif top_prob >= draw_med:
            best_12_conf = "Medium"
    else:
        # Calibrated thresholds for Home/Away win
        if top_prob >= nc_thresh and margin >= nc_margin:
            best_12_conf = "Near Certain"
        elif top_prob >= hi_thresh and margin >= hi_margin:
            best_12_conf = "High" if margin >= hi_margin else "Medium-High"
        elif top_prob >= mh_thresh:
            best_12_conf = "Medium-High" if margin >= mh_margin else "Medium"
        elif top_prob >= med_thresh and margin >= med_margin:
            best_12_conf = "Medium"

    _draw_risk_capped = False
    if top_pick != "Draw":
        _uncapped_conf = best_12_conf
        best_12_conf = _cap_conf_for_draw_risk(best_12_conf, p_draw, margin)
        _draw_risk_capped = best_12_conf != _uncapped_conf
        if _draw_risk_capped:
            reasoning.append(
                f"⚠ Draw risk: p_draw={p_draw:.0%} (top margin {margin:.0%}) "
                f"— confidence capped to {best_12_conf}"
            )

    # Volatility Capping: Reduce confidence for volatile leagues
    vol = profile.get("volatility", 0.1)
    if vol >= 0.25:
        # Strict cap at Medium-High for highly volatile leagues
        if best_12_conf in ("Near Certain", "High"):
            best_12_conf = "Medium-High"
    elif vol >= 0.15:
        if best_12_conf == "Near Certain":
            best_12_conf = "High"

    # League reliability damping for 1X2: only a measured *negative edge*
    # justifies a hard cap.  Raw hit rate cannot do this job — 40% is poor for
    # DC and ordinary for 1X2 — and an unmeasured competition is unknown, not
    # proven terrible.  Unknown gets the old cautious Medium-High ceiling.
    _ld_grade = _ld.get("grade", "unknown")
    _ld_edge = float(_ld.get("edge_pts", 0) or 0)
    if _ld_grade == "weak":
        if best_12_conf in ("Near Certain", "High", "Medium-High"):
            best_12_conf = "Medium"
    elif _ld_grade == "unknown":
        if best_12_conf in ("Near Certain", "High"):
            best_12_conf = "Medium-High"

    # Draw-specific cap: Draw is overpredicted everywhere.  Cap it when this
    # exact competition's picks actually land below the draw base rate.
    if top_pick == "Draw" and _ld_edge < -2:
        if best_12_conf == "Medium-High":
            best_12_conf = "Medium"

    if best_12_conf != "Low":
        best_12 = top_pick
        parts = [f"model {p_home:.0%}/{p_draw:.0%}/{p_away:.0%}", f"exp {exp_h:.1f}-{exp_a:.1f}"]
        if hp and ap:
            parts.append(f"pos {_ord(hp)}-{_ord(ap)}")
        # Add form summary
        h_form = data.get("home_form", "") or ""
        a_form = data.get("away_form", "") or ""
        if h_form:
            parts.append(f"H:{h_form[:6]}")
        if a_form:
            parts.append(f"A:{a_form[:6]}")
        best_12_reason = " ".join(parts)
        add("1X2", top_pick, best_12_conf, best_12_reason,
            model_prob={"Home win": p_home, "Draw": p_draw, "Away win": p_away}.get(top_pick))

    # Also consider Draw as a secondary candidate if it's close but not top
    if top_pick != "Draw":
        draw_conf = "Low"
        if p_draw >= 0.38:
            draw_conf = "Medium-High"
        elif p_draw >= 0.32:
            draw_conf = "Medium"
        elif p_draw >= 0.26:
            draw_conf = "Low"
        # Boost if margin is small (draw is competitive)
        if margin <= 0.10 and p_draw >= 0.30:
            if draw_conf == "Low":
                draw_conf = "Medium"
        # ── Draw overconfidence penalty ──
        # Draw is overpredicted when this exact competition's Draw picks land
        # below the measured draw base rate.  Raw league accuracy is not a
        # signal — 40% is ordinary for 1X2 and poor for DC.
        if float(_ld.get("edge_pts", 0) or 0) < -2 and draw_conf in ("Medium", "Medium-High"):
            draw_conf = "Low"
        if draw_conf != "Low":
            add("1X2", "Draw", draw_conf, f"model {p_draw:.0%} (close to top)", model_prob=p_draw)

    # Draw tendency signal: flag when Draw is close to primary 1X2 pick
    # ML draw feature importance weight: higher weight → more sensitive to draw signals
    _draw_weight = ml_signal_weights.get("draw", 1.0) if ml_signal_weights else 1.0
    _draw_tendency = False
    _draw_prob_adj = 0.28 - (_draw_weight - 1.0) * 0.05  # Adjust threshold
    _draw_margin_adj = 0.12 + (_draw_weight - 1.0) * 0.02
    if top_pick != "Draw" and p_draw >= _draw_prob_adj and margin <= _draw_margin_adj:
        _draw_tendency = True
        reasoning.append(f"⚠ Draw tendency: {p_draw:.0%} vs {top_pick} {top_prob:.0%} (margin {margin:.0%})")

    # ── Composite draw signal: multi-factor draw detection (conservative) ──
    _draw_factors = []
    h_form = data.get("home_form") or ""
    a_form = data.get("away_form") or ""
    h_d_count = sum(1 for c in h_form[:6] if c == "D")
    a_d_count = sum(1 for c in a_form[:6] if c == "D")

    # Venue stats for draw signal factors
    hh_gf = data.get("home_home_avg_goals_for")
    hh_ga = data.get("home_home_avg_goals_against")
    aa_gf = data.get("away_away_avg_goals_for")
    aa_ga = data.get("away_away_avg_goals_against")
    h_ou15 = data.get("home_over15_pct")

    # ── Skip draw factors when form/trans clearly favor a side ──
    _form_clearly_favors = abs(fsig) >= 0.25
    _trans_clearly_favors = abs(trans_signal) >= 0.30
    _model_clearly_favors = max(p_home, p_away) >= 0.48 and margin >= 0.12

    # Factor 1: Home team has ≥3 draws in recent form (raised from 2)
    if h_d_count >= 3:
        _draw_factors.append(f"H:{h_d_count}D")

    # Factor 2: Away team has ≥3 draws in recent form (raised from 2)
    if a_d_count >= 3:
        _draw_factors.append(f"A:{a_d_count}D")

    # Factor 3: Expected goals differential ≤ 0.3 (tightened from 0.5)
    exp_diff = abs(exp_h - exp_a)
    if exp_diff <= 0.3 and exp_h + exp_a > 0:
        _draw_factors.append(f"expΔ{exp_diff:.1f}")

    # Factor 4: Draw odds ≤ 2.8 (bookmaker signals draw — tightened from 3.0)
    draw_odds = data.get("odds_draw")
    if draw_odds and draw_odds <= 2.8:
        _draw_factors.append(f"odds{draw_odds:.1f}")

    # Factor 5: Form analysis signal is neutral (|signal| ≤ 0.15 — tightened from 0.2)
    if abs(fsig) <= 0.15:
        _draw_factors.append("form-neutral")

    # Factor 6: Transitive draw tendency (only when trans signal is weak)
    if _trans_analysis and _trans_analysis.get("draw_signal", 0) > 0.15:
        _draw_factors.append("trans-draw")

    # Factor 7: Both teams score ≤0.8 goals at venue (low-scoring game likely — tightened from 1.0)
    if hh_gf is not None and aa_gf is not None:
        if hh_gf <= 0.8 and aa_gf <= 0.8:
            _draw_factors.append("venue-low")

    # Factor 8: Home O15 rate < 50% (many low-scoring games — tightened from 60%)
    if h_ou15 is not None and h_ou15 < 50:
        _draw_factors.append(f"O15:{h_ou15}%")

    # Factor 9: Home BTTS rate < 40% (one team often fails to score — tightened from 45%)
    btts_h = data.get("home_btts_yes_pct")
    if btts_h is not None and btts_h < 40:
        _draw_factors.append(f"BTTS:{btts_h}%")

    # Factor 10: Home CS rate > 30% (home keeps clean sheets — tightened from 25%)
    cs_h = data.get("home_clean_sheets_pct")
    if cs_h is not None and cs_h > 30:
        _draw_factors.append(f"CS:{cs_h}%")

    # Remove draw factors when form/trans clearly favor a side
    if _form_clearly_favors or _trans_clearly_favors or _model_clearly_favors:
        # Only keep high-confidence draw factors (odds-based and venue-low)
        _draw_factors = [f for f in _draw_factors if f.startswith("odds") or f == "venue-low"]

    # Boost draw confidence when multiple factors align (reduced boost)
    p_draw_boosted = p_draw
    if len(_draw_factors) >= 3 and top_pick != "Draw":
        _draw_boost = min(len(_draw_factors) * 0.015, 0.04)  # More conservative
        p_draw_boosted = min(p_draw + _draw_boost, 0.52)
        # Upgrade Draw confidence only when boost is significant and many factors
        if len(_draw_factors) >= 4 and p_draw_boosted >= 0.40 and draw_conf == "Low":
            draw_conf = "Medium"
            candidates = [c for c in candidates if not (c["market"] == "1X2" and c["pick"] == "Draw")]
            add("1X2", "Draw", draw_conf, f"model {p_draw:.0%} ({'+'.join(_draw_factors)})", model_prob=p_draw_boosted)
        elif len(_draw_factors) >= 5 and p_draw_boosted >= 0.38:
            # Still allow upgrade if very strong factor count
            if draw_conf == "Low":
                draw_conf = "Medium"
                candidates = [c for c in candidates if not (c["market"] == "1X2" and c["pick"] == "Draw")]
                add("1X2", "Draw", draw_conf, f"model {p_draw:.0%} ({'+'.join(_draw_factors)})", model_prob=p_draw_boosted)
        reasoning.append(f"⚠ Draw signal ({len(_draw_factors)}f): {', '.join(_draw_factors)}")

    # ── Draw override: very conservative — only when model strongly agrees ──
    _draw_override = False
    _draw_override_reason = ""
    if len(_draw_factors) >= 7 and top_pick != "Draw":  # Even stricter
        # Require Draw to clearly dominate AND not be contradicted by form/trans
        _side_max = max(p_home, p_away)
        if (p_draw >= 0.48 and p_draw - _side_max >= 0.10  # Much tighter
            and not _form_clearly_favors and not _trans_clearly_favors):
            _draw_override = True
            _draw_override_reason = f"Draw signal override ({len(_draw_factors)}f, margin {margin:.0%})"

    if _draw_override:
        # Remove the current primary pick (Home/Away win) and any existing Draw candidate
        candidates = [c for c in candidates if not (c["market"] == "1X2" and c["pick"] == top_pick)]
        candidates = [c for c in candidates if not (c["market"] == "1X2" and c["pick"] == "Draw")]
        # Determine Draw override confidence based on boosted probability
        if p_draw_boosted >= 0.42:
            draw_override_conf = "Medium-High"
        elif p_draw_boosted >= 0.38:
            draw_override_conf = "Medium"
        else:
            draw_override_conf = "Medium"
        add("1X2", "Draw", draw_override_conf,
            f"model {p_draw:.0%} ({'+'.join(_draw_factors)})", model_prob=p_draw_boosted)
        reasoning.append(f"⚠ {_draw_override_reason}")
        # Update top_pick/top_prob for downstream logic (DC, DNB, etc.)
        top_pick = "Draw"
        top_prob = p_draw
        margin = 0.0  # Draw is now the reference
        _draw_tendency = True  # Ensure backup pick logic activates

    # Always show all three 1X2 outcomes (home/draw/away) regardless of probability
    # NOTE: 1X2 is historically the weakest market (~36% accuracy even at High
    # confidence). These display thresholds are tightened to prevent secondary
    # 1X2 picks from inflating to Medium-High on weak signals. Only the MAIN
    # 1X2 pick (above) uses the per-market calibrated thresholds.
    existing_12 = {(c['market'], c['pick']) for c in candidates if c['market'] == '1X2'}
    for outcome_name, outcome_prob in [("Home win", p_home), ("Draw", p_draw), ("Away win", p_away)]:
        if ("1X2", outcome_name) not in existing_12:
            if outcome_prob >= 0.55:
                cnf = "Medium-High"  # Never "High" for secondary 1X2 — 1X2 High is only ~50%
            elif outcome_prob >= 0.40:
                cnf = "Medium"
            else:
                cnf = "Low"
            candidates.append({
                "market": "1X2", "pick": outcome_name,
                "confidence": cnf, "rank": 99,
                "reason": "", "model_prob": outcome_prob,
                "implied_prob": None, "value_ratio": None,
                "_always_show": True,
            })

    # ── Data quality assessment (used by DC and DNB) ──
    data_quality = 1.0
    missing_data = 0
    if not data.get("home_pos") or not data.get("away_pos"):
        missing_data += 1
    if not data.get("home_avg_goals_for") or not data.get("away_avg_goals_for"):
        missing_data += 1
    hf_len = sum(1 for c in (data.get("home_form") or "") if c in "WDL")
    af_len = sum(1 for c in (data.get("away_form") or "") if c in "WDL")
    if hf_len < 4 or af_len < 4:
        missing_data += 1
    if missing_data >= 2:
        data_quality = 0.85
    elif missing_data == 1:
        data_quality = 0.92
    # Blend with ML feature quality score (ML sees more data dimensions)
    if ml_feature_quality < 1.0:
        data_quality = data_quality * 0.7 + ml_feature_quality * 0.3

    # ── Draw No Bet (derived from 1X2) — volatility-gated ──
    # DNB is historically the WEAKEST market (Near Certain = 25.8%, worse than
    # random). Never assign Near Certain or High; cap at Medium-High even on
    # strong signals, because 1X2 side confidence (which DNB inherits) is
    # unreliable to begin with and DNB removes the draw safety net.
    dnb_home_conf = "Low"
    dnb_away_conf = "Low"
    if vol < 0.25:
        if p_home > p_away + 0.08:
            if top_prob >= 0.55 and best_12_conf in ("Near Certain", "High"):
                dnb_home_conf = "Medium-High"  # capped from best_12_conf
            elif top_prob >= 0.50:
                dnb_home_conf = "Medium"
            elif top_prob >= 0.46:
                dnb_home_conf = "Medium"
        elif p_away > p_home + 0.10:  # Away DNB needs bigger margin
            if top_prob >= 0.58 and best_12_conf in ("Near Certain", "High"):
                dnb_away_conf = "Medium-High"  # capped from best_12_conf
            elif top_prob >= 0.52:
                dnb_away_conf = "Medium"
            elif top_prob >= 0.48:
                dnb_away_conf = "Medium"

    # Data quality penalty for DNB: downgrade when key data missing
    if missing_data >= 2:
        if dnb_home_conf == "High": dnb_home_conf = "Medium-High"
        if dnb_away_conf == "High": dnb_away_conf = "Medium-High"
    elif missing_data == 1:
        if dnb_home_conf == "Near Certain": dnb_home_conf = "High"
        if dnb_away_conf == "Near Certain": dnb_away_conf = "High"

    # Volatility capping for DNB
    if vol >= 0.20:
        if dnb_home_conf in ("Near Certain", "High"): dnb_home_conf = "Medium-High"
        if dnb_away_conf != "Low": dnb_away_conf = "Medium"  # Skip away DNB in moderate-high vol
    elif vol >= 0.15:
        if dnb_home_conf == "Near Certain": dnb_home_conf = "High"
        if dnb_away_conf == "Near Certain": dnb_away_conf = "High"
        if dnb_away_conf == "Medium-High": dnb_away_conf = "Medium"

    # DNB-specific odds floor: require minimum odds for any DNB pick
    dnb_odds_home = data.get("odds_home")
    dnb_odds_away = data.get("odds_away")
    if dnb_home_conf != "Low" and dnb_odds_home and dnb_odds_home < 1.40:
        dnb_home_conf = "Low"
    if dnb_away_conf != "Low" and dnb_odds_away and dnb_odds_away < 1.45:
        dnb_away_conf = "Low"

    dnb_denom_h = p_home + p_draw
    dnb_denom_a = p_away + p_draw
    if dnb_home_conf != "Low":
        add("DNB", "Home", dnb_home_conf, "derived from model",
            model_prob=_market_calibrate("DNB", (p_home / dnb_denom_h) if dnb_denom_h > 0 else None))
    if dnb_away_conf != "Low":
        add("DNB", "Away", dnb_away_conf, "derived from model",
            model_prob=_market_calibrate("DNB", (p_away / dnb_denom_a) if dnb_denom_a > 0 else None))

    # ── Double Chance (derived from 1X2) — tightened thresholds ──
    # DC is historically strong (~85% accuracy). Support Near Certain/High labels
    # when the combined probability is very high, but require genuine strength.
    # data_quality and missing_data computed above (before DNB)
    dc_threshold = 0.72 / data_quality  # raise threshold when data is poor

    if p_home + p_draw > dc_threshold:
        dc_prob = (p_home + p_draw) * data_quality
        if dc_prob > 0.92:
            dc_conf = "Near Certain"
        elif dc_prob > 0.86:
            dc_conf = "High"
        elif dc_prob > 0.82:
            dc_conf = "Medium-High"
        else:
            dc_conf = "Medium"
        add("DC", "1X", dc_conf, "derived from model",
            model_prob=dc_prob)
    if p_away + p_draw > dc_threshold:
        dc_prob = (p_away + p_draw) * data_quality
        if dc_prob > 0.92:
            dc_conf = "Near Certain"
        elif dc_prob > 0.86:
            dc_conf = "High"
        elif dc_prob > 0.82:
            dc_conf = "Medium-High"
        else:
            dc_conf = "Medium"
        add("DC", "X2", dc_conf, "derived from model",
            model_prob=dc_prob)
    # '12' only in low-draw leagues with strong separation
    if p_home + p_away > 0.86 and p_draw < 0.22:
        dc_prob = (p_home + p_away) * data_quality
        if dc_prob > 0.95:
            dc_conf = "Near Certain"
        elif dc_prob > 0.90:
            dc_conf = "High"
        elif dc_prob > 0.86:
            dc_conf = "Medium-High"
        else:
            dc_conf = "Medium"
        add("DC", "12", dc_conf, "derived from model",
            model_prob=dc_prob)

    # ── First-Half 3-Way (1H) — Poisson on expected first-half goals ──
    # Derives 1H expected goals from full-match xG scaled by the historical
    # first-half share (HT goals ÷ FT goals, from matches with HT scores).
    # First-half outcomes are structurally draw-heavy and rarely reach 50%,
    # so the dedicated looser "1H" threshold profile is used and confidence is
    # capped at Medium-High until accuracy data accumulates.
    _h1_exp_h = exp_h * _first_half_shares(league_key)[0]
    _h1_exp_a = exp_a * _first_half_shares(league_key)[1]
    _h1_probs = [("Home win", prob_home_win(_h1_exp_h, _h1_exp_a)),
                 ("Draw", prob_draw(_h1_exp_h, _h1_exp_a)),
                 ("Away win", prob_away_win(_h1_exp_h, _h1_exp_a))]
    _h1_total = sum(_p for _, _p in _h1_probs)
    _h1_pick_v, _h1_prob = max(_h1_probs, key=lambda x: x[1])
    _h1_second = sorted((_p for _, _p in _h1_probs), reverse=True)[1]
    if _h1_total > 0:
        _h1_prob /= _h1_total
        _h1_second /= _h1_total
    _h1_margin = _h1_prob - _h1_second
    # First-half draws are more common than top-skill Poisson suggests — a
    # mild floor keeps the draw from being routinely wiped by a small edge.
    if _h1_pick_v != "Draw":
        _h1_draw_p = dict(_h1_probs)["Draw"] / (_h1_total if _h1_total > 0 else 1.0)
        if _h1_draw_p < 0.27:
            _diff = (0.27 - _h1_draw_p) * 0.5
            _h1_prob = max(_h1_prob - _diff, 0.0)
            _h1_margin = max(_h1_margin - _diff, 0.0)
    _1h_th = _MARKET_THRESHOLDS["1H"]
    _h1_conf = "Low"
    # ── 1H Draw suppression ──
    # Measured over 86 scored HT rows: 1H Draw is at base rate with no
    # provable edge. Never promote above Low — it loses ~85% of the time
    # in low-quality leagues where most predictions land.
    if _h1_pick_v == "Draw":
        _h1_conf = "Low"  # Hard cap: 1H Draw never exceeds Low confidence
    else:
        if _h1_prob >= _1h_th["near_certain"] and _h1_margin >= _1h_th["near_certain_margin"]:
            _h1_conf = "Near Certain"
        elif _h1_prob >= _1h_th["high"] and _h1_margin >= _1h_th["high_margin"]:
            _h1_conf = "High"
        elif _h1_prob >= _1h_th["medium_high"] and _h1_margin >= _1h_th["medium_high_margin"]:
            _h1_conf = "Medium-High"
        elif _h1_prob >= _1h_th["medium"] and _h1_margin >= _1h_th["medium_margin"]:
            _h1_conf = "Medium"
    if _h1_conf in ("Near Certain", "High"):
        _h1_conf = "Medium-High"
    # Always emit a 1H (first-half 3-way) pick so every match shows a
    # half-time prediction. Confidence stays honest (Draw is hard-capped to
    # Low; edges below the Medium threshold remain Low) — the reliable report
    # still labels 1H buckets HELD until the HT backfill gives them >=
    # min_samples, so gated outputs won't promote weak 1H picks.
    # Measured on the 192 1H rows that carry HT scores: 40.6% against a
    # 41.1% HT-Draw base — at base rate, not above it.
    add("1H", _h1_pick_v, _h1_conf,
        f"first-half model {_h1_prob:.0%} vs {_h1_second:.0%} "
        f"(1H exp {_h1_exp_h:.2f}-{_h1_exp_a:.2f}, conf: {_h1_conf})",
        model_prob=_h1_prob)

    # ── O/U Multi-threshold (model-driven) — 0.5 is too trivial to include ──
    # ML ensemble O/U probability (for 2.5 threshold) — used as blending signal.
    # Per-line heads (Over 1.5 / Over 3.5, trained directly on those targets)
    # replace the one-size-fits-all 2.5 signal where available — a 2.5 head
    # dragged to the 1.5/3.5 lines with fixed 0.15/0.25 weights was the
    # structural cause of the worst small-league O/U buckets.
    ml_ou_signal = p_over  # ensemble-blended P(Over 2.5)
    _ml_line_signal = {2.5: ml_ou_signal}
    if _ml_from_ensemble:
        # The 2.5 head is the primary O/U ensemble; expose it through the same
        # per-line interface as 1.5/3.5 so every line is handled uniformly.
        _s25 = _ml_from_ensemble.get("ml_prob_over25")
        if _s25 is not None:
            _ml_line_signal[2.5] = _s25
        _s15 = _ml_from_ensemble.get("ml_prob_over15")
        _s35 = _ml_from_ensemble.get("ml_prob_over35")
        if _s15 is not None:
            _ml_line_signal[1.5] = _s15
        if _s35 is not None:
            _ml_line_signal[3.5] = _s35
    _prev_p_o = 1.0  # For monotonicity: P(O1.5) >= P(O2.5) >= P(O3.5)
    for thresh, label_u, label_o in [(1.5, "Under 1.5", "Over 1.5"),
                                      (2.5, "Under 2.5", "Over 2.5"),
                                      (3.5, "Under 3.5", "Over 3.5")]:
        p_o_poisson = prob_over(*_ou_exp(exp_h, exp_a), thresh)
        # Blend Poisson with ML signal. A dedicated per-line head earns a
        # full 0.35 weight (same as the 2.5 line); without one, fall back to
        # the old indirect 2.5-signal weights.
        if thresh in _ml_line_signal and thresh != 2.5:
            ml_w = 0.35
        elif thresh == 2.5:
            ml_w = 0.35
        elif thresh == 1.5:
            ml_w = 0.15
        else:  # 3.5
            ml_w = 0.25
        p_o = p_o_poisson * (1 - ml_w) + _ml_line_signal.get(thresh, ml_ou_signal) * ml_w
        # Enforce monotonicity: P(Over i) <= P(Over i-1) (non-increasing)
        p_o = min(p_o, _prev_p_o)
        _prev_p_o = p_o
        p_u = 1.0 - p_o

        # Use deviation from the market's base rate as signal (not 50% — wide
        # markets like Under 3.5 are naturally ~80% likely)
        value_o = p_o - pick_base_rate(base_rates, "O/U", label_o)
        value_u = p_u - pick_base_rate(base_rates, "O/U", label_u)

        # Value-based direction: emit whichever side has positive edge vs the
        # league base rate. (The old `p_o > p_u` gate silently required the
        # Over side to pass 50%, which capped the model at Under 3.5 — Over 3.5
        # never appeared between its 31% base rate and 50%.)
        if value_o > 0:
            ou_pick = label_o
            ou_val = value_o
        elif value_u > 0:
            ou_pick = label_u
            ou_val = value_u
        else:
            continue

        if ou_val > 0.45:
            ou_conf = "Near Certain"
        elif ou_val > 0.35:
            ou_conf = "High"
        elif ou_val > 0.18:
            ou_conf = "Medium-High"
        elif ou_val > 0.10:
            ou_conf = "Medium"
        else:
            ou_conf = "Low"

        # Volatility capping for O/U
        if vol >= 0.25 and ou_conf in ("Near Certain", "High"):
            ou_conf = "Medium-High"
        elif vol >= 0.15 and ou_conf == "Near Certain":
            ou_conf = "High"

        # League-reliability damping: unreliable leagues over-predict goals,
        # so cap O/U confidence regardless of the model's certainty.
        if _rel_by_market["O/U"] < 1.0:
            _max_conf = "Medium" if _rel_by_market["O/U"] < 0.5 else "Medium-High"
            if CONF_RANK.get(ou_conf, 99) < CONF_RANK[_max_conf]:
                ou_conf = _max_conf

        # Under 3.5 expected-goals gate — prevent overconfident picks when exp goals are marginal
        if thresh == 3.5 and "Under" in ou_pick:
            if exp_total > 3.5:
                ou_conf = "Low"  # Too many expected goals for Under 3.5
            elif exp_total > 3.2:
                if CONF_RANK.get(ou_conf, 99) < CONF_RANK["Medium-High"]:
                    ou_conf = "Medium-High"

        # Cap O/U 1.5 — too many 1-0/0-0 results even with high exp goals
        if thresh == 1.5:
            if CONF_RANK.get(ou_conf, 99) < CONF_RANK["Medium-High"]:
                ou_conf = "Medium-High"

        # Calibration: O1.5 needs sufficient expected goals to be reliable
        if thresh == 1.5 and "Over" in ou_pick:
            if exp_total < 2.5:
                ou_conf = "Low"  # Not enough expected goals to trust
            elif exp_total < 3.0:
                ou_conf = "Medium" if CONF_RANK.get(ou_conf, 99) < CONF_RANK["Medium"] else ou_conf
            # League-based cap for high u25_rate (many under-2.5 matches)
            if profile.get("u25_rate", 0.5) > 0.55:
                if CONF_RANK.get(ou_conf, 99) < CONF_RANK["Medium"]:
                    ou_conf = "Medium"
            # Women's football: naturally lower scoring, cap at Medium
            if profile.get("avg_goals", 3) < 2.2:
                if CONF_RANK.get(ou_conf, 99) < CONF_RANK["Medium"]:
                    ou_conf = "Medium"

        if thresh == 2.5 and "Under" in ou_pick and profile["u25_rate"] > 0.65:
            ou_conf = "High" if profile["u25_rate"] > 0.75 else "Medium-High"
            if vol >= 0.25: ou_conf = "Medium-High"
            ou_val = max(ou_val, 0.3)

        # Cap O/U 2.5 Over — too many 1-0/2-0 results even with high exp goals
        if thresh == 2.5 and "Over" in ou_pick:
            if CONF_RANK.get(ou_conf, 99) < CONF_RANK["Medium"]:
                ou_conf = "Medium"

        # Forebet O/U % cross-check — adjust confidence when Forebet disagrees
        if thresh == 1.5:
            fb_over = data.get("forebet_over25_pct")  # Forebet gives O25 not O15
            fb_under = data.get("forebet_under25_pct")
        else:
            # Use venue-specific O/U % from stats section as Forebet-style signal
            fb_over = data.get(f"{'home' if 'Over' in ou_pick else 'away'}_over{int(thresh)}_pct")
            fb_under = data.get(f"{'home' if 'Under' in ou_pick else 'away'}_under{int(thresh)}_pct")
        fb_ou_diff = 0.0
        if fb_over is not None and fb_under is not None:
            fb_ou_diff = (fb_over - fb_under) / 100.0 if "Over" in ou_pick else (fb_under - fb_over) / 100.0
            # If Forebet is neutral (40-60 range), cap our confidence
            if abs(fb_ou_diff) < 0.15 and ou_conf in ("Near Certain", "High"):
                ou_conf = "Medium-High"
            # If Forebet strongly agrees (>20% edge), boost
            if fb_ou_diff > 0.20 and ou_conf == "Medium":
                ou_conf = "Medium-High"

        # Venue-specific O/U % cross-check
        home_ou_pct = data.get(f"home_over{int(thresh)}_pct")
        away_ou_pct = data.get(f"away_over{int(thresh)}_pct")
        if home_ou_pct is not None and away_ou_pct is not None:
            combined_ou_avg = (home_ou_pct + away_ou_pct) / 2.0
            if "Over" in ou_pick and combined_ou_avg < 40:
                if CONF_RANK.get(ou_conf, 99) > CONF_RANK["Medium"]:
                    ou_conf = "Medium"
            elif "Under" in ou_pick and combined_ou_avg > (50 if thresh == 3.5 else 60):
                if CONF_RANK.get(ou_conf, 99) > CONF_RANK["Medium"]:
                    ou_conf = "Medium"

        # Common opponent O/U boost: if matches against shared opponents had high scoring
        if thresh == 2.5 and _scoring_analysis["over25_rate"] >= 0.7:
            # High O2.5 rate against common opponents → boost Over confidence
            if "Over" in ou_pick and ou_conf in ("Medium", "Medium-High"):
                ou_conf = "Medium-High" if ou_conf == "Medium" else "High"
        elif thresh == 2.5 and _scoring_analysis["over25_rate"] <= 0.3 and _scoring_analysis["over25_rate"] > 0:
            # Low O2.5 rate against common opponents → boost Under confidence
            if "Under" in ou_pick and ou_conf in ("Medium", "Medium-High"):
                ou_conf = "Medium-High" if ou_conf == "Medium" else "High"

        if ou_conf != "Low":
            ou_reason = f"exp goals {exp_total:.1f} model {p_o:.0%}o/{p_u:.0%}u"
            # Add venue goal stats
            hh_gf = data.get("home_home_avg_goals_for")
            aa_gf = data.get("away_away_avg_goals_for")
            if hh_gf is not None and aa_gf is not None:
                ou_reason += f" vG:{hh_gf:.1f}-{aa_gf:.1f}"
            # Append Forebet agreement indicator
            if fb_over is not None and abs(fb_ou_diff) >= 0.15:
                ou_reason += f" fb{'✓' if fb_ou_diff > 0 else '✗'}"
            # Per-line isotonic calibration on the EMITTED probability. The maps
            # are fit on emitted picks (both sides reconstructed to P(Over)), so
            # they describe how the displayed pick probability actually lands —
            # applying them to the internal pre-value signal would double-count
            # the value-vs-base-rate edge. The next refit sees calibrated display
            # probs and converges toward identity, which is the fixed point we want.
            _mp_ou = p_o if "Over" in ou_pick else p_u
            _mp_cal = _outcome_calibrate_ou_line(
                thresh, _mp_ou if "Over" in ou_pick else 1.0 - _mp_ou)
            if _mp_cal is not None:
                _mp_ou = _mp_cal if "Over" in ou_pick else 1.0 - _mp_cal
            add("O/U", ou_pick, ou_conf, ou_reason, model_prob=_mp_ou)

    # ── High O/U lines (4.5 / 5.5) — Over side only ──
    # 3.5 was the model's ceiling, so games expected to score 4+ had no market.
    # Emit the Over side of wider lines when the model carries positive edge vs
    # the league base rate; Under 4.5/5.5 add nothing over Under 3.5.
    for thresh in (4.5, 5.5):
        _oe_h, _oe_a = _ou_exp(exp_h, exp_a)
        p_o_high = prob_over(_oe_h, _oe_a, thresh)
        val_o_high = p_o_high - pick_base_rate(base_rates, "O/U", f"Over {thresh}")
        if val_o_high <= 0:
            continue
        if val_o_high > 0.45: high_conf = "Near Certain"
        elif val_o_high > 0.35: high_conf = "High"
        elif val_o_high > 0.18: high_conf = "Medium-High"
        elif val_o_high > 0.10: high_conf = "Medium"
        else: high_conf = "Low"
        if _rel_by_market["O/U"] < 1.0:
            _max_conf = "Medium" if _rel_by_market["O/U"] < 0.5 else "Medium-High"
            if CONF_RANK.get(high_conf, 99) < CONF_RANK[_max_conf]:
                high_conf = _max_conf
        if not _high_line_measured(f"Over {thresh}", high_conf):
            reasoning.append(f"⚠ Over {thresh} held: no measured edge in history")
            continue
        add("O/U", f"Over {thresh}", high_conf,
            f"exp goals {exp_total:.1f} model {p_o_high:.0%}o",
            model_prob=p_o_high)

    # ── BTTS (blended: Poisson + Forebet match-level + team rates) ──
    dc_rho = profile.get("dixon_coles_rho", -0.12)
    p_btss_poisson = prob_btts(exp_h, exp_a, rho=dc_rho)

    # Collect BTTS signals from multiple sources
    # Match-level Forebet BTTS forecast — the primary independent signal
    # (validated: FB match BTTS ≥69.5% → ~72-75% actual; <60% → ~50-60%).
    fb_match_btts = data.get("forebet_btts_yes_pct")
    # Individual team BTTS rates (secondary — team stats, not the match forecast)
    h_team_btts = data.get("home_btts_yes_pct")
    a_team_btts = data.get("away_btts_yes_pct")
    if h_team_btts is not None and a_team_btts is not None:
        team_avg_btts = ((h_team_btts or 0) + (a_team_btts or 0)) / 200.0
    else:
        team_avg_btts = None

    # Start with Poisson
    p_btss = p_btss_poisson

    # Forebet match-level BTTS (high quality signal) — dominant when present
    if fb_match_btts is not None:
        p_btss = p_btss_poisson * 0.50 + (fb_match_btts / 100.0) * 0.50
    elif team_avg_btts is not None:
        # No match-level forecast → fall back to both teams' BTTS rates
        p_btss = p_btss_poisson * 0.55 + team_avg_btts * 0.45

    # Team-level BTTS rates as a secondary factor only (can't override Forebet)
    if fb_match_btts is not None and team_avg_btts is not None:
        p_btss = p_btss * 0.85 + team_avg_btts * 0.15

    # Common opponent BTTS boost: if both teams scored consistently against shared opponents
    if _scoring_analysis["btts_rate"] >= 0.7:
        # High BTTS rate against common opponents → boost BTTS YES probability
        btts_boost = (_scoring_analysis["btts_rate"] - 0.5) * 0.15  # Max 7.5% boost
        p_btss = min(p_btss + btts_boost, 0.95)
    elif _scoring_analysis["btts_rate"] <= 0.3 and _scoring_analysis["btts_rate"] > 0:
        # Low BTTS rate against common opponents → boost BTTS NO probability
        btts_no_boost = (0.5 - _scoring_analysis["btts_rate"]) * 0.10
        p_btss = max(p_btss - btts_no_boost, 0.05)

    # BTTS deliberately has no isotonic map: on clean canonical rows its
    # measured Yes rate sits at its base rate, and a refit map made it
    # worse out-of-sample (see AGENTS.md).
    p_btn = 1.0 - p_btss

    # ── Blend the trained BTTS head (when the ML model carries one) ──
    # BTTS used to be Poisson+Forebet only, which over-predicted BTTS No in
    # small leagues (Peru 62%, Argentina Nacional B 55% overconfident buckets).
    _ml_btts_head = None
    if _ml_from_ensemble and _ml_from_ensemble.get("ml_prob_btts_yes") is not None:
        _ml_btts_head = _ml_from_ensemble["ml_prob_btts_yes"]
        p_btss = p_btss * 0.70 + _ml_btts_head * 0.30
        p_btn = 1.0 - p_btss

    # ── League reliability damping on BTTS (per-market factor, same as O/U) ──
    if _rel_by_market["BTTS"] < 1.0:
        p_btss = p_btss * _rel_by_market["BTTS"] + 0.5 * (1 - _rel_by_market["BTTS"])
        p_btn = 1.0 - p_btss

    # ── BTTS Yes agreement: emit only where the ML model also leans Yes.
    # Reuse the ML prediction already produced by ensemble_predict
    # (_ml_from_ensemble) instead of running predict_from_row a second time.
    _ml_agreement = (analyze_ml_only(data, main_btts_yes=p_btss,
                                     ml_pred=_ml_from_ensemble or None)
                     if use_ml else None)
    _ml_btts_yes = _ml_btts_head
    if _ml_btts_yes is None and _ml_agreement:
        _ml_btts_yes = (((_ml_agreement.get("_ml_odds") or {}).get("ml_btts") or {})
                        .get("probs", {}).get("yes"))

    value_yes = p_btss - pick_base_rate(base_rates, "BTTS", "Yes")
    value_no = p_btn - pick_base_rate(base_rates, "BTTS", "No")

    # Higher threshold for YES (was 0.08) to reduce false positives, plus a
    # two-model agreement requirement (ML must also lean Yes >=52%).
    if (value_yes > 0.10 and value_yes >= value_no
            and (not use_ml or (_ml_btts_yes is not None and _ml_btts_yes >= 0.52))):
        btss_conf = conv_label(50 + int(value_yes * 80))
        if vol >= 0.25 and btss_conf in ("Near Certain", "High"): btss_conf = "Medium-High"
        elif vol >= 0.15 and btss_conf == "Near Certain": btss_conf = "High"
        if profile.get("avg_goals", 2.8) < 2.5 and btss_conf in ("Near Certain", "High"):
            btss_conf = "Medium-High"
        # League-reliability damping (same logic as O/U, per-market factor)
        if _rel_by_market["BTTS"] < 1.0:
            _max_conf = "Medium" if _rel_by_market["BTTS"] < 0.5 else "Medium-High"
            if CONF_RANK.get(btss_conf, 99) < CONF_RANK[_max_conf]:
                btss_conf = _max_conf
        btss_reason = f"blended {p_btss:.0%}y/{p_btn:.0%}n"
        if _ml_btts_yes is not None:
            btss_reason += f" ml{_ml_btts_yes:.0%}"
        if fb_match_btts is not None:
            btss_reason += f" fb{fb_match_btts:.0f}%"
        add("BTTS", "Yes", btss_conf, btss_reason, model_prob=p_btss)
    elif value_no > 0.14 and p_btn >= 0.58:
        # BTTS No is historically -EV (backtest ~45% hit). Only emit on a
        # strong signal and cap confidence so it stays a backup pick.
        btss_conf = "Medium"
        btss_reason = f"blended {p_btss:.0%}y/{p_btn:.0%}n"
        if fb_match_btts is not None:
            btss_reason += f" fb{fb_match_btts:.0f}%"
        add("BTTS", "No", btss_conf, btss_reason, model_prob=p_btn)

    # ── O/U 2.5 reconciliation: when the two models disagree on direction,
    # flip to the ML model's direction. Measured on settled matches: when the
    # models split on O/U 2.5 the main pick hit only 16.7%, while the ML's
    # opposite pick hit 83% — the ML contradiction is a genuine signal, so its
    # direction wins the tie (floor 0.52, same as the BTTS agreement gate).
    _ou_flipped = False
    if _ml_agreement:
        _ml_ou25 = next((p for p in _ml_agreement.get("all_picks", [])
                         if p.get("market") == "O/U" and str(p.get("pick", "")).endswith("2.5")), None)
        if _ml_ou25 and _ml_ou25.get("model_prob") and _ml_ou25["model_prob"] >= 0.52:
            _ml_dir = "Under" if "Under" in _ml_ou25["pick"] else "Over"
            _ml_prob = _ml_ou25["model_prob"]
            for _c in candidates:
                if _c.get("market") == "O/U" and str(_c.get("pick", "")).endswith("2.5"):
                    _c_dir = "Under" if "Under" in _c["pick"] else "Over"
                    if _c_dir == _ml_dir:
                        continue
                    _c["pick"] = _ml_ou25["pick"]
                    _c["model_prob"] = _ml_prob
                    _c["implied_prob"] = (1.0 / _pick_odds("O/U", _c["pick"])
                                          if (_pick_odds("O/U", _c["pick"]) or 0) > 1.0 else None)
                    _c["value_ratio"] = (_ml_prob / _c["implied_prob"]
                                         if _c["implied_prob"] else None)
                    _flip_val = _ml_prob - pick_base_rate(base_rates, "O/U", _c["pick"])
                    if _flip_val > 0.45: _c["confidence"] = "Near Certain"
                    elif _flip_val > 0.35: _c["confidence"] = "High"
                    elif _flip_val > 0.18: _c["confidence"] = "Medium-High"
                    elif _flip_val > 0.10: _c["confidence"] = "Medium"
                    else: _c["confidence"] = "Low"
                    if _rel_by_market["O/U"] < 1.0:
                        _max_conf = "Medium" if _rel_by_market["O/U"] < 0.5 else "Medium-High"
                        if CONF_RANK.get(_c["confidence"], 99) < CONF_RANK[_max_conf]:
                            _c["confidence"] = _max_conf
                    _c["rank"] = CONF_RANK.get(_c["confidence"], 99)
                    _c["reason"] = (f"ML disagreement → flipped to {_ml_ou25['pick']} "
                                    f"(ML {_ml_prob:.0%}, main {_c_dir})")
                    _c["_ml_flipped"] = True
                    _ou_flipped = True
    if _ou_flipped:
        method_parts.append("ou-flip")

    # ── Suppress combined picks (e.g. "1 and NO") when favorite odds are low ──
    for c in candidates:
        pick_str = c.get("pick", "")
        if " and " in pick_str:
            c_odds = _pick_odds(c["market"], pick_str)
            if c_odds and c_odds < 1.30:
                c["confidence"] = "Low"

    # ── Rank candidates and pick primary ──
    # Coverage: how many 1X2 outcomes does each pick cover?
    # DC 1X covers Home+Draw, DC X2 covers Away+Draw, DC 12 covers Home+Away
    # O/U covers all outcomes (it's goal-based, not result-based)
    # DNB covers 1 outcome (Home or Away)
    # 1X2 covers 1 outcome
    COVERAGE = {
        ("DC", "1X"): 2, ("DC", "X2"): 2, ("DC", "12"): 2,
        ("O/U", "Over 1.5"): 3, ("O/U", "Under 1.5"): 3,
        ("O/U", "Over 2.5"): 3, ("O/U", "Under 2.5"): 3,
        ("O/U", "Over 3.5"): 3, ("O/U", "Under 3.5"): 3,
        ("BTTS", "Yes"): 3, ("BTTS", "No"): 3,
        ("DNB", "Home"): 1, ("DNB", "Away"): 1,
        ("1X2", "Home win"): 1, ("1X2", "Draw"): 1, ("1X2", "Away win"): 1,
        ("1H", "Home win"): 1, ("1H", "Draw"): 1, ("1H", "Away win"): 1,
    }
    for c in candidates:
        c["coverage"] = COVERAGE.get((c["market"], c["pick"]), 1)

    # ── Holistic synthesis ──
    # Fuse every match signal (model probs, market edge, component agreement,
    # uncertainty, draw tendency, coverage) into one decision value per
    # candidate, then re-rank. This replaces the old isolated confidence sort
    # so picks are chosen on the whole picture, not one threshold at a time.
    try:
        from synthesis import (
            synthesize, build_synthesis_rationale, context_from_pred,
        )
        _synth_ctx = context_from_pred(
            pred={},  # not used; fields passed explicitly below
            data=data, vol=vol, form_signal=fsig,
            trans_signal=trans_signal, draw_tendency=_draw_tendency,
            draw_factors=len(_draw_factors), top_pick=top_pick, margin=margin,
            league_reliability=league_reliability,
            ml_dir=None,
            draw_bias_suppressed=(_form_clearly_favors or _trans_clearly_favors or _model_clearly_favors),
            away_win_boosted=(fsig > 0.20),
        )
        # inject the computed 1X2 probs + exp goals directly (pred dict is empty)
        _synth_ctx.p_home, _synth_ctx.p_draw, _synth_ctx.p_away = p_home, p_draw, p_away
        _synth_ctx.exp_h, _synth_ctx.exp_a = exp_h, exp_a
        _synth_ctx.p_over25, _synth_ctx.p_under25 = p_over, p_under
        _synth_ctx.p_btts_yes, _synth_ctx.p_btts_no = p_btss, p_btn
        p_1x, p_x2, p_12 = p_home + p_draw, p_draw + p_away, p_home + p_away
        _synth_ctx.p_1x, _synth_ctx.p_x2, _synth_ctx.p_12 = p_1x, p_x2, p_12
        candidates = synthesize(_synth_ctx, candidates)
        _synth_rationale = build_synthesis_rationale(_synth_ctx, candidates, candidates[0])
        from synthesis import component_agreement
        _synth_consensus, _synth_n_sources = component_agreement(_synth_ctx)
        method_parts.append("synthesis")

        # ── Dynamic market selection: boost/penalize by measured edge ──
        _rr_ledger = None
        try:
            import reliable_report as _rrm
            _rr_ledger = _rrm.load_ledger()
        except Exception:
            _rr_ledger = None
        for c in candidates:
            _acc = _league_mkt_acc.get(c["market"], {})
            if _acc.get("total", 0) >= 5:
                dv = c.get("decision_value", 0)
                edge = float(_acc.get("edge_pts", 0) or 0)
                if edge >= 10:
                    c["decision_value"] = dv + 0.05
                elif edge >= 5:
                    c["decision_value"] = dv + 0.03
                elif edge <= -5:
                    c["decision_value"] = dv - 0.03
                c["league_mkt_edge"] = edge
            # A HELD bucket has too little resolved history to be vouched for;
            # rank it below measurable candidates so an unmeasurable pick
            # cannot win synthesis on model confidence alone.
            if _rr_ledger is not None:
                _ct = _rrm.classify_pick(c.get("pick") or "",
                                         c.get("confidence") or "",
                                         _rr_ledger,
                                         market=c.get("market"))["tier"]
                if _ct == _rrm.TIER_HELD:
                    c["decision_value"] = c.get("decision_value", 0) - 0.10
                    c["unmeasured_bucket"] = True
        # Re-rank after boost
        non_show_temp = [c for c in candidates if not c.get('_always_show')]
        non_show_temp.sort(key=lambda c: c.get("decision_value", 0), reverse=True)
        if non_show_temp:
            candidates = non_show_temp + [c for c in candidates if c.get('_always_show')]
    except Exception as _syn_err:
        # Fallback: keep the legacy score so the model still produces picks
        for c in candidates:
            cov_bonus = (c["coverage"] - 1) * 0.5
            if _draw_tendency and c["market"] != "1X2":
                cov_bonus *= 0.5
            c["score"] = c["rank"] - cov_bonus - (c.get("model_prob") or 0) * 2
        candidates.sort(key=lambda c: c["score"])
        _synth_rationale = f"(synthesis unavailable: {_syn_err})"

    if "p_1x" not in dir():
        p_1x, p_x2, p_12 = p_home + p_draw, p_draw + p_away, p_home + p_away

    non_show = [c for c in candidates if not c.get('_always_show')]
    primary = non_show[0] if non_show else candidates[0] if candidates else {"market": "1X2", "pick": "Draw", "confidence": "Low"}

    # BTTS No is historically -EV (backtest ~45% hit) — never let it become the
    # primary pick; fall back to the next best candidate.
    if primary.get("market") == "BTTS" and primary.get("pick") == "No":
        def _non_no(c):
            return not (c["market"] == "BTTS" and c["pick"] == "No")
        fallback = (next((c for c in candidates if c is not primary and _non_no(c) and c.get("confidence") != "Low"), None)
                    or next((c for c in candidates if c is not primary and _non_no(c)), None))
        if fallback:
            primary = fallback
            reasoning.append("⚠ BTTS No downgraded to backup (historically -EV)")
        else:
            primary["confidence"] = "Low"

    # ── 1X2 Draw is never the primary pick, and the side follows the ML on a
    # confident disagreement. Both rules are module-level (see the measured
    # note above _demote_draw_primary) so tests can drive them directly.
    primary = _demote_draw_primary(primary, candidates, reasoning, add,
                                   p_home, p_draw, p_away)
    primary = _apply_ml_side_override(primary, candidates, reasoning, add,
                                      _ml_from_ensemble)
    primary = _demote_unmeasured_primary(primary, candidates, reasoning)

    # ── Variance-pick annotation ──
    # Synthesis flags picks decided by variance rather than edge: a near
    # pick'em match (thin margin, live draw) and/or a price that sits on the
    # de-vigged market (no model-market disagreement). When the primary
    # carries both, step confidence down one level — these are the profiles
    # that produced the live-slate half-time losses.
    _pc = primary.get("components") or {}
    if _pc.get("no_edge") or _pc.get("pickem"):
        _vbits = []
        if _pc.get("pickem"):
            _vbits.append("near pick'em (thin margin, live draw risk)")
        if _pc.get("no_edge"):
            _vbits.append("priced at market — no model edge")
        reasoning.append(
            f"⚠ Variance pick: {primary.get('market')}: {primary.get('pick')} "
            f"— {'; '.join(_vbits)}")
        # Step down when the pick is variance-decided: priced at market, or a
        # pick'em whose draw mass sits in the measured losing bands
        # (p_draw >= .24 hits 48.6% and below on 15,679 resolved side picks;
        # the 0.20-0.24 band at 53.1% is left alone).
        if _pc.get("pickem") and (_pc.get("no_edge") or (p_draw or 0.0) >= 0.24) \
                and primary.get("confidence") not in (None, "Low"):
            _step_down = {"Near Certain": "High", "High": "Medium-High",
                          "Medium-High": "Medium", "Medium": "Low"}
            _new_conf = _step_down.get(primary.get("confidence"))
            if _new_conf and CONF_RANK.get(_new_conf, 99) > CONF_RANK.get(
                    primary.get("confidence"), 99):
                _why = ("market-priced pick'em — variance, not edge"
                        if _pc.get("no_edge")
                        else f"draw-risk pick'em (p_draw {(p_draw or 0):.0%}) "
                             "— variance, not edge")
                reasoning.append(
                    f"⚠ Confidence {primary['confidence']} → {_new_conf} "
                    f"({_why})")
                primary["confidence"] = _new_conf
                primary["_variance_pick"] = True

    # ── Disagreement veto (1X2) ──
    # When BOTH the ML-only panel and Forebet pick a different 1X2 direction,
    # the main pick is overconfident: measured on settled matches, emitting a
    # High 1X2 against both other models is a coin flip.  Cap confidence down.
    if primary.get("market") == "1X2" and primary.get("confidence") != "Low":
        _our12 = {"Home win": "Home", "Draw": "Draw", "Away win": "Away"}.get(primary.get("pick"))
        _fb12 = {"1": "Home", "X": "Draw", "2": "Away"}.get(data.get("forebet_pred") or "")
        _ml12 = None
        if _ml_agreement:
            _ml_1x2s = [p for p in _ml_agreement.get("all_picks", [])
                        if p.get("market") == "1X2"]
            if _ml_1x2s:
                _best_ml = max(_ml_1x2s, key=lambda p: p.get("model_prob") or 0)
                _ml12 = {"Home win": "Home", "Draw": "Draw", "Away win": "Away"}.get(_best_ml.get("pick"))
        if _our12 and _fb12 and _ml12 and _fb12 != _our12 and _ml12 != _our12:
            _veto_conf = "Medium" if (primary.get("model_prob") or 0) >= 0.40 else "Low"
            # CONF_RANK: smaller = more confident; only apply if it actually downgrades
            if CONF_RANK.get(_veto_conf, 99) > CONF_RANK.get(primary["confidence"], 99):
                reasoning.append(
                    f"⚠ Disagreement veto: ML panel ({_ml12}) and Forebet ({_fb12}) "
                    f"both oppose our {_our12} pick — capped {primary['confidence']} → {_veto_conf}")
                primary["confidence"] = _veto_conf
                primary["_disagree_vetoed"] = True

    # ── League-reliability pick-rate gate ──
    # Only a measured negative edge suppresses a pick.  A competition with no
    # exact history is unknown — cautious, but not treated as proven bad.
    _ld_grade = _ld.get("grade", "unknown")
    _ld_edge = float(_ld.get("edge_pts", 0) or 0)
    if _ld_grade in ("weak", "unknown"):
        if primary.get("confidence") == "High":
            primary["confidence"] = "Medium-High"
            reasoning.append("⚠ League reliability gate: capped High pick "
                             f"({_ld_grade}, {_ld_edge:+.0f}pt vs base)")
        if primary.get("confidence") == "Medium-High" and primary.get("model_prob", 0) < 0.45:
            primary["confidence"] = "Low"
            reasoning.append("⚠ League reliability gate: suppressed Medium-High pick "
                             f"({_ld_grade}, {_ld_edge:+.0f}pt vs base)")
        if _ld_grade == "weak" and primary.get("confidence") == "Medium" \
                and primary.get("model_prob", 0) < 0.50:
            primary["confidence"] = "Low"
            reasoning.append("⚠ League reliability gate: suppressed Medium pick "
                             f"(measured {_ld_edge:+.0f}pt edge)")

    # ── Red-flag gate (data glitches / odds anomalies / market divergence) ──
    # Critical flags (impossible or duplicated odds) cap confidence one rank;
    # all flags are surfaced prominently and shrink the Kelly stake below.
    red_flags = []
    try:
        red_flags = detect_red_flags(
            data,
            market=primary.get("market"), pick=primary.get("pick"),
            model_prob=primary.get("model_prob"),
            pick_odds=_pick_odds(primary.get("market", ""), primary.get("pick", "")),
        )
    except Exception:
        red_flags = []
    _crit_flags = [f for f in red_flags if f["severity"] == "critical"]
    _high_flags = [f for f in red_flags if f["severity"] == "high"]
    _info_flags = [f for f in red_flags if f["severity"] == "info"]
    for f in _crit_flags + _high_flags:
        reasoning.append(f"🚩 RED FLAG: {f['msg']}")
    for f in _info_flags:
        reasoning.append(f"ℹ️ {f['msg']}")
    if _crit_flags:
        _CONF_LADDER = ["Near Certain", "High", "Medium-High", "Medium", "Low"]
        _cur_rank = CONF_RANK.get(primary.get("confidence", "Low"), 4)
        if _cur_rank < 4:
            _new_conf = _CONF_LADDER[_cur_rank + 1]
            reasoning.append(
                f"⚠ Red-flag gate: capped confidence "
                f"{primary['confidence']} → {_new_conf} (critical data issue)")
            primary["confidence"] = _new_conf
            primary["_red_flag_vetoed"] = True

    # Backup pick: best alternative if primary fails
    # Simply the next highest probability pick
    backup = None
    if len(non_show) > 1:
        backup = next((c for c in non_show[1:] if c is not primary), None)

    # ── Build reasoning ──
    for c in candidates[:6]:  # top 6
        line = f"{c['market']}: {c['pick']} ({c['confidence']})"
        if c.get("reason"):
            line += f" — {c['reason']}"
        if c.get("decision_value") is not None:
            line += f"  [synth {c['decision_value']:.3f}]"
        reasoning.append(line)

    # ── Holistic synthesis verdict ──
    if _synth_rationale:
        reasoning.append("")
        reasoning.append("── Synthesis ──")
        reasoning.append(_synth_rationale)

    # ── Correct score estimate ──
    cs_h, cs_a = round(exp_h), round(exp_a)
    cs_h = max(0, min(cs_h, 5))
    cs_a = max(0, min(cs_a, 5))
    correct_score = f"{cs_h}-{cs_a}"

    # ── Build picks summary for display ──
    picks_summary = []
    for c in candidates:
        star = "★" if c == primary else " "
        picks_summary.append(f"{star}{c['market']}: {c['pick']} ({c['confidence']})")

    # ── Data quality warnings ──
    hf = data.get("home_form", "") or ""
    af = data.get("away_form", "") or ""
    hf_len = sum(1 for c in hf if c in "WDL")
    af_len = sum(1 for c in af if c in "WDL")
    hm = data.get("h2h_matches", 0) or 0
    h2h_avg = data.get("h2h_avg_total_goals") or 0
    h_gf = data.get("home_avg_goals_for")
    a_gf = data.get("away_avg_goals_for")
    warnings = []
    if hf_len < 3:
        warnings.append(f"Home form: only {hf_len} games")
    if af_len < 3:
        warnings.append(f"Away form: only {af_len} games")
    if hm < 3:
        warnings.append(f"H2H: only {hm} meetings")
    elif h2h_avg and h2h_avg < 1.5:
        warnings.append(f"H2H avg {h2h_avg:.1f} goals — low scoring history")
    elif h2h_avg and h2h_avg > 4.5:
        warnings.append(f"H2H avg {h2h_avg:.1f} goals — high scoring history")
    if not h_gf or not a_gf:
        warnings.append("No attack/defense data")
    if vol >= 0.25:
        warnings.append(f"High volatility ({vol:.2f})")
    if not data.get("home_pos") or not data.get("away_pos"):
        warnings.append("No league position data")

    # New stat-based warnings
    hh_gf = data.get("home_home_avg_goals_for")
    aa_gf = data.get("away_away_avg_goals_for")
    if hh_gf is None:
        warnings.append("No home-venue attack data")
    if aa_gf is None:
        warnings.append("No away-venue attack data")
    h_ou15 = data.get("home_over15_pct")
    a_ou15 = data.get("away_over15_pct")
    if h_ou15 is not None and a_ou15 is not None:
        avg_ou15 = (h_ou15 + a_ou15) / 2.0
        if avg_ou15 > 80:
            warnings.append(f"Very high O15 ({avg_ou15:.0f}%)")
        elif avg_ou15 < 30:
            warnings.append(f"Very low O15 ({avg_ou15:.0f}%)")
    h_sot = data.get("home_shots_ontarget_pct")
    if h_sot is None:
        warnings.append("No shots data")

    # ── Component availability warnings ──
    if use_ml and not ml_model:
        warnings.append("ML model unavailable — using Poisson only")
    elif not use_ml:
        warnings.append("ML disabled (--no-ml)")
    fb_h = data.get("forebet_home_pct")
    fb_d = data.get("forebet_draw_pct")
    fb_a = data.get("forebet_away_pct")
    if not fb_h and not fb_d and not fb_a:
        warnings.append("No Forebet data for this match")

    # ── Red-flag surfacing (computed above, near pick selection) ──
    for _rf in _crit_flags + _high_flags:
        warnings.append(("🚩 " if _rf["severity"] == "critical" else "") + _rf["msg"])
    for _fix in (data.get("stat_fixes") or []):
        warnings.append(f"Stat corrected: {_fix}")

    # ── Reserve-side flag, name-based ──
    # match_context only knows about reserve sides when a context row was
    # scraped; the team names themselves are always available, so a B-team
    # fixture is flagged on every report surface (card view, terminal)
    # instead of slipping through when context is missing.
    try:
        from reserve_filter import reserve_reason as _reserve_reason
        _res = _reserve_reason(data.get("home_team", ""),
                               data.get("away_team", ""))
        if _res:
            _res_team, _res_side = _res
            warnings.append(
                f"🚩 Reserve side: {_res_team} ({_res_side}) — "
                "model inputs describe senior-team football")
            reasoning.append(
                f"🚩 RESERVE: {_res_team} is the {_res_side} reserve/second "
                "team — picks on this fixture are not bettable")
    except Exception:
        pass

    # ── Transitive common-opponent display ──
    if _trans_analysis and _trans_analysis["reasoning"]:
        for r in _trans_analysis["reasoning"]:
            reasoning.append(r)
        if trans_adjusted:
            tdir = "home" if _trans_analysis["signal"] < 0 else "away"
            tconf = _trans_analysis["confidence"]
            tsig = _trans_analysis["signal"]
            reasoning.append(
                f"†Trans: {tdir} bias ({tconf}, sig {tsig:+.2f})"
            )
        if draw_adjusted:
            ds = _trans_analysis.get("draw_signal", 0.0)
            reasoning.append(f"†Trans: draw tendency ({ds:.2f})")

    # ── Form analysis reasoning output ──
    if form_analysis["reasoning"]:
        reasoning.append("")
        reasoning.append("── Form Analysis ──")
        for r in form_analysis["reasoning"]:
            reasoning.append(r)

    # ── Combined Synthesis + Form verdict (standout line) ──
    # Brings together the holistic synthesis direction and the recent-form
    # signal into one plain-language sentence, so the two lenses are read as a
    # single conclusion rather than separate sections.
    try:
        _form_dir = "home" if fsig < -0.05 else "away" if fsig > 0.05 else "balanced"
        _form_strength = "strongly" if abs(fsig) >= 0.30 else "moderately" if abs(fsig) >= 0.12 else "slightly"
        _syn_dir = "home" if _synth_consensus < -0.05 else "away" if _synth_consensus > 0.05 else "balanced"

        # The decisive conclusion: the actual top-ranked pick from the holistic
        # fusion, plus the single strongest factor that drove it.
        _top = primary
        _top_pick = f"{_top['market']} {_top['pick']}"
        _top_dv = _top.get("decision_value")
        _top_comp = _top.get("components") or {}
        _top_edge = _top_comp.get("edge")
        if _top_edge is not None and _top_edge > 0.02:
            _driver = f"model edge vs market +{_top_edge:.0%}"
        elif _top["market"] == "O/U":
            _driver = f"expected total {exp_h+exp_a:.1f} goals (model {_top_comp.get('prob'):.0%})"
        else:
            _driver = f"model probability {_top_comp.get('prob'):.0%}"

        # Opening clause: how synthesis and form relate
        if _form_dir == _syn_dir and _form_dir != "balanced":
            _lead = (f"Synthesis and recent form align on the {_form_dir} side "
                     f"({_form_strength} on form, consensus {_synth_consensus:+.2f}); ")
        elif _form_dir == "balanced":
            _lead = (f"Recent form is balanced, so the call rests on the holistic synthesis "
                     f"(consensus {_synth_consensus:+.2f}); ")
        elif _syn_dir == "balanced":
            _lead = (f"Synthesis is inconclusive, so recent form ({_form_dir}, {_form_strength}) "
                     f"decides; ")
        else:
            _lead = (f"Synthesis favours {_syn_dir} while recent form favours {_form_dir} "
                     f"— the split keeps conviction modest; ")

        # Explain when primary pick differs from 1X2 consensus
        _1x2_picks = [c for c in candidates if c["market"] == "1X2" and c["pick"] in ("Home win", "Away win")]
        _best_1x2 = _1x2_picks[0] if _1x2_picks else None
        if _best_1x2 and _top["market"] != "1X2":
            # Primary pick is not 1X2 — explain why
            _top_dv_val = _top.get("decision_value", 0)
            _1x2_dv_val = _best_1x2.get("decision_value", 0)
            _cov_diff = _top.get("coverage", 1) - _best_1x2.get("coverage", 1)
            if _cov_diff > 0:
                _driver += f" (O/U covers {_top.get('coverage', 1)} outcomes vs 1X2's 1)"
            elif _top_dv_val > _1x2_dv_val:
                _driver += f" (scored {_top_dv_val:.2f} vs {_best_1x2['pick']} {_1x2_dv_val:.2f})"

        _combo = (f"⟁SYNTHFORM⟁ {_lead}overall the model settles on "
                  f"{_top_pick} ({_top['confidence']}), driven by {_driver} "
                  f"(decision value {_top_dv:.2f}).")

        # Add 1X2 prediction summary at the end
        _1x2_picks_all = [c for c in candidates if c["market"] == "1X2"]
        if _1x2_picks_all:
            _best_1x2_all = _1x2_picks_all[0]  # Already sorted by score
            _1x2_prob = _best_1x2_all.get("model_prob") or _best_1x2_all.get("components", {}).get("prob")
            _1x2_conf = _best_1x2_all.get("confidence", "")
            if _1x2_prob:
                _combo += (f" 1X2 prediction: {_best_1x2_all['pick']} "
                          f"({_1x2_prob:.0%}, {_1x2_conf}).")

        reasoning.append("")
        reasoning.append(_combo)
    except Exception:
        pass

    # ── Kelly Criterion stake sizing (improvement 9) ──
    kelly_stake = 0.0
    model_prob = primary.get("model_prob")
    implied_prob = primary.get("implied_prob")
    odds_val = _pick_odds(primary["market"], primary["pick"])
    if model_prob and implied_prob and implied_prob > 0 and odds_val and odds_val > 1.0:
        edge = (model_prob / implied_prob) - 1.0
        if edge > 0:
            kelly_fraction = edge / (odds_val - 1) if odds_val > 1 else 0
            kelly_stake = round(min(kelly_fraction * 0.25, 0.05), 4)  # Quarter-Kelly, max 5%

    # ── Kelly cap by exact-league measured edge ──
    # A raw hit rate cannot rank leagues: 40% is ordinary for 1X2 and terrible
    # for DC.  Only a measured edge over the picked selections' base rates is
    # used here; an unmeasured competition gets the cautious house haircut.
    _ld_grade = _ld.get("grade", "unknown")
    if _ld_grade == "weak":
        kelly_stake = round(min(kelly_stake, 0.01), 4)
    elif _ld_grade == "unknown":
        kelly_stake = round(min(kelly_stake, 0.025), 4)
    elif _ld_grade == "at_base":
        kelly_stake = round(min(kelly_stake, 0.035), 4)
    # "reliable" keeps the full 5% cap

    # ── Kelly scaling by base-relative league-market edge ──
    _pm_acc = _league_mkt_acc.get(primary.get("market", ""), {})
    if _pm_acc.get("total", 0) >= 5:
        _pm_edge = float(_pm_acc.get("edge_pts", 0) or 0)
        _acc_factor = 1.0 if _pm_edge >= 0 else 0.5 if _pm_edge <= -5 else 0.75
        kelly_stake = round(kelly_stake * _acc_factor, 4)

    # ── Red-flag stake haircut ──
    if _high_flags:
        kelly_stake = round(kelly_stake * 0.75, 4)
    if _crit_flags:
        kelly_stake = round(kelly_stake * 0.5, 4)

    return {
        "pick": primary["pick"],
        "market": primary["market"],
        "confidence": primary["confidence"],
        "all_picks": candidates,
        "_disagree_vetoed": primary.get("_disagree_vetoed", False),
        "picks_summary": picks_summary,
        "score_lean": correct_score,
        "reasoning": reasoning,
        "supporting_markets": [],
        "_exp_goals": (exp_h, exp_a),
        "_volatility": vol,
        "_method": "+".join(method_parts) if method_parts else "unknown",
        "_kelly_stake": kelly_stake,
        "_model_prob": model_prob,
        "_implied_prob": implied_prob,
        "_odds": odds_val,
        "_poisson_probs": (p_home, p_draw, p_away),
        "_draw_risk_capped": _draw_risk_capped,
        "_p_draw": p_draw,
        "_p_over25": p_over, "_p_under25": p_under,
        "_p_btts_yes": p_btss, "_p_btts_no": p_btn,
        "_p_1x": p_1x, "_p_x2": p_x2, "_p_12": p_12,
        "_ml": _ml_from_ensemble,
        "_synthesis_rationale": _synth_rationale if "_synth_rationale" in dir() else None,
        "_synthesis_ranked": [
            {"market": c["market"], "pick": c["pick"], "confidence": c["confidence"],
             "decision_value": c.get("decision_value"), "components": c.get("components")}
            for c in candidates[:6]
        ],
        "_warnings": warnings,
        "_red_flags": red_flags,
        "_backup": {"pick": backup["pick"], "market": backup["market"],
                    "confidence": backup["confidence"], "coverage": backup["coverage"]} if backup else None,
        "_ml_analysis": _ml_agreement,
        "_derby": derby,
        "_scoring_analysis": _scoring_analysis,
    }


# ─────────────────────────────────────────────
# Prediction runner
# ─────────────────────────────────────────────

def log(msg, end="\n"):
    """Print progress to stderr so stdout stays clean for JSON."""
    print(msg, end=end, file=sys.stderr, flush=True)


def _selection_coverage(market: str, pick: str):
    """Normalise a (market, pick) into (dimension, covered scoreline outcomes).

    Result markets cover full-time W/D/L keys, O/U covers integer goal totals
    and BTTS covers Y/N.  A different dimension is independent, not a rival
    forecast: `1X2: Home win` and `O/U: Under 2.5` can both happen.  Only two
    selections on the *same* dimension with disjoint coverage conflict.
    """
    market = (market or "").upper()
    if market in ("1X2", "DC", "DNB"):
        mapping = {
            "1X2": {"Home win": {"H"}, "Draw": {"D"}, "Away win": {"A"}},
            "DC": {"1X": {"H", "D"}, "X2": {"A", "D"}, "12": {"H", "A"}},
            "DNB": {"Home": {"H"}, "Away": {"A"}},
        }[market]
        return "result", set(mapping.get(pick, ()))
    if market == "O/U":
        try:
            line = float(str(pick).split()[-1])
        except (ValueError, IndexError):
            return "goals", set()
        totals = set(range(0, 13))
        if "Over" in str(pick):
            return "goals", {n for n in totals if n > line}
        if "Under" in str(pick):
            return "goals", {n for n in totals if n < line}
        return "goals", set()
    if market == "BTTS":
        return "btts", ({"Y"} if pick == "Yes" else {"N"} if pick == "No" else set())
    if market == "1H":
        return "ht", ({"Home win", "Draw", "Away win"}
                      if pick in ("Home win", "Draw", "Away win") else set())
    return "unknown", set()


def _selections_conflict(market_a: str, pick_a: str, market_b: str, pick_b: str) -> bool:
    """True only when two picks make rival claims on the same dimension."""
    dim_a, cov_a = _selection_coverage(market_a, pick_a)
    dim_b, cov_b = _selection_coverage(market_b, pick_b)
    if dim_a == "unknown" or dim_a != dim_b:
        return False
    return bool(cov_a and cov_b and not (cov_a & cov_b))


def _best_pick_by_market(picks) -> dict:
    """Map market → strongest pick. Candidates arrive sorted best-first."""
    best = {}
    for p in picks or []:
        market = p.get("market")
        if market and market not in best:
            best[market] = p
    return best


def _model_comparison_badge(r: dict, color_fn) -> str:
    """Render the FB-vs-ML card badge, comparing picks on the same market.

    The old badge compared two primary picks even when they lived in different
    markets, so `1X2: Home win` vs `DC: 1X` was printed as a disagreement.
    """
    ml = r.get("_ml_analysis")
    if not ml or not r.get("pick"):
        return ""
    same = _best_pick_by_market(ml.get("all_picks")).get(r.get("market"))
    if same is None and ml.get("market") and ml.get("pick"):
        same = {"market": ml["market"], "pick": ml["pick"],
                "confidence": ml.get("confidence")}
    our_label = f'{r["market"]}: {r["pick"]}'
    base = 'margin:8px 0;padding:6px 10px;border-radius:6px;font-size:0.82em;font-weight:600;'
    if same is None:
        return (f'<div style="{base}background:rgba(148,163,184,0.10);color:#94a3b8;">'
                f'— No comparable ML pick in {r["market"]}</div>')
    if same.get("pick") == r["pick"]:
        return (f'<div style="{base}background:rgba(34,197,94,0.12);color:#86efac;">'
                f'✓ Models agree: <span style="color:{color_fn(r.get("confidence"))}">{our_label}</span></div>')
    ml_label = f'{same["market"]}: {same["pick"]}'
    if _selections_conflict(r["market"], r["pick"], same["market"], same["pick"]):
        return (f'<div style="{base}background:rgba(234,179,8,0.12);color:#fde68a;">'
                f'⚠ Models conflict: <span style="color:{color_fn(r.get("confidence"))}">{our_label}</span>'
                f' vs <span style="color:{color_fn(same.get("confidence"))}">{ml_label}</span></div>')
    return (f'<div style="{base}background:rgba(148,163,184,0.10);color:#cbd5e1;">'
            f'✓ Models compatible: <span style="color:{color_fn(r.get("confidence"))}">{our_label}</span>'
            f' · ML {ml_label}</div>')


_1X2_SHORT = {"H": "Home", "D": "Draw", "A": "Away"}
_1X2_CODE = {"H": "1", "D": "X", "A": "2"}


def _top_1x2_code(home, draw, away):
    """Return H/D/A for the highest of three 1X2 probabilities."""
    values = (home, draw, away)
    if any(v is None for v in values):
        return None
    try:
        top = max(values)
    except TypeError:
        return None
    return "H" if top == home else "D" if top == draw else "A"


def _three_way_1x2(r):
    """Poisson / ML / Forebet 1X2 picks on the same three-outcome scale.

    `models_agree` is Poisson == ML; `all_agree` additionally requires Forebet.
    Missing components stay None so the UI can say "—" instead of inventing a
    consensus from two sources.
    """
    poisson = _top_1x2_code(*(r.get("_poisson_probs") or (None, None, None))[:3])
    ml_row = r.get("_ml") or {}
    ml = _top_1x2_code(ml_row.get("ml_prob_home"), ml_row.get("ml_prob_draw"),
                       ml_row.get("ml_prob_away"))
    fb = {"1": "H", "X": "D", "2": "A"}.get(r.get("forebet"))
    return {
        "poisson": poisson,
        "ml": ml,
        "fb": fb,
        "models_agree": poisson is not None and poisson == ml,
        "all_agree": poisson is not None and poisson == ml == fb,
    }


def _three_way_1x2_text(r) -> str:
    """Inline HTML for the 1X2 agreement segment of the card banner.

    "Forebet agrees" is only printed when Poisson and ML agree with it too, and
    the model agreement is stated explicitly beside it. When the models agree
    but Forebet differs, that is its own clearly-labelled state.
    """
    t = _three_way_1x2(r)
    if t["fb"] is None:
        return ""
    code = f'({r["forebet"]})'
    if t["all_agree"]:
        label = _1X2_SHORT[t["fb"]]
        model_code = _1X2_CODE[t["fb"]]
        return (f'<span style="color:#86efac;">🤝 Forebet agrees: {label} {code}</span>'
                f'<span style="color:#93c5fd;"> · Models agree: {label} ({model_code})</span>')
    if t["models_agree"]:
        label = _1X2_SHORT[t["poisson"]]
        model_code = _1X2_CODE[t["poisson"]]
        return (f'<span style="color:#93c5fd;">🤝 Models agree: {label} ({model_code})</span>'
                f'<span style="color:#fde68a;"> · Forebet differs: '
                f'{_1X2_SHORT[t["fb"]]} {code}</span>')
    parts = [f'Forebet: {_1X2_SHORT[t["fb"]]} {code}',
             f'Poisson: {_1X2_SHORT.get(t["poisson"], "—")}',
             f'ML: {_1X2_SHORT.get(t["ml"], "—")}']
    return f'<span style="color:#cbd5e1;">{" · ".join(parts)}</span>'


_FORM_LETTER_COLORS = {"W": "#22c55e", "D": "#facc15", "L": "#ef4444"}
_FORM_LETTER_ANSI = {"W": "\033[32m", "D": "\033[33m", "L": "\033[31m"}
_POSITION_TIER_COLORS = {"top": "#22c55e", "mid": "#facc15", "bottom": "#ef4444"}
_POSITION_TIER_ANSI = {"top": "\033[1;32m", "mid": "\033[1;33m", "bottom": "\033[1;31m"}


def _positive_int(value):
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _league_position_tier(pos, league_size):
    size = _positive_int(league_size)
    if pos is None or size is None or size < 2:
        return None
    ratio = pos / size
    if ratio <= 1 / 3:
        return "top"
    if ratio <= 2 / 3:
        return "mid"
    return "bottom"


def _last_six_form(value) -> str:
    return "".join(ch for ch in str(value or "").upper() if ch in "WDL")[:6]


def _position_token_text(pos) -> str:
    return f"Pos {pos}" if pos is not None else "—"


def _team_context_lines(r) -> list:
    """Plain-text table/form/H2H-upset lines for the quick read."""
    lines = []
    home_pos = _positive_int(r.get("home_pos"))
    away_pos = _positive_int(r.get("away_pos"))
    if home_pos is not None or away_pos is not None:
        lines.append((
            "position",
            f"Table: {r.get('home', '')} {_position_token_text(home_pos)} • "
            f"{r.get('away', '')} {_position_token_text(away_pos)}",
        ))

    home_form = _last_six_form(r.get("home_form"))
    away_form = _last_six_form(r.get("away_form"))
    if home_form or away_form:
        lines.append((
            "form",
            f"Form (last 6): {r.get('home', '')} {home_form or '—'} • "
            f"{r.get('away', '')} {away_form or '—'}",
        ))

    upset = _h2h_upset_text(r)
    if upset:
        lines.append(("h2h", upset))
    return lines


def _position_token_ansi(pos, league_size) -> str:
    if pos is None:
        return "\033[0;90m—\033[0m"
    tier = _league_position_tier(pos, league_size)
    color = _POSITION_TIER_ANSI.get(tier, "\033[36m")
    return f"{color}Pos {pos}\033[0m"


def _position_line_ansi(r) -> str:
    home_pos = _positive_int(r.get("home_pos"))
    away_pos = _positive_int(r.get("away_pos"))
    league_size = r.get("league_size")
    return (f"Table: {r.get('home', '')} "
            f"{_position_token_ansi(home_pos, league_size)} • "
            f"{r.get('away', '')} {_position_token_ansi(away_pos, league_size)}")


def _form_sequence_ansi(sequence: str) -> str:
    if not sequence:
        return "\033[0;90m—\033[0m"
    return "".join(f"{_FORM_LETTER_ANSI.get(ch, '\033[0m')}{ch}\033[0m"
                   for ch in sequence)


def _form_line_ansi(r) -> str:
    home_form = _last_six_form(r.get("home_form"))
    away_form = _last_six_form(r.get("away_form"))
    return (f"Form (last 6): {r.get('home', '')} {_form_sequence_ansi(home_form)} • "
            f"{r.get('away', '')} {_form_sequence_ansi(away_form)}")


def _position_token_html(pos, league_size) -> str:
    if pos is None:
        return '<span style="color:#64748b">—</span>'
    tier = _league_position_tier(pos, league_size)
    color = _POSITION_TIER_COLORS.get(tier, "#67e8f9")
    return f'<span style="color:{color};font-weight:700">Pos {pos}</span>'


def _position_line_html(r) -> str:
    home_pos = _positive_int(r.get("home_pos"))
    away_pos = _positive_int(r.get("away_pos"))
    league_size = r.get("league_size")
    return (f"Table: {_escape_html(str(r.get('home', '')))} "
            f"{_position_token_html(home_pos, league_size)} • "
            f"{_escape_html(str(r.get('away', '')))} "
            f"{_position_token_html(away_pos, league_size)}")


def _form_sequence_html(sequence: str) -> str:
    if not sequence:
        return '<span style="color:#64748b">—</span>'
    return "".join(
        f'<span style="color:{_FORM_LETTER_COLORS[ch]};font-weight:700">{ch}</span>'
        for ch in sequence
    )


def _form_line_html(r) -> str:
    home_form = _last_six_form(r.get("home_form"))
    away_form = _last_six_form(r.get("away_form"))
    return (f"Form (last 6): {_escape_html(str(r.get('home', '')))} "
            f"{_form_sequence_html(home_form)} • "
            f"{_escape_html(str(r.get('away', '')))} "
            f"{_form_sequence_html(away_form)}")


def _float_or_none(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _date_year(value):
    match = re.search(r"(\d{4})", str(value or ""))
    return int(match.group(1)) if match else None


def _win_share(home_value, away_value):
    home = _float_or_none(home_value)
    away = _float_or_none(away_value)
    if home is None or away is None or (home + away) <= 0:
        return None
    return home / (home + away)


def _add_win_share(scores, home_value, away_value):
    share = _win_share(home_value, away_value)
    if share is None or share < 0.60:
        return
    side = "home" if share > 0.5 else "away"
    weight = min(2.0, 1.0 + (share - 0.60) * 2.5)
    scores[side] += weight


def _stronger_side(r) -> str | None:
    """Best-effort stronger side for the matchup, or None when unclear.

    Combines table position, market/Forebet/model win shares and recent form so
    a single noisy source cannot declare a mismatch on its own.
    """
    scores = {"home": 0.0, "away": 0.0}

    home_pos = _positive_int(r.get("home_pos"))
    away_pos = _positive_int(r.get("away_pos"))
    league_size = _positive_int(r.get("league_size"))
    if (home_pos is not None and away_pos is not None and league_size is not None
            and home_pos != away_pos):
        gap = abs(home_pos - away_pos)
        if gap >= 3:
            scores["home" if home_pos < away_pos else "away"] += min(2.0, gap / 3.0)

    odds_home = _float_or_none(r.get("odds_home"))
    odds_away = _float_or_none(r.get("odds_away"))
    if odds_home and odds_away and odds_home > 1 and odds_away > 1:
        _add_win_share(scores, 1 / odds_home, 1 / odds_away)

    forebet_pct = r.get("forebet_pct")
    if isinstance(forebet_pct, (list, tuple)) and len(forebet_pct) >= 3:
        _add_win_share(scores, forebet_pct[0], forebet_pct[2])

    ml = r.get("_ml") or {}
    ml_home = _float_or_none(ml.get("ml_prob_home"))
    ml_away = _float_or_none(ml.get("ml_prob_away"))
    if ml_home is None or ml_away is None:
        poisson = r.get("_poisson_probs") or ()
        if len(poisson) >= 3:
            ml_home = _float_or_none(poisson[0])
            ml_away = _float_or_none(poisson[2])
    if ml_home is not None and ml_away is not None:
        _add_win_share(scores, ml_home, ml_away)

    home_form = _last_six_form(r.get("home_form"))
    away_form = _last_six_form(r.get("away_form"))
    if len(home_form) >= 3 and len(away_form) >= 3:
        home_ppg = _ppg(home_form)
        away_ppg = _ppg(away_form)
        if abs(home_ppg - away_ppg) >= 1.0:
            scores["home" if home_ppg > away_ppg else "away"] += 1.0

    if scores["home"] >= 2.3 and scores["home"] - scores["away"] >= 1.0:
        return "home"
    if scores["away"] >= 2.3 and scores["away"] - scores["home"] >= 1.0:
        return "away"
    return None


def _h2h_upset_context(r):
    """Same-calendar-year H2H upsets by the weaker side, when one exists."""
    year = _date_year(r.get("date"))
    details = r.get("h2h_details") or []
    if year is None or not details:
        return None
    stronger = _stronger_side(r)
    if not stronger:
        return None

    weaker = "away" if stronger == "home" else "home"
    wanted_result = "L" if stronger == "home" else "W"
    upsets = []
    for detail in details:
        if _date_year(detail.get("date")) != year or detail.get("result") != wanted_result:
            continue
        goals_for = _float_or_none(detail.get("goals_for"))
        goals_against = _float_or_none(detail.get("goals_against"))
        if goals_for is None or goals_against is None:
            continue
        if weaker == "home":
            weaker_goals, stronger_goals = goals_for, goals_against
        else:
            weaker_goals, stronger_goals = goals_against, goals_for
        upsets.append({
            "date": detail.get("date") or "",
            "score": f"{int(weaker_goals)}-{int(stronger_goals)}",
        })
    if not upsets:
        return None
    return {
        "year": year,
        "stronger": stronger,
        "weaker": weaker,
        "count": len(upsets),
        "latest": upsets[-1],
    }


def _h2h_short_date(value) -> str:
    text = str(value or "")
    parts = text.split("/")
    if len(parts) == 3:
        return f"{parts[0]}/{parts[1]}"
    return text


def _h2h_upset_text(r) -> str | None:
    ctx = _h2h_upset_context(r)
    if not ctx:
        return None
    stronger_name = r.get("home" if ctx["stronger"] == "home" else "away", "")
    weaker_name = r.get("home" if ctx["weaker"] == "home" else "away", "")
    latest = ctx["latest"]
    date = _h2h_short_date(latest["date"])
    if ctx["count"] == 1:
        return (f"H2H {ctx['year']}: weaker side {weaker_name} upset "
                f"{stronger_name} {latest['score']} ({date})")
    return (f"H2H {ctx['year']}: weaker side {weaker_name} has {ctx['count']} "
            f"upsets vs {stronger_name} (latest {latest['score']} {date})")


def _h2h_upset_line_ansi(r) -> str:
    ctx = _h2h_upset_context(r)
    if not ctx:
        return ""
    stronger_name = r.get("home" if ctx["stronger"] == "home" else "away", "")
    weaker_name = r.get("home" if ctx["weaker"] == "home" else "away", "")
    latest = ctx["latest"]
    date = _h2h_short_date(latest["date"])
    prefix = f"\033[1;36mH2H {ctx['year']}:\033[0m weaker side "
    upset = f"\033[1;33mupset\033[0m " if ctx["count"] == 1 else f"\033[1;33mhas {ctx['count']} upsets vs\033[0m "
    if ctx["count"] == 1:
        return (prefix + f"\033[1;32m{weaker_name}\033[0m {upset}"
                f"\033[1;31m{stronger_name}\033[0m {latest['score']} ({date})")
    return (prefix + f"\033[1;32m{weaker_name}\033[0m {upset}"
            f"\033[1;31m{stronger_name}\033[0m (latest {latest['score']} {date})")


def _h2h_upset_line_html(r) -> str:
    ctx = _h2h_upset_context(r)
    if not ctx:
        return ""
    stronger_name = _escape_html(str(r.get("home" if ctx["stronger"] == "home" else "away", "")))
    weaker_name = _escape_html(str(r.get("home" if ctx["weaker"] == "home" else "away", "")))
    latest = ctx["latest"]
    date = _escape_html(_h2h_short_date(latest["date"]))
    prefix = (f'<span style="color:#67e8f9;font-weight:700">H2H {ctx["year"]}:</span> '
              "weaker side ")
    if ctx["count"] == 1:
        middle = f'<span style="color:#22c55e;font-weight:700">{weaker_name}</span> upset '
        tail = (f'<span style="color:#ef4444;font-weight:700">{stronger_name}</span> '
                f'<span style="color:#e2e8f0">{latest["score"]} ({date})</span>')
    else:
        middle = f'<span style="color:#22c55e;font-weight:700">{weaker_name}</span> '
        tail = (f'has <span style="color:#facc15;font-weight:700">{ctx["count"]}</span> upsets vs '
                f'<span style="color:#ef4444;font-weight:700">{stronger_name}</span> '
                f'<span style="color:#e2e8f0">(latest {latest["score"]} {date})</span>')
    return prefix + middle + tail


def _compact_match_lines(r, index):
    """The card view's terminal-style quick read for one match.

    Order and wording follow the text summary ``pr`` prints -- league/team
    context, flags, result, pick -- so the HTML leads with the same story the
    terminal told.  The terminal keeps its ANSI styling inline; this returns
    plain text as ``(kind, text)`` so the HTML renderer can own its markup.
    """
    lines = []

    match_info = f"{r.get('home', '')} vs {r.get('away', '')}"
    if r.get("league"):
        match_info += f"  •  {r['league']}"
    if r.get("date"):
        match_info += f"  •  {r['date']}"
        if r.get("time"):
            match_info += f" {r['time']}"
    lines.append(("match", f"{index}. {match_info}"))

    lr = r.get("league_recent") or {}
    ov = lr.get("overall") or {}
    if ov.get("total", 0) > 0:
        icon = {"hot": "🔥", "warm": "~", "cold": "❄"}.get(lr.get("rating"), "?")
        text = (f"{icon} League: {ov['pct']:.0f}% "
                f"({ov['correct']}/{ov['total']}) (7d)")
        mkt_parts = [f"{mk} {mv['pct']:.0f}%({mv['correct']}/{mv['total']})"
                     for mk, mv in (lr.get("markets") or {}).items()]
        if mkt_parts:
            text += f" | {' '.join(mkt_parts)}"
        lines.append(("league", text))

    lines.extend(_team_context_lines(r))

    for rf in r.get("_red_flags") or []:
        severity = rf.get("severity")
        kind = ("critical" if severity == "critical"
                else "high" if severity == "high" else "info")
        icon = {"critical": "🚩", "high": "⚠", "info": "ℹ️"}[kind]
        lines.append((kind, f"{icon} {rf.get('msg', '')}"))

    for fix in r.get("stat_fixes") or []:
        lines.append(("fix", f"🔧 Stat corrected: {fix}"))

    if r.get("actual_home_goals") is not None and r.get("actual_away_goals") is not None:
        hg, ag = r["actual_home_goals"], r["actual_away_goals"]
        outcome = r.get("actual_outcome", "")
        ht_h, ht_a = r.get("ht_home_goals"), r.get("ht_away_goals")
        ht_str = f"  HT: {ht_h}-{ht_a}" if ht_h is not None and ht_a is not None else ""
        if r.get("correct_pick") is True:
            verdict = "✓ Correct"
        elif r.get("correct_pick") is False:
            verdict = f"✗ Incorrect (picked {r.get('market', '')}: {r.get('pick', '')})"
        else:
            verdict = ""
        lines.append(("result", f"RESULT: {hg} - {ag} ({outcome}){ht_str}  {verdict}"))

    pick_line = (f"Pick: {r.get('pick', '')} ({r.get('market', '')}) "
                 f"• {r.get('confidence', '')}")
    if r.get("score_lean"):
        pick_line += f" • Score: {r['score_lean']}"
    eh, ea = r.get("_exp_goals", (None, None))
    if eh is not None and ea is not None:
        pick_line += f" • Exp: {eh:.1f}-{ea:.1f}"
    tw = _three_way_1x2(r)
    if tw["fb"]:
        if tw["all_agree"]:
            pick_line += (f" • Forebet agrees — all three: "
                          f"{_1X2_SHORT[tw['fb']]} ✓")
        elif tw["models_agree"]:
            pick_line += (f" • Poisson + ML: {_1X2_SHORT[tw['poisson']]} · "
                          f"Forebet: {_1X2_SHORT[tw['fb']]} ✗")
        else:
            pick_line += (f" • Forebet: {_1X2_SHORT[tw['fb']]} "
                          f"(Poisson {_1X2_SHORT.get(tw['poisson'], '—')}, "
                          f"ML {_1X2_SHORT.get(tw['ml'], '—')})")
    kelly_pct = (r.get("kelly_stake") or 0) * 100
    if kelly_pct > 0:
        pick_line += f" • Kelly: {kelly_pct:.1f}% ({_kelly_interpretation(kelly_pct)})"
    lines.append(("pick", pick_line))

    ht_pick = next((p for p in (r.get("all_picks") or []) if p.get("market") == "1H"), None)
    if ht_pick:
        ht_line = f"Half-time (1H): {ht_pick['pick']} • {ht_pick.get('confidence', 'Low')}"
        _ht_mp = ht_pick.get("model_prob")
        if _ht_mp:
            ht_line += f" • {_ht_mp:.0%}"
        _ht_reason = ht_pick.get("reason", "")
        _ht_m = re.search(r'\(1H exp ([\d.]+)-([\d.]+)\)', _ht_reason)
        if _ht_m:
            _h1eh, _h1ea = float(_ht_m.group(1)), float(_ht_m.group(2))
            ht_line += f" • exp {_h1eh:.1f}-{_h1ea:.1f}"
            _h1s_h = max(0, min(5, round(_h1eh)))
            _h1s_a = max(0, min(5, round(_h1ea)))
            _ft_score = r.get("score_lean")
            ht_line += f" • 1H {_h1s_h}-{_h1s_a}"
            if _ft_score:
                ht_line += f" / FT {_ft_score}"
        lines.append(("pick", ht_line))
    return lines


def _fb_1x2_comparison(r):
    """Compare our 1X2 pick against Forebet's 1X2 prediction.

    Returns (our_label, fb_label, agrees):
      our_label/fb_label in ('Home', 'Draw', 'Away') or None when unavailable.
      agrees is True/False only when both sides have a comparable pick.
    """
    fb = r.get("forebet")
    fb_label = {"1": "Home", "X": "Draw", "2": "Away"}.get(fb)
    picks_12 = [p for p in (r.get("all_picks") or []) if p["market"] == "1X2"]
    our_pick = picks_12[0]["pick"] if picks_12 else r.get("pick")
    our_val = {"Home win": "1", "Draw": "X", "Away win": "2"}.get(our_pick)
    our_label = {"1": "Home", "X": "Draw", "2": "Away"}.get(our_val)
    if fb_label is None:
        return our_label, None, None
    return our_label, fb_label, (our_val == fb)


def _prefetch_scrape(urls, workers):
    """Yield ``(url, data)`` with scraping run ahead of analysis.

    Scraping is ~93% of a prediction run's wall clock (measured: 2.5s per match
    on the network against 0.23s of analysis), and it is almost entirely spent
    waiting on Forebet, so overlapping the fetches is the only speedup that
    matters. Analysis stays in the consumer thread because SQLite is a single
    writer and the ML stack is not worth parallelising for 0.23s a match.

    Keep the worker count LOW. A short burst looks wonderful and does not
    survive contact with a long slate — Forebet throttles by request volume per
    IP, so the gain shrinks the longer you run and eventually inverts.

    Measured on never-before-fetched fixtures, 40+ each, sustained:

      workers 1 -> 2.50s/match (24.0/min)
      workers 2 -> 1.71s/match (35.1/min)   <- best
      workers 4 -> 1.89s/match (31.7/min)
      workers 6 -> 1.00s/match on a 20-match burst, but 9.4s/match sustained
      workers 8 -> 6.57s/match (throttled outright)

    An earlier 8-fixture burst test suggested 6 was the sweet spot. It was
    wrong: bursts hide the throttle, and a 1,088-match run at 6 workers came in
    at 9.4s a match — three times worse than serial. The default is 2 because
    that is what held up over a sustained run, not what looked best for 20
    matches.
    """
    if workers <= 1:
        for u in urls:
            yield u, scrape_url(u)
        return

    from concurrent.futures import ThreadPoolExecutor
    from collections import deque

    window = max(2, min(int(workers) * 2, len(urls)))
    with ThreadPoolExecutor(max_workers=int(workers)) as ex:
        pending = deque()
        it = iter(urls)
        for u in it:
            pending.append((u, ex.submit(scrape_url, u)))
            if len(pending) >= window:
                break
        while pending:
            u, fut = pending.popleft()
            if len(pending) < window:
                nxt = next(it, None)
                if nxt is not None:
                    pending.append((nxt, ex.submit(scrape_url, nxt)))
            try:
                yield u, fut.result()
            except Exception as exc:  # a worker blew up; don't lose the run
                yield u, {"_scrape_error": str(exc)}


# Every prediction run writes picks.html and the card-format view
# (latest.html / <Team>.html). This flag adds the remaining per-angle reports
# (best/consistent/high80/bankers/batch_NNN). Set from --all-reports in main().
WRITE_LEGACY_REPORTS = False

# How often a run refreshes predictions/picks_<timestamp>.html mid-flight. A 946-match
# weekday slate takes ~20 minutes; publishing every 50 means there is always a
# current report to open instead of a terminal that looks hung. Module-level so
# tests can shrink it.
# PUBLISH_EVERY (progress snapshot interval) loaded from
# data/prediction_config.json at runtime; default 50 matches.
_def_publish_every = 50


def _publish_every():
    return _load_prediction_config().get("publish_every", _def_publish_every)


_def_conf_base = {"Near Certain": 0.85, "High": 0.78,
                  "Medium-High": 0.70, "Medium": 0.62, "Low": 0.52}


def _conf_base():
    """Per-confidence base rates, loaded from prediction_config.json."""
    return _load_prediction_config().get("conf_base", _def_conf_base)


def _write_html(results, all_urls, compare_forebet, high_only,
                _save_to=None, _title_suffix="", _with_secondaries=False,
                _primary=False, _open_browser=True):
    """Generate an HTML report of predictions and update index.

    *_primary* marks the run's own call. A primary run always writes two
    outputs: picks_<timestamp>.html (the reliability-gated report) and
    the card-format view (predictions/latest_<timestamp>.html for a slate,
    predictions/<Team>_<timestamp>.html for a single link). Every output name carries a
    timestamp so a new run writes a fresh file instead of replacing an older
    one. Secondary angle reports (best/consistent/high80/bankers/batch) pass
    only *_save_to*, write their file and return; those stay behind
    --all-reports."""
    import webbrowser
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    now_file = datetime.now().strftime("%Y%m%d_%H%M%S")
    filtered = [r for r in results if r["confidence"] in ("Near Certain", "High")] if high_only else results
    # Deduplicate by trailing Forebet match id so URL variants (e.g.
    # -lib- vs -(lib)- or #google_vignette) never render duplicate cards.
    from database import forebet_match_id as _fid_fn
    _seen_fids = set()
    _deduped = []
    for _r in filtered:
        _fid = _fid_fn(_r.get("forebet_url") or _r.get("url"))
        if _fid:
            if _fid in _seen_fids:
                continue
            _seen_fids.add(_fid)
        _deduped.append(_r)
    filtered = _deduped

    # ── Live historical hit-rate per confidence tier ──
    # Powers the Banker report's probability-of-success estimate (a match's
    # default pick is assigned its tier's real calibrated accuracy, not a guess).
    CONF_HIST = {}
    try:
        from database import get_db as _gdb
        _conn = _gdb()
        _agg = {}
        from database import get_canonical_calibration_rows as _canon_rows
        for _r in _canon_rows():
            if _r["correct"] is None:
                continue
            _c = _r["confidence"] or "Low"
            _agg.setdefault(_c, [0, 0])
            _agg[_c][0] += int(_r["correct"])
            _agg[_c][1] += 1
        _conn.close()
        CONF_HIST = {c: a[0] / a[1] for c, a in _agg.items() if a[1] >= 30}
    except Exception:
        CONF_HIST = {}

    # ── Calculate per-report accuracy ──
    report_correct = 0
    report_total = 0
    for r in filtered:
        if r.get("actual_home_goals") is not None and r.get("actual_away_goals") is not None:
            if r.get("correct_pick") is True:
                report_correct += 1
            report_total += 1

    conf_counts = {}
    for r in filtered:
        conf_counts[r["confidence"]] = conf_counts.get(r["confidence"], 0) + 1

    agreements = 0
    total_fb = 0
    if compare_forebet:
        for r in filtered:
            _our_l, _fb_l, _agrees = _fb_1x2_comparison(r)
            if _fb_l is not None:
                if _agrees:
                    agreements += 1
                total_fb += 1

    EXP_COLOR = "#c4b5fd"  # violet — distinct from result(blue)/correct(green)/incorrect(red)

    def _c(val):
        m = {"Near Certain": "#22c55e", "High": "#3b82f6", "Medium-High": "#eab308", "Medium": "#f97316", "Low": "#ef4444"}
        return m.get(val, "#888")

    def _star(conf):
        return {3: "★★★", 2: "★★☆", 1: "★☆☆"}.get({"Near Certain": 3, "High": 2, "Medium-High": 1}.get(conf, 0), "")

    def _highlight_exp(text: str) -> str:
        """Colorize expected-goals mentions so they aren't confused with real scores."""
        text = re.sub(r'exp goals (\d+\.\d+)',
                      rf'<span style="color:{EXP_COLOR};font-weight:700">exp goals \1</span>', text)
        text = re.sub(r'exp (\d+\.\d+-\d+\.\d+)',
                      rf'<span style="color:{EXP_COLOR};font-weight:700">exp \1</span>', text)
        return text

    def _verdict_signal(r: dict) -> str:
        """One-line signal: where does the model lean and how strongly.

        Uses the model's own final 1X2 probabilities (not the synthesis
        consensus, which blends in the bookmaker odds + form and can point
        the other way). The headline should never contradict the picks.
        """
        ph, pd, pa = r.get("_poisson_probs", (0.0, 0.0, 0.0))
        if not (ph or pd or pa):
            synth = (r.get("_synthesis_rationale") or "").lower()
            if "favours home" in synth or "favors home" in synth:
                return "Home side favoured"
            if "favours away" in synth or "favors away" in synth:
                return "Away side favoured"
            if "draw tendency" in synth or "drawish" in synth:
                return "Draw-leaning matchup"
            return "Balanced model signal"
        if pd >= ph and pd >= pa and pd >= 0.34:
            return "Draw-leaning matchup"
        margin = pa - ph
        if abs(margin) < 0.04:
            return "Balanced model signal"
        side = "Away" if margin > 0 else "Home"
        strength = ("strongly" if abs(margin) >= 0.15
                    else "moderately" if abs(margin) >= 0.08 else "mildly")
        return f"{side} side favoured ({strength})"

    def _verdict_outlook(r: dict) -> str:
        """What the model expects in plain terms — follows the directional data
        (same source as the Signal box), then goals + the market pick."""
        eh, ea = r.get("_exp_goals", (None, None))
        total = (eh + ea) if eh is not None and ea is not None else None
        ph, pd, pa = r.get("_poisson_probs", (0.0, 0.0, 0.0))
        parts = []
        if ph or pd or pa:
            if pd >= ph and pd >= pa and pd >= 0.34:
                parts.append("draw-leaning")
            else:
                margin = pa - ph
                if margin >= 0.04:
                    parts.append("Away side favoured")
                elif margin <= -0.04:
                    parts.append("Home side favoured")
        if total is not None:
            parts.append(f"{total:.1f} expected goals total")
        pk = r.get("pick", "")
        market = r.get("market", "")
        if market == "O/U":
            parts.append(f"lean {pk}")
        elif market == "1X2":
            parts.append(f"{pk} the likely result")
        elif market == "BTTS":
            parts.append(f"{pk} both teams to score")
        elif market == "DC":
            parts.append(f"{pk} covers both outcomes")
        elif market == "DNB":
            parts.append(f"{pk} avoids the draw")
        if not parts:
            return "Check model reasoning"
        return "; ".join(parts)

    def _verdict_verdict(r: dict) -> str:
        """The final recommendation in one line — the top data-driven pick.
        When the model clearly leans a 1X2 side, that lean is reported too,
        so the box can never contradict the Signal box."""
        market = r.get("market", "")
        pick = r.get("pick", "")
        conf = r.get("confidence", "")
        kelly = r.get("kelly_stake", 0)
        edge = ""
        if kelly and kelly > 0:
            edge = f" value present (Kelly {kelly*100:.1f}% — {_kelly_interpretation(kelly*100)})"
        comps = r.get("_synthesis_ranked") or []
        top = comps[0] if comps else {}
        dv = top.get("decision_value")
        if dv is not None:
            edge += f" synth {dv:.2f}"
        text = f"{pick} ({market}) · {conf}{edge}"
        # Directional lean note when the bet isn't itself the lean side
        ph, pd, pa = r.get("_poisson_probs", (0.0, 0.0, 0.0))
        if (ph or pd or pa) and market != "1X2":
            side = None
            if pd >= ph and pd >= pa and pd >= 0.34:
                side = "Draw"
            else:
                margin = pa - ph
                if margin >= 0.04:
                    side = "Away win"
                elif margin <= -0.04:
                    side = "Home win"
            if side and side != pick:
                text += f" · 1X2: {side}"
        return text

    def _ml_reason_style(line: str) -> str:
        """Return inline CSS for ML-only reasoning lines."""
        if line.startswith("⚠"):
            return "color:#facc15;font-weight:600;"
        if line.startswith("──"):
            return "color:#94a3b8;font-weight:700;border-top:1px solid #334155;padding-top:6px;margin-top:8px;"
        if line.startswith("[TRANS"):
            return "color:#818cf8;font-size:0.78em;"
        if line.startswith("†Trans"):
            return "color:#818cf8;font-size:0.78em;font-style:italic;"
        if line.startswith("Form analysis"):
            return "color:#94a3b8;font-weight:600;"
        return "color:#cbd5e1;"

    def _comparison_data(r):
        """Compute consensus (both models ≥69.5%) and best-pick data for a match.

        Shared by the HTML comparison table and the yellow-border / consensus
        reports, so the filtering logic always matches what the report shows.
        Returns None when there is nothing to compare."""
        ml = r.get("_ml_analysis")
        if not ml:
            return None
        fb_all = {f"{p['market']}|{p['pick']}": p for p in (r.get("all_picks") or []) if p.get("model_prob")}
        ml_all = {f"{p['market']}|{p['pick']}": p for p in ml.get("all_picks", []) if p.get("model_prob")}
        if not fb_all and not ml_all:
            return None

        # ── Per-market model strengths (FB vs ML) for Best-alt weighting ──
        _strength_cache = {}

        def _strengths(mkt):
            if mkt not in _strength_cache:
                _strength_cache[mkt] = _model_market_strengths(mkt)
            return _strength_cache[mkt]

        def _weighted_comb(mkt, fp_p, mp_p):
            st = _strengths(mkt)
            return (st["fb_w"] * fp_p + st["ml_w"] * mp_p) / (st["fb_w"] + st["ml_w"])

        # BTTS Yes consensus requires Forebet's own match-level forecast to back
        # it (validated on history.db: FB match BTTS ≥69.5% → ~72-75% actual,
        # <60% → ~50-60%). Team-level BTTS rates are too noisy in small samples.
        fb_match_btts = r.get("forebet_btts_yes_pct")

        def _fb_supports(mkt, pick):
            if mkt == "BTTS" and pick == "Yes" and fb_match_btts is not None:
                return fb_match_btts >= 69.5
            if mkt == "BTTS" and pick == "No" and fb_match_btts is not None:
                return fb_match_btts < 50
            return True

        # BTTS is the market that has under-delivered most, so require a higher bar.
        def _agree_thresh(mkt):
            return 0.75 if mkt == "BTTS" else 0.695

        agreed_keys = sorted(
            (k for k in set(fb_all) & set(ml_all)
             if _fb_supports(*k.split("|", 1))
             and fb_all[k]["model_prob"] >= _agree_thresh(k.split("|", 1)[0])
             and ml_all[k]["model_prob"] >= _agree_thresh(k.split("|", 1)[0])),
            key=lambda k: (fb_all[k]["model_prob"] + ml_all[k]["model_prob"]) / 2,
            reverse=True)

        # The default pick (what the report actually recommends) gets highlighted,
        # and is NOT excluded from Best alt — if it scores highest it appears under
        # both sections, showing it's the superior pick.
        default_key = f"{r.get('market')}|{r.get('pick')}"

        # ── Best pick: score EVERY option from both models (incl. 1X2) ──
        # Combined score = strength-weighted blend of both models' probabilities
        # when both have the pick; otherwise the single model that carries it.
        scored = []
        for k in set(fb_all) | set(ml_all):
            mkt, pick = k.split("|", 1)
            if not _fb_supports(mkt, pick):
                continue
            fp_p = fb_all[k]["model_prob"] if k in fb_all else None
            mp_p = ml_all[k]["model_prob"] if k in ml_all else None
            if fp_p is not None and mp_p is not None:
                comb = _weighted_comb(mkt, fp_p, mp_p)
            else:
                comb = fp_p if fp_p is not None else mp_p
            if comb:
                scored.append((comb, k, fp_p, mp_p))
        scored.sort(key=lambda x: x[0], reverse=True)

        best_alt = None
        for comb, k, fp_p, mp_p in scored:
            if comb >= 0.50:  # only worth flagging a genuine pick
                best_alt = (comb, k, fp_p, mp_p)
                break

        return {
            "fb_all": fb_all,
            "ml_all": ml_all,
            "agreed_keys": agreed_keys,
            "default_key": default_key,
            "best_alt": best_alt,
            "strengths": _strengths,
        }

    def _comparison_table(r):
        """Consensus picks (both models agree ≥69.5%) plus the best alternative pick,
        evaluated across EVERY option from both models (incl. 1X2) — not just Forebet.
        The Best-alt combined score weights each model by its historical strength
        in that market, not a naive 50/50 average."""
        data = _comparison_data(r)
        if not data:
            return ""
        fb_all = data["fb_all"]
        ml_all = data["ml_all"]
        agreed_keys = data["agreed_keys"]
        default_key = data["default_key"]
        best_alt = data["best_alt"]
        _strengths = data["strengths"]

        default_style = ('style="background:rgba(251,191,36,0.16);border:1px solid #fbbf24;"')
        default_star = '<span style="color:#fbbf24">★</span> '

        def _cell(prob):
            return f'<td>{prob:.0%}</td>' if prob is not None else '<td style="color:#64748b">—</td>'

        def _acc_str(acc):
            return f"{acc*100:.0f}%" if acc is not None else "n/a"

        html = ""
        if agreed_keys:
            agreed_rows = ""
            for k in agreed_keys:
                fp = fb_all[k]
                mp = ml_all[k]
                avg = (fp["model_prob"] + mp["model_prob"]) / 2
                mkt, pick = k.split("|", 1)
                is_default = (k == default_key)
                row_style = default_style if is_default else ""
                label = default_star if is_default else ""
                agreed_rows += (f'<tr {row_style}><td>{mkt}</td><td>{label}{pick}</td>'
                                f'<td>{fp["model_prob"]:.0%}</td><td>{mp["model_prob"]:.0%}</td>'
                                f'<td style="color:#93c5fd;font-weight:600">{avg:.0%}</td></tr>')
            html += (f'<div style="font-weight:700;color:#93c5fd;margin-bottom:4px;">'
                     f'🤝 Consensus picks (both ≥69.5%)</div>'
                     f'<table style="width:100%;font-size:0.9em;">'
                     f'<tr><th>Mkt</th><th>Pick</th><th>FB</th><th>ML</th><th>Avg</th></tr>'
                     f'{agreed_rows}</table>')

        if best_alt:
            comb, k, fp_p, mp_p = best_alt
            mkt, pick = k.split("|", 1)
            st = _strengths(mkt)
            is_default = (k == default_key)
            strength_note = (
                f'<div style="margin-top:4px;color:#818cf8;font-size:0.76em;">'
                f'Strength {mkt}: FB {_acc_str(st["fb_acc"])} (n={st["fb_n"]}) · '
                f'ML {_acc_str(st["ml_acc"])} (n={st["ml_n"]}) → '
                f'weighted {st["fb_w"]:.2f}/{st["ml_w"]:.2f} (FB/ML)</div>')
            if is_default:
                title = '★ Best pick (both models) — also the default pick'
                color = '#fbbf24'
                row_style = default_style
            else:
                title = '★ Best alt (both models considered)'
                color = '#a5b4fc'
                row_style = 'style="background:rgba(99,102,241,0.10);"'
            html += (f'<div style="margin-top:8px;font-weight:700;color:{color};">'
                     f'{title}</div>'
                     f'<table style="width:100%;font-size:0.9em;">'
                     f'<tr><th>Mkt</th><th>Pick</th><th>FB</th><th>ML</th><th>Comb</th></tr>'
                     f'<tr {row_style}>'
                     f'<td>{mkt}</td><td>{default_star if is_default else ""}{pick}</td>{_cell(fp_p)}{_cell(mp_p)}'
                     f'<td style="color:{color};font-weight:600">{comb:.0%}</td></tr>'
                     f'</table>{strength_note}')

        if not html:
            return ""
        return (f'<div style="margin-top:10px;padding:8px 10px;'
                f'background:rgba(59,130,246,0.06);border:1px solid rgba(59,130,246,0.25);'
                f'border-radius:6px;font-size:0.82em;">{html}</div>')

    # ── Report filters: yellow-border (default pick) and consensus↔best ──
    # Consistency = the two picks reinforce each other: identical, or one implies
    # the other (e.g. BTTS Yes → O/U Over 1.5, since both scoring forces ≥2 goals).
    _PICK_IMPLIES = {
        ("1X2", "Home win"): {("DC", "1X"), ("DC", "12"), ("DNB", "Home")},
        ("1X2", "Away win"): {("DC", "X2"), ("DC", "12"), ("DNB", "Away")},
        ("1X2", "Draw"):    {("DC", "1X"), ("DC", "X2")},
        ("O/U", "Over 2.5"):  {("O/U", "Over 1.5")},
        ("O/U", "Under 1.5"): {("O/U", "Under 2.5")},
        ("BTTS", "Yes"):    {("O/U", "Over 1.5")},
        ("DNB", "Home"):    {("DC", "1X")},
        ("DNB", "Away"):    {("DC", "X2")},
    }

    def _picks_consistent(k1, k2):
        if k1 == k2:
            return True
        a = tuple(k1.split("|", 1))
        b = tuple(k2.split("|", 1))
        return b in _PICK_IMPLIES.get(a, set()) or a in _PICK_IMPLIES.get(b, set())

    def _has_yellow_pick(r):
        """Match where the default pick is highlighted yellow — i.e. it is a
        consensus pick (both models ≥69.5%) or the best combined pick.

        Gated on default-pick confidence ≥ Medium: Low-confidence picks hit
        only 71% historically (best.html was ~83% overall), so a "best picks"
        report that paid no attention to the confidence badge was structurally
        diluted by its own Low entries."""
        if CONF_RANK.get(r.get("confidence", ""), 99) > CONF_RANK["Medium"]:
            return False
        data = _comparison_data(r)
        if not data:
            return False
        if data["default_key"] in data["agreed_keys"]:
            return True
        ba = data["best_alt"]
        return bool(ba and ba[1] == data["default_key"])

    def _consensus_consistent_with_best(r):
        """Match where a consensus pick (both models ≥69.5%) is consistent with
        the best combined pick (e.g. consensus BTTS Yes + best Over 1.5).

        Same confidence gate as best.html so the two reports stay aligned."""
        if CONF_RANK.get(r.get("confidence", ""), 99) > CONF_RANK["Medium"]:
            return False
        data = _comparison_data(r)
        if not data or not data["best_alt"] or not data["agreed_keys"]:
            return False
        best_key = data["best_alt"][1]
        return any(_picks_consistent(k, best_key) for k in data["agreed_keys"])

    # ── High-conviction (>80%) report ──────────────────────────────────
    # Matches where either model assigns a probability >80% to some outcome,
    # highlighting the two strongest signals:
    #   * BOTH models >80% on the SAME outcome    ("shared")
    #   * BOTH models >80% on DIFFERENT outcomes  ("separate")

    def _high80_data(r):
        """Per-model picks with model_prob > 0.80, keyed "market|pick".

        Returns None when neither model clears the bar, otherwise
        {"fb": ..., "ml": ..., "shared": [keys both clear],
         "separate": (fb_key, fb_prob, ml_key, ml_prob)} where separate holds
        the strongest distinct outcome from each model."""
        ml = r.get("_ml_analysis") or {}
        fb = {f"{p['market']}|{p['pick']}": p["model_prob"]
              for p in (r.get("all_picks") or [])
              if (p.get("model_prob") or 0) > 0.80}
        mld = {f"{p['market']}|{p['pick']}": p["model_prob"]
               for p in ml.get("all_picks", [])
               if (p.get("model_prob") or 0) > 0.80}
        if not fb and not mld:
            return None
        shared = sorted(set(fb) & set(mld),
                        key=lambda k: (fb[k] + mld[k]), reverse=True)
        separate = None
        if fb and mld:
            best_fb = max(fb, key=fb.get)
            best_ml = max(mld, key=mld.get)
            if best_fb != best_ml:
                separate = (best_fb, fb[best_fb], best_ml, mld[best_ml])
        return {"fb": fb, "ml": mld, "shared": shared, "separate": separate}

    def _high80_picks(r):
        return _high80_data(r) is not None

    def _high80_banner(r):
        """Highlight banner for the >80% report card."""
        d = _high80_data(r)
        if not d:
            return ""
        if d["shared"]:
            cols = " · ".join(
                f'{k.split("|", 1)[0]} <strong>{k.split("|", 1)[1]}</strong>'
                f' (FB {d["fb"][k]:.0%} · ML {d["ml"][k]:.0%})'
                for k in d["shared"])
            return (f'<div style="background:rgba(59,130,246,0.14);'
                    f'border:1px solid #3b82f6;color:#93c5fd;padding:6px 10px;'
                    f'border-radius:6px;font-size:0.82rem;margin-bottom:8px;'
                    f'font-weight:700;">🔥 BOTH models &gt;80% on the same '
                    f'outcome: {cols}</div>')
        if d["separate"]:
            fk, fp, mk, mp = d["separate"]
            fm, fpick = fk.split("|", 1)
            mm, mpick = mk.split("|", 1)
            return (f'<div style="background:rgba(59,130,246,0.14);'
                    f'border:1px solid #3b82f6;color:#93c5fd;padding:6px 10px;'
                    f'border-radius:6px;font-size:0.82rem;margin-bottom:8px;'
                    f'font-weight:700;">🔥 Both models &gt;80% on separate '
                    f'outcomes: FB <strong>{fm} {fpick}</strong> ({fp:.0%}) vs '
                    f'ML <strong>{mm} {mpick}</strong> ({mp:.0%})</div>')
        src, dk = ("Forebet", d["fb"]) if d["fb"] else ("ML-only", d["ml"])
        k = max(dk, key=dk.get)
        m, p = k.split("|", 1)
        return (f'<div style="background:rgba(250,204,21,0.1);'
                f'border:1px solid #fbbf24;color:#fde68a;padding:6px 10px;'
                f'border-radius:6px;font-size:0.82rem;margin-bottom:8px;'
                f'font-weight:600;">🔥 {src} &gt;80% on '
                f'<strong>{m} {p}</strong> ({dk[k]:.0%})</div>')

    # ── Bankers: highest probability-of-success report ───────────────────
    # Estimate the probability of success of each match's default pick from its
    # confidence tier's LIVE calibrated accuracy, uplifted by independent,
    # historically-validated confirmations (dual-model >80%, consensus/best,
    # Forebet agreement, positive Kelly edge).
    # CONF_BASE is loaded from seed/data/prediction_config.json via _conf_base().
    def _banker_eval(r):
        """Estimated success probability for the default pick, else None when
        the pick is too weak to bank on."""
        conf = r.get("confidence", "")
        if CONF_RANK.get(conf, 99) > CONF_RANK["Medium"]:
            return None
        base = CONF_HIST.get(conf, _conf_base().get(conf, 0.52))
        scr, sigs = base, []
        d80 = _high80_data(r)
        if d80 and d80["shared"]:
            scr += 0.10
            sigs.append("both models >80% on the same outcome")
        if _has_yellow_pick(r):
            scr += 0.04
            sigs.append("consensus pick / best-combined == default")
        if _consensus_consistent_with_best(r):
            scr += 0.02
            sigs.append("consensus pick consistent with best-combined")
        if _three_way_1x2(r)["all_agree"]:
            scr += 0.03
            sigs.append("All three 1X2 models agree")
        if (r.get("kelly_stake") or 0) > 0:
            scr += 0.02
            sigs.append("positive Kelly value")
        return {"pct": min(scr, 0.97), "base": base, "signals": sigs}

    def _banker_banner(r):
        pct = r.get("_banker_pct")
        if not pct:
            return ""
        sigs = " · ".join(r.get("_banker_signals") or [])
        return (f'<div style="background:rgba(34,197,94,0.14);border:1px solid #22c55e;'
                f'color:#86efac;padding:6px 10px;border-radius:6px;font-size:0.82rem;'
                f'margin-bottom:8px;font-weight:700;">🏆 BANKER #{r.get("_banker_rank","")} '
                f'&middot; estimated success {pct:.0%}'
                f'<div style="font-weight:400;color:#bbf7d0;margin-top:2px;">{sigs}</div></div>')

    def _banker_ticket(results_l):
        banked = [r for r in results_l if r.get("_banker_pct")]
        if not banked:
            return ""
        avg = sum(r["_banker_pct"] for r in banked) / len(banked)
        rows_html = "".join(
            f'<tr><td style="font-weight:700;color:#22c55e;">#{r.get("_banker_rank","")}</td>'
            f'<td>{r.get("home","")} vs {r.get("away","")}</td>'
            f'<td>{r.get("league","")}</td><td>{r.get("date","")}</td>'
            f'<td><strong>{r.get("pick","")}</strong> <span style="color:#94a3b8">({r.get("market","")})</span></td>'
            f'<td>{r["_banker_pct"]:.0%}</td>'
            f'<td>{(r.get("kelly_stake") or 0)*100:.1f}%</td></tr>\n'
            for r in banked)
        return (f'<h2>🏆 Banker Ticket <span style="font-weight:400;font-size:0.8rem;color:#94a3b8;">'
                f'highest probability-of-success picks, ranked &middot; play as singles '
                f'at the Kelly stake</span></h2>'
                f'<div style="background:#052e16;border:1px solid #22c55e;border-radius:8px;'
                f'padding:12px 14px;margin-bottom:16px;">'
                f'<table style="width:100%;font-size:0.84rem;">'
                f'<tr><th>#</th><th>Match</th><th>League</th><th>Date</th><th>Bet</th>'
                f'<th>Est. success</th><th>Kelly stake</th></tr>{rows_html}</table>'
                f'<p style="margin:8px 0 0;font-size:0.78rem;color:#94a3b8;">Avg estimated success: '
                f'<strong style="color:#86efac;">{avg:.0%}</strong> &middot; {len(banked)} banker(s) '
                f'&middot; model estimate — flat-stake discipline.</p></div>')

    def _venue_stats_html(r):
        parts = []
        hh_gf = r.get("home_home_avg_goals_for")
        hh_ga = r.get("home_home_avg_goals_against")
        if hh_gf is not None:
            parts.append(f"Home(H): {hh_gf:.1f}GF/{hh_ga:.1f}GA")
        aa_gf = r.get("away_away_avg_goals_for")
        aa_ga = r.get("away_away_avg_goals_against")
        if aa_gf is not None:
            parts.append(f"Away(A): {aa_gf:.1f}GF/{aa_ga:.1f}GA")
        ou15 = r.get("home_over15_pct")
        if ou15 is not None:
            parts.append(f"O15: {ou15}% (Forebet)")
        btts_h = r.get("home_btts_yes_pct")
        if btts_h is not None:
            parts.append(f"BTTS: {btts_h}% (Forebet)")
        sot_h = r.get("home_shots_ontarget_pct")
        ts_h = r.get("home_total_shots_pg")
        if sot_h is not None and ts_h is not None:
            sot_est = round(ts_h * (sot_h / 100.0) * 0.32, 1)
            parts.append(f"SoT: {sot_h}% ({sot_est:.1f} xG)")
        cs_h = r.get("home_clean_sheets_pct")
        if cs_h is not None:
            parts.append(f"CS: {cs_h}%")
        if parts:
            return '<p class="venue-stats">' + " &middot; ".join(parts) + "</p>"
        return ""

    def _pick_result(p, r):
        """Return result cell HTML for a pick against actual match result."""
        hg = r.get("actual_home_goals")
        ag = r.get("actual_away_goals")
        if hg is None or ag is None:
            return ""
        tot = hg + ag
        out = r.get("actual_outcome", "")
        pmk, ppk = p["market"], p["pick"]
        pc = None
        if pmk == "1X2":
            pc = (ppk == out)
        elif pmk == "O/U":
            if "Over" in ppk:
                pc = (tot > float(ppk.split()[-1]))
            elif "Under" in ppk:
                pc = (tot <= float(ppk.split()[-1]))
        elif pmk == "BTTS":
            both = hg > 0 and ag > 0
            pc = (ppk == "Yes" and both) or (ppk == "No" and not both)
        elif pmk == "DNB":
            if out == "Draw":
                return '<td style="color:#94a3b8;font-weight:700">push</td>'
            pc = (ppk == "Home" and out == "Home win") or (ppk == "Away" and out == "Away win")
        elif pmk == "DC":
            if ppk == "1X": pc = out in ("Home win", "Draw")
            elif ppk == "X2": pc = out in ("Away win", "Draw")
            elif ppk == "12": pc = out in ("Home win", "Away win")
        if pc is True:
            return '<td style="color:#22c55e;font-weight:700">✓</td>'
        elif pc is False:
            return '<td style="color:#ef4444;font-weight:700">✗</td>'
        return '<td style="color:#64748b">—</td>'

    def _terminal_view_html(r, index):
        """The terminal's ordered quick-read, rendered in monospace.

        Mirrors the content and order of the text summary `pr` prints (league
        context, flags, result, pick) through `_compact_match_lines`, so the
        top of a card reads like the terminal did.
        """
        parts = []
        for kind, text in _compact_match_lines(r, index):
            cls = f"t-{kind}"
            if kind == "league":
                rating = (r.get("league_recent") or {}).get("rating")
                if rating in ("hot", "warm", "cold"):
                    cls += f" {rating}"
            if kind == "position":
                content = _position_line_html(r)
            elif kind == "form":
                content = _form_line_html(r)
            elif kind == "h2h":
                content = _h2h_upset_line_html(r)
            else:
                content = _escape_html(text)
            parts.append(f'<div class="{cls}">{content}</div>')
        return '<div class="terminal-view">' + "".join(parts) + "</div>"

    rows = []
    for _idx, r in enumerate(filtered, 1):
        eh, ea = r.get("_exp_goals", (None, None))
        exp_str = f"{eh:.1f}-{ea:.1f}" if eh is not None else "—"
        hf = r.get("home_form", "")
        af = r.get("away_form", "")
        picks_rows = ""
        has_result_h = r.get("actual_home_goals") is not None and r.get("actual_away_goals") is not None
        
        # Sort picks by probability (highest first) for ranking
        all_picks_sorted = sorted(
            r.get("all_picks") or [],
            key=lambda x: x.get("model_prob") or 0,
            reverse=True
        )
        
        for p in all_picks_sorted:
            mp = p.get("model_prob")
            mp_s = f"{mp:.0%}" if mp else ""
            vr = p.get("value_ratio")
            vr_s = f" ({vr:.2f})" if vr else ""

            # Color highlighting for pick based on confidence (matches _c() badges)
            _conf = p.get("confidence", "")
            if _conf == "Near Certain":
                _pick_bg = "rgba(34,197,94,0.15)"  # green
            elif _conf == "High":
                _pick_bg = "rgba(59,130,246,0.15)"  # blue
            elif _conf == "Medium-High":
                _pick_bg = "rgba(234,179,8,0.15)"  # yellow
            elif _conf == "Medium":
                _pick_bg = "rgba(249,115,22,0.12)"  # orange
            else:
                _pick_bg = "rgba(239,68,68,0.1)"  # red/light

            result_cell = ""
            if has_result_h:
                hg_h, ag_h = r["actual_home_goals"], r["actual_away_goals"]
                total_g = hg_h + ag_h
                actual_out = r.get("actual_outcome", "")
                pmk, ppk = p["market"], p["pick"]
                pc = None
                if pmk == "1X2":
                    pc = (ppk == actual_out)
                elif pmk == "O/U":
                    if "Over" in ppk:
                        pc = (total_g > float(ppk.split()[-1]))
                    elif "Under" in ppk:
                        pc = (total_g <= float(ppk.split()[-1]))
                elif pmk == "BTTS":
                    both = hg_h > 0 and ag_h > 0
                    pc = (ppk == "Yes" and both) or (ppk == "No" and not both)
                elif pmk == "DNB":
                    if actual_out == "Draw":
                        pc = None  # Push — stake returned
                    else:
                        pc = (ppk == "Home" and actual_out == "Home win") or (ppk == "Away" and actual_out == "Away win")
                elif pmk == "DC":
                    if ppk == "1X": pc = actual_out in ("Home win", "Draw")
                    elif ppk == "X2": pc = actual_out in ("Away win", "Draw")
                    elif ppk == "12": pc = actual_out in ("Home win", "Away win")
                elif pmk == "1H":
                    hth_h, hth_a = r.get("ht_home_goals"), r.get("ht_away_goals")
                    if hth_h is not None and hth_a is not None:
                        ht_out = "Home win" if hth_h > hth_a else ("Away win" if hth_h < hth_a else "Draw")
                        pc = (ppk == ht_out)
                if pc is True:
                    result_cell = '<td style="color:#22c55e;font-weight:700">✓</td>'
                elif pc is False:
                    result_cell = '<td style="color:#ef4444;font-weight:700">✗</td>'
                elif pmk == "DNB" and actual_out == "Draw":
                    result_cell = '<td style="color:#94a3b8;font-weight:700">push</td>'
                else:
                    result_cell = '<td style="color:#64748b">—</td>'

            _dv_s = f"{p['decision_value']:.2f}" if p.get('decision_value') else ""
            _is_default = (p.get("market"), p.get("pick")) == (r.get("market"), r.get("pick"))
            if _is_default:
                _pick_label = '<span style="color:#fbbf24;font-weight:700">★ </span>' + p['pick']
                _row_style = 'style="box-shadow:inset 2px 0 0 #fbbf24;"'
            else:
                _pick_label = p['pick']
                _row_style = 'style="opacity:0.72;"'
            _conf_s = p.get("confidence", "")
            _conf_color = _c(_conf_s)
            picks_rows += (f"<tr {_row_style}><td>{p['market']}</td>"
                           f"<td style='background:{_pick_bg};border-radius:4px;padding:2px 6px'>{_pick_label}</td>"
                           f"<td style='color:{_conf_color};font-weight:600'>{_conf_s}</td>"
                           f"<td>{mp_s}</td><td>{_dv_s}</td>{result_cell}</tr>\n")

        reason_html = ""
        if r.get("reasoning"):
            for reason in r["reasoning"]:
                if reason.startswith("⟁SYNTHFORM⟁"):
                    _body = _highlight_exp(reason.replace("⟁SYNTHFORM⟁", "", 1).strip())
                    reason_html += f'<li class="synthform-line">✦ {_body}</li>\n'
                else:
                    reason_html += f"<li>{_highlight_exp(reason)}</li>\n"
            reason_html = f'<div class="reasoning"><strong>Reasoning</strong><ul>{reason_html}</ul></div>'

        kelly_tag = f" &middot; Kelly: {r.get('kelly_stake', 0)*100:.1f}%" if r.get('kelly_stake', 0) > 0 else ""
        method_tag = f" &middot; {r.get('method', '')}" if r.get('method') else ""

        result_html = ""
        if r.get("actual_home_goals") is not None and r.get("actual_away_goals") is not None:
            hg, ag = r["actual_home_goals"], r["actual_away_goals"]
            outcome = r.get("actual_outcome", "")
            ht_h, ht_a = r.get("ht_home_goals"), r.get("ht_away_goals")
            ht_tag = f"  HT: {ht_h}-{ht_a}" if ht_h is not None and ht_a is not None else ""
            if r.get("correct_pick") is True:
                verdict = '<span style="color:#22c55e;font-weight:700">Correct!</span>'
            elif r.get("correct_pick") is False:
                # Use the actual primary pick (market + pick) for verdict display
                our_main = f"{r['market']}: {r['pick']}"
                verdict = f'<span style="color:#ef4444;font-weight:700">Incorrect</span> (picked {our_main})'
            else:
                verdict = ""
            result_html = f'<div class="pick-line" style="color:#60a5fa;font-weight:700">RESULT: {hg} - {ag} ({outcome}){ht_tag}  {verdict}</div>'

        exp_home = f"{eh:.2f}" if eh is not None else ""
        exp_away = f"{ea:.2f}" if ea is not None else ""
        exp_total = f"{eh + ea:.2f}" if eh is not None and ea is not None else ""
        
        # ML analysis is reused by the panel and picks table below.
        _ml = r.get("_ml_analysis")

        # Model comparison badge — compare like with like, not primary picks
        # from unrelated markets (see _model_comparison_badge).
        _compare_badge = _model_comparison_badge(r, _c)

        # Disagreement veto badge: both ML panel + Forebet opposed the pick
        if r.get("_disagree_vetoed"):
            _veto_badge = '<div style="margin:8px 0;padding:6px 10px;border-radius:6px;font-size:0.82em;font-weight:600;background:rgba(239,68,68,0.12);color:#fca5a5;">🚫 Disagreement veto: ML panel and Forebet both opposed this pick — confidence capped</div>'
        else:
            _veto_badge = ""

        # Combined summary banner. Success rates are never pooled across sources:
        # Forebet predictions, Forebet probability model and ML-only model each
        # get their own segment, followed by the independent 1X2 agreement tier.
        _banner_bits = []
        _lr = r.get("league_recent", {}) or {}
        _ov = _lr.get("overall", {})
        _league_name = r.get("league", "")

        # Forebet's displayed call over the same 7d window. Per-market splits
        # remain inside this source; they are not merged with Forebet probabilities.
        _fb = _lr.get("forebet", {})
        _fb_ov = _fb.get("overall", {})
        if _fb.get("measured") and _fb_ov.get("total", 0) > 0:
            _fb_mk = "".join(f" | {mk} {mv['pct']:.0f}%({mv['correct']}/{mv['total']})"
                             for mk, mv in _fb.get("markets", {}).items())
            _lead = None
            _lead_text = ""
            _is_thin = _fb_ov["total"] < 25
            _cmp_measured = (not _is_thin and _ov.get("total", 0) >= 25)
            if _ov.get("total", 0) > 0:
                _lead = _fb_ov["pct"] - _ov["pct"]
                _lead_color = ("#86efac" if _cmp_measured and _lead > 1 else
                               "#fca5a5" if _cmp_measured and _lead < -1 else "")
                if _lead_color:
                    _lead_text = f' &middot; <span style="color:{_lead_color};">{_lead:+.0f}pt vs model</span>'
                else:
                    _lead_text = f' &middot; {_lead:+.0f}pt vs model'
            _thin = " (thin)" if _is_thin else ""
            _banner_bits.append(
                f'<span class="summary-segment" data-source="forebet-calls" '
                f'style="color:#cbd5e1;background:rgba(59,130,246,0.12);padding:2px 8px;border-radius:4px;">'
                f'Forebet calls (7d): '
                f'<strong>{_fb_ov["pct"]:.0f}%</strong> ({_fb_ov["correct"]}/{_fb_ov["total"]})'
                f'{_fb_mk}{_lead_text}{_thin}</span>')

        _fb_model_1x2 = _recent_source_performance(_league_name, "probability-model", market="1X2")
        _fb_model_ou = _recent_source_performance(_league_name, "probability-model", market="O/U")
        if _fb_model_1x2.get("measured") or _fb_model_ou.get("measured"):
            _banner_bits.append(
                '<span class="summary-segment" data-source="probability-model" '
                'style="color:#cbd5e1;background:rgba(14,165,233,0.12);padding:2px 8px;border-radius:4px;">'
                'Probability model (7d): '
                f'1X2 {_source_stat_text(_fb_model_1x2)} | O/U {_source_stat_text(_fb_model_ou)}</span>')

        _ml_model_1x2 = _recent_source_performance(_league_name, "ml-model", market="1X2")
        _ml_model_ou = _recent_source_performance(_league_name, "ml-model", market="O/U")
        if _ml_model_1x2.get("measured") or _ml_model_ou.get("measured"):
            _banner_bits.append(
                '<span class="summary-segment" data-source="ml-model" '
                'style="color:#c4b5fd;background:rgba(124,58,237,0.14);padding:2px 8px;border-radius:4px;">'
                'ML model (7d): '
                f'1X2 {_source_stat_text(_ml_model_1x2)} | O/U {_source_stat_text(_ml_model_ou)}</span>')
        # "Forebet agrees" here means all three sources; the model agreement is
        # printed beside it (see _three_way_1x2_text).
        _tw = _three_way_1x2(r)
        _agree_text = _three_way_1x2_text(r)
        _agree_state = ("all3" if _tw["all_agree"] else
                        "models" if _tw["models_agree"] else
                        "none" if _tw["fb"] else "unknown")
        if _agree_text:
            _banner_bits.append(
                f'<span class="summary-segment" data-source="agreement" '
                f'style="background:rgba(30,41,59,0.85);padding:2px 8px;border-radius:4px;">'
                f'{_agree_text}</span>')
        summary_banner_html = ""
        if _banner_bits:
            summary_banner_html = (
                f'<div class="summary-banner" data-1x2-agreement="{_agree_state}" '
                'style="display:flex;flex-wrap:wrap;gap:2px 12px;align-items:center;'
                'padding:5px 10px;border-radius:6px;font-size:0.78rem;font-weight:600;'
                'background:#1e293b;margin-bottom:8px;">'
                + '<span style="color:#64748b;"> | </span>'.join(_banner_bits)
                + '</div>')

        # Base-rate verdict, machine-readable so filters never have to match
        # display text ("✓ Above base rate") that may be reworded.
        _ld = r.get("league_difficulty") or {}
        _above_base = 1 if _ld.get("grade") == "reliable" else 0
        _base_edge = _ld.get("edge_pts", 0)

        # Draw-risk cap is surfaced in the card, not just buried in reasoning.
        _draw_risk_badge = ""
        if r.get("_draw_risk_capped"):
            _pd_raw = r.get("_p_draw")
            _pd_txt = f"{_pd_raw:.0%}" if isinstance(_pd_raw, (int, float)) else "high"
            _draw_risk_badge = (
                f'<div style="display:inline-block;margin:0 0 8px;padding:3px 10px;border-radius:999px;'
                f'font-size:0.78rem;font-weight:700;background:rgba(234,179,8,0.12);color:#fde68a;">'
                f'⚠ Draw risk: p_draw {_pd_txt} — confidence capped to {r["confidence"]}</div>'
            )

        # Build ML-only picks table rows — ranked by probability like the
        # Forebet panel (all_picks arrives dv-sorted from synthesize()).
        _ml_picks_html = ""
        if _ml:
            for p in sorted(_ml.get("all_picks", []),
                            key=lambda x: x.get("model_prob") or 0,
                            reverse=True)[:4]:
                _mp_s = f'{p["model_prob"]:.0%}' if p.get("model_prob") else ""
                _dv_s = f'{p.get("decision_value",0):.2f}' if p.get("decision_value") else ""
                _res_s = _pick_result(p, r) if has_result_h else ""
                _conf_s = p.get("confidence", "")
                _conf_color = _c(_conf_s)
                _ml_picks_html += (f'<tr><td>{p["market"]}</td><td>{p["pick"]}</td>'
                                   f'<td style="color:{_conf_color};font-weight:600">{_conf_s}</td>'
                                   f'<td>{_mp_s}</td><td>{_dv_s}</td>{_res_s}</tr>\n')

        # Two report filters ride on attributes the card already knows: the
        # league's 7d hot/warm/cold rating (same rule as --hot-leagues) and
        # this fixture's 1H pick confidence (compared against the primary
        # pick's confidence, both required to clear Medium-High).
        _hot_7d = str((r.get("league_recent") or {}).get("rating") or "unknown")
        _conf_1h = ""
        for _src in (r.get("all_picks") or [],
                     (r.get("_ml_analysis") or {}).get("all_picks") or [],
                     r.get("_synthesis_ranked") or []):
            _conf_1h = next((str(p.get("confidence") or "") for p in _src
                             if p.get("market") == "1H" and p.get("confidence")), "")
            if _conf_1h:
                break

        rows.append(f"""<div class="card" data-match-id="{r.get('match_id', '')}" data-exp-home="{exp_home}" data-exp-away="{exp_away}" data-exp-total="{exp_total}" data-market="{r['market']}" data-pick="{r['pick']}" data-date="{r.get('date', '')}" data-time="{r.get('time', '')}" data-above-base="{_above_base}" data-base-edge="{_base_edge}" data-draw-risk="{1 if r.get('_draw_risk_capped') else 0}" data-p-draw="{r.get('_p_draw', '')}" data-conf="{r['confidence']}" data-hot="{_hot_7d}" data-conf-1h="{_conf_1h}" data-league="{str(r.get('league', '')).replace('"', '')}" style="border-left: 4px solid {_c(r['confidence'])};">
<div class="card-header">
  <span class="teams">{r['home']} vs {r['away']}</span>
  <span class="conf-badge" style="background:{_c(r['confidence'])}">{_star(r['confidence'])} {r['confidence']}</span>
</div>
<div class="card-meta">{r.get('league', '')} &middot; {r.get('date', '')} {r.get('time', '')} &middot; <a href="{r['url']}">Forebet</a>{method_tag}</div>
{_terminal_view_html(r, _idx)}
<details class="card-details">
<summary>Full analysis &middot; reasoning, models, odds</summary>
{summary_banner_html}
{_draw_risk_badge}
<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;margin:8px 0;font-size:0.82em;">
  <div style="background:#1e293b;border-radius:6px;padding:8px 10px;border-left:3px solid #60a5fa;">
    <div style="color:#94a3b8;font-size:0.75em;text-transform:uppercase;letter-spacing:0.05em;">Signal</div>
    <div style="color:#f1f5f9;font-weight:600;">{_verdict_signal(r)}</div>
  </div>
  <div style="background:#1e293b;border-radius:6px;padding:8px 10px;border-left:3px solid #facc15;">
    <div style="color:#94a3b8;font-size:0.75em;text-transform:uppercase;letter-spacing:0.05em;">Outlook</div>
    <div style="color:#f1f5f9;font-weight:600;">{_verdict_outlook(r)}</div>
  </div>
  <div style="background:#1e293b;border-radius:6px;padding:8px 10px;border-left:3px solid #34d399;">
    <div style="color:#94a3b8;font-size:0.75em;text-transform:uppercase;letter-spacing:0.05em;">Verdict</div>
    <div style="color:#f1f5f9;font-weight:600;">{_verdict_verdict(r)}</div>
  </div>
</div>
{"".join(f'<div class="league-warning" style="background:#7f1d1d;color:#fca5a5;padding:4px 10px;border-radius:4px;font-size:0.78rem;margin-bottom:8px;display:inline-block;">⚠ {r["league_difficulty"]["reason"]}</div>' if r.get("league_difficulty", {}).get("grade") == "weak" else [])}
{"".join(f'<div style="background:#14532d;color:#86efac;padding:4px 10px;border-radius:4px;font-size:0.78rem;margin-bottom:8px;display:inline-block;">✓ Above base rate: {r["league_difficulty"].get("edge_pts", 0):+.1f}pts ({r["league_difficulty"].get("matches", 0)} scored picks)</div>' if r.get("league_difficulty", {}).get("grade") == "reliable" else [])}
{"".join(f'<div style="background:#854d0e;color:#fde68a;padding:6px 10px;border-radius:6px;font-size:0.82rem;margin-bottom:8px;font-weight:600;">🏟 DERBY: {r["_derby"]["warning"]}</div>' if r.get("_derby", {}).get("is_derby") else "")}
{"".join(f'<div style="background:#7f1d1d;color:#fecaca;padding:6px 10px;border-radius:6px;font-size:0.84rem;margin-bottom:8px;font-weight:700;border-left:4px solid #ef4444;">🚩 RED FLAG: {f["msg"]}</div>' for f in r.get("_red_flags", []) if f.get("severity") == "critical")}
{"".join(f'<div style="background:#78350f;color:#fcd34d;padding:5px 10px;border-radius:6px;font-size:0.80rem;margin-bottom:8px;font-weight:600;border-left:3px solid #f59e0b;">⚠ Flag: {f["msg"]}</div>' for f in r.get("_red_flags", []) if f.get("severity") == "high")}
{"".join(f'<div style="color:#64748b;font-size:0.75rem;margin-bottom:8px;">ℹ️ {f["msg"]}</div>' for f in r.get("_red_flags", []) if f.get("severity") == "info")}
{"".join(f'''<div style="background:rgba(59,130,246,0.1);border:1px solid rgba(59,130,246,0.3);padding:6px 10px;border-radius:6px;font-size:0.78rem;margin-bottom:8px;">
<strong>📊 Common Opponent Scoring:</strong> {r["_scoring_analysis"]["home_team"]} scored in {r["_scoring_analysis"]["home_scoring_rate"]:.0%} of shared matches, {r["_scoring_analysis"]["away_team"]} in {r["_scoring_analysis"]["away_scoring_rate"]:.0%} | BTTS rate: {r["_scoring_analysis"]["btts_rate"]:.0%} | O2.5 rate: {r["_scoring_analysis"]["over25_rate"]:.0%}
</div>''' if r.get("_scoring_analysis", {}).get("btts_rate", 0) > 0 else "")}
{result_html}
<table style="margin:6px 0;">
  <tr><th>Home</th><td>Pos {r.get('home_pos', '—')}</td><td>Form {hf or '—'}</td><td>{r.get('odds_home', '—')}</td></tr>
  <tr><th>Draw</th><td></td><td></td><td>{r.get('odds_draw', '—')}</td></tr>
  <tr><th>Away</th><td>Pos {r.get('away_pos', '—')}</td><td>Form {af or '—'}</td><td>{r.get('odds_away', '—')}</td></tr>
</table>
<table><tr><th>O/U 2.5</th><td>{r.get('odds_over25') or '—'}/{r.get('odds_under25') or '—'}</td><th>BTTS</th><td>{r.get('odds_btts_yes') or '—'}/{r.get('odds_btts_no') or '—'}</td></tr></table>
{"<p>H2H: " + str(r.get('h2h_home_wins', 0)) + "W-" + str(r.get('h2h_draws', 0)) + "D-" + str(r.get('h2h_away_wins', 0)) + "L &ndash; GF/GA: " + str(r.get('h2h_goals_for', 0)) + "/" + str(r.get('h2h_goals_against', 0)) + " &ndash; avg " + str(r.get('h2h_avg_total_goals', 0)) + " goals (" + str(r.get('h2h_matches', 0)) + " matches)</p>" if r.get('h2h_matches', 0) >= 3 else ""}
{_venue_stats_html(r)}
{_compare_badge}
{_veto_badge}
{_high80_banner(r)}
{_banker_banner(r)}
<div class="two-models">
{"".join(f'''<div class="model-panel model-forebet">
<div class="model-header">
  <span style="font-weight:600;">📊 Forebet-based</span>
  <span style="color:{_c(r['confidence'])};font-weight:700;font-size:0.85em;">{_star(r['confidence'])} {r['confidence']}</span>
</div>
<div style="font-weight:700;margin-bottom:4px;">{r['pick']} ({r['market']})</div>
<div style="color:#94a3b8;font-size:0.82em;margin-bottom:6px;">Exp: {exp_str} &middot; Kelly: {r.get('kelly_stake', 0)*100:.1f}%</div>
{f"<div style='font-size:0.78em;color:{'#10b981' if r.get('kelly_stake',0)*100>=3.5 else '#f59e0b' if r.get('kelly_stake',0)*100>=1.5 else '#64748b'};margin-bottom:6px;font-style:italic;'>{_kelly_interpretation(r.get('kelly_stake',0)*100)}</div>" if r.get('kelly_stake',0) > 0 else ""}
{reason_html}
{("<table><tr><th>Market</th><th>Pick</th><th>Conf</th><th>Prob</th><th>Score</th>" + ("<th>Result</th>" if has_result_h else "") + "</tr>" + picks_rows + "</table>") if picks_rows else ""}
{("<div style='margin-top:8px;padding:6px 10px;background:rgba(99,102,241,0.1);border-radius:6px;font-size:0.82em;'><strong>Best alt:</strong> <span style='color:" + _c(r.get('_backup', {}).get('confidence', 'Low')) + "'>" + r['_backup']['market'] + ": " + r['_backup']['pick'] + " (" + r['_backup']['confidence'] + ")</span></div>") if r.get('_backup') else ""}
</div>''')}
{("".join(f'''<div class="model-panel model-ml">
<div class="model-header">
  <span style="font-weight:600;">🤖 ML-only</span>
  <span style="color:{_c(r["_ml_analysis"]["confidence"])};font-weight:700;font-size:0.85em;">{_star(r["_ml_analysis"]["confidence"])} {r["_ml_analysis"]["confidence"]}</span>
</div>
<div style="font-weight:700;margin-bottom:4px;">{r["_ml_analysis"]["pick"]} ({r["_ml_analysis"]["market"]})</div>
<div style="color:#94a3b8;font-size:0.82em;margin-bottom:6px;">Exp: {r["_ml_analysis"]["_exp_goals"][0]:.1f}-{r["_ml_analysis"]["_exp_goals"][1]:.1f} &middot; Kelly: {r["_ml_analysis"].get("_kelly_stake", 0)*100:.1f}%</div>
{f"<div style='font-size:0.78em;color:{'#10b981' if r['_ml_analysis'].get('_kelly_stake',0)*100>=3.5 else '#f59e0b' if r['_ml_analysis'].get('_kelly_stake',0)*100>=1.5 else '#64748b'};margin-bottom:6px;font-style:italic;'>{_kelly_interpretation(r['_ml_analysis'].get('_kelly_stake',0)*100)}</div>" if r['_ml_analysis'].get('_kelly_stake',0) > 0 else ""}
<div style="font-size:0.78em;color:#94a3b8;margin-bottom:4px;">Model odds:</div>
<table style="font-size:0.85em;">
  <tr><th>1X2</th><td>H: {r["_ml_analysis"]["_ml_odds"]["ml_1x2"]["odds"]["home"]:.2f}</td><td>D: {r["_ml_analysis"]["_ml_odds"]["ml_1x2"]["odds"]["draw"]:.2f}</td><td>A: {r["_ml_analysis"]["_ml_odds"]["ml_1x2"]["odds"]["away"]:.2f}</td></tr>
  <tr><th>O/U</th><td>O: {r["_ml_analysis"]["_ml_odds"]["ml_ou"]["odds"]["over"]:.2f}</td><td>U: {r["_ml_analysis"]["_ml_odds"]["ml_ou"]["odds"]["under"]:.2f}</td><td></td></tr>
  <tr><th>BTTS</th><td>Y: {r["_ml_analysis"]["_ml_odds"]["ml_btts"]["odds"]["yes"]:.2f}</td><td>N: {r["_ml_analysis"]["_ml_odds"]["ml_btts"]["odds"]["no"]:.2f}</td><td></td></tr>
</table>
{"".join(f'<div class="synthform-line" style="margin:8px 0;padding:6px 10px;font-size:0.82em;">✦ {_highlight_exp(l.replace("⟁SYNTHFORM⟁", "", 1).strip())}</div>' if l.startswith("⟁SYNTHFORM⟁") else f'<div style="font-size:0.82em;margin:4px 0;{_ml_reason_style(l)}">{_highlight_exp(l)}</div>' if l.strip() and not l.startswith("──") else "" for l in r["_ml_analysis"].get("reasoning", []))}
<table style="font-size:0.85em;width:100%;">
  <tr><th>Market</th><th>Pick</th><th>Conf</th><th>Prob</th><th>Score</th>{"<th>Res</th>" if has_result_h else ""}</tr>
  {_ml_picks_html}
</table>
</div>''')) if _ml else ""}
{_comparison_table(r)}
</div>
</details>
</div>""")

    # ── Get market accuracy data for summary ──
    market_accuracy_data = get_market_accuracy()

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Predictions{_title_suffix} — {now}</title>
<style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; background:#0f172a; color:#e2e8f0; padding:20px; }}
h1 {{ font-size:1.4rem; margin-bottom:4px; }}
h2 {{ font-size:1.1rem; margin:16px 0 8px; color:#94a3b8; }}
.sub {{ color:#94a3b8; font-size:0.85rem; margin-bottom:20px; }}
.stats {{ display:flex; gap:16px; flex-wrap:wrap; margin-bottom:24px; }}
.stat {{ background:#1e293b; padding:10px 16px; border-radius:8px; font-size:0.85rem; }}
.stat span {{ font-weight:700; font-size:1.1rem; }}
.card {{ background:#1e293b; border-radius:8px; padding:16px; margin-bottom:12px; }}
.card-header {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:4px; }}
.teams {{ font-size:1.1rem; font-weight:700; }}
.conf-badge {{ font-size:0.75rem; padding:2px 8px; border-radius:4px; color:#fff; font-weight:600; }}
.card-meta {{ color:#94a3b8; font-size:0.8rem; margin-bottom:10px; }}
.terminal-view {{ font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:0.78rem; line-height:1.55; background:#0b1220; border:1px solid #1f2a3c; border-radius:6px; padding:8px 10px; margin:4px 0 8px; white-space:pre-wrap; word-break:break-word; }}
.terminal-view .t-match {{ font-weight:700; color:#f1f5f9; margin-top:6px; }}
.terminal-view .t-match:first-child {{ margin-top:0; }}
.terminal-view .t-league {{ color:#93c5fd; }}
.terminal-view .t-league.hot {{ color:#86efac; }}
.terminal-view .t-league.warm {{ color:#fde68a; }}
.terminal-view .t-league.cold {{ color:#fca5a5; }}
.terminal-view .t-position {{ color:#93c5fd; }}
.terminal-view .t-form {{ color:#e2e8f0; }}
.terminal-view .t-h2h {{ color:#fdba74; }}
.terminal-view .t-critical {{ color:#fecaca; font-weight:700; }}
.terminal-view .t-high {{ color:#fcd34d; }}
.terminal-view .t-info {{ color:#94a3b8; }}
.terminal-view .t-fix {{ color:#67e8f9; }}
.terminal-view .t-result {{ color:#60a5fa; font-weight:700; }}
.terminal-view .t-pick {{ color:#e2e8f0; }}
.card-details > summary {{ padding:4px 0; font-size:0.82rem; }}
.card-body {{ font-size:0.85rem; line-height:1.6; }}
.pick-line {{ font-size:1rem; margin-bottom:8px; }}
table {{ width:100%; border-collapse:collapse; margin:6px 0; }}
th, td {{ text-align:left; padding:2px 8px 2px 0; }}
th {{ color:#94a3b8; font-weight:500; width:60px; }}
 details {{ margin-top:6px; }}
  .reasoning {{ margin-top:6px; }}
  .reasoning strong {{ color:#94a3b8; font-weight:500; }}
  .synthform-line {{ list-style:none; margin:10px 0 4px 0 !important; padding:9px 12px;
    background:linear-gradient(90deg, rgba(250,204,21,0.16), rgba(250,204,21,0.04));
    border-left:4px solid #facc15; border-radius:6px; color:#fde68a; font-weight:600;
    font-size:0.92rem; box-shadow:0 1px 4px rgba(0,0,0,0.25); }}
 summary {{ cursor:pointer; color:#60a5fa; font-weight:500; }}
ul {{ margin:4px 0 0 18px; color:#94a3b8; }}
a {{ color:#60a5fa; }}
.chart-container {{ background:#1e293b; border-radius:8px; padding:16px; margin-bottom:12px; }}
canvas {{ max-height:300px; }}
select {{ cursor:pointer; }}
.two-models {{ display:flex; gap:12px; margin-top:10px; }}
.model-panel {{ flex:1; min-width:0; background:rgba(15,23,42,0.5); border-radius:6px; padding:10px 12px; font-size:0.82em; }}
.model-forebet {{ border-left:3px solid #3b82f6; }}
.model-ml {{ border-left:3px solid #8b5cf6; }}
.model-header {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; font-size:0.95em; }}
@media (max-width:700px) {{ .two-models {{ flex-direction: column; }} }}
</style>
</head>
<body>
<h1>⚽ Predictions Report</h1>
<p class="sub">Generated {now} &middot; {len(filtered)} picks ({(len(filtered)/len(all_urls)*100) if filtered else 0:.0f}% pick rate)</p>
<div class="stats">
<div class="stat">Total <span>{len(filtered)}</span></div>
{"".join(f'<div class="stat" style="border-left:3px solid {_c(c)}">{c} <span style="color:{_c(c)}">{n}</span></div>' for c, n in conf_counts.items())}
{f'<div class="stat">Our 1X2 = Forebet <span>{agreements}/{total_fb} ({100*agreements//total_fb if total_fb else 0}%)</span></div>' if compare_forebet and total_fb else ""}
</div>
{_banker_ticket(filtered)}

<h2>Model Accuracy</h2>
<div style="display:flex;flex-wrap:wrap;gap:10px;margin-bottom:16px;">{"".join(f'<div class="stat" style="border-left:3px solid #888"><span style="color:#888">{m["market"]}</span> <span>{m["correct"]}/{m["total"]} ({m["accuracy"]:.0f}%)</span></div>' for m in market_accuracy_data if m["market"])}
</div>

<h2>Predictions <span id="matchCount" style="font-size:0.8rem;color:#94a3b8;font-weight:400">{len(filtered)} / {len(filtered)}</span></h2>
<div style="display:flex;flex-wrap:wrap;gap:10px;margin-bottom:14px;align-items:center;">
<input type="text" id="matchSearch" placeholder="Search teams…" style="flex:1;min-width:180px;max-width:400px;padding:8px 12px;border-radius:6px;border:1px solid #334155;background:#1e293b;color:#e2e8f0;font-size:0.9rem;outline:none;">
<select id="filterExpTotal" style="padding:8px 12px;border-radius:6px;border:1px solid #334155;background:#1e293b;color:#e2e8f0;font-size:0.9rem;outline:none;">
  <option value="">Exp Goals: Any</option>
  <option value="lt2.0">Under 2.0</option>
  <option value="lt2.5">Under 2.5</option>
  <option value="lt3.0">Under 3.0</option>
  <option value="lt3.5">Under 3.5</option>
  <option value="lt4.0">Under 4.0</option>
  <option value="gt2.5">Over 2.5</option>
  <option value="gt3.0">Over 3.0</option>
  <option value="gt3.5">Over 3.5</option>
</select>
<select id="filterSide" style="padding:8px 12px;border-radius:6px;border:1px solid #334155;background:#1e293b;color:#e2e8f0;font-size:0.9rem;outline:none;">
  <option value="">Side: Any</option>
  <option value="Home">Home</option>
  <option value="Draw">Draw</option>
  <option value="Away">Away</option>
  <option value="Over">Over</option>
  <option value="Under">Under</option>
  <option value="Yes">Yes (BTTS)</option>
  <option value="No">No (BTTS)</option>
</select>
<select id="filterConf" style="padding:8px 12px;border-radius:6px;border:1px solid #334155;background:#1e293b;color:#e2e8f0;font-size:0.9rem;outline:none;">
  <option value="">Confidence: Any</option>
  <option value="high">High tier (Near Certain + High)</option>
  <option value="mh">Medium-High tier and above</option>
  <option value="med">Medium tier and above</option>
  <option value="Low">Low only</option>
</select>
<select id="filterMarket" style="padding:8px 12px;border-radius:6px;border:1px solid #334155;background:#1e293b;color:#e2e8f0;font-size:0.9rem;outline:none;">
  <option value="">Market: Any</option>
  <option value="1X2">1X2</option>
  <option value="O/U">O/U</option>
  <option value="BTTS">BTTS</option>
  <option value="DC">DC</option>
  <option value="DNB">DNB</option>
</select>
<select id="filterLeague" style="padding:8px 12px;border-radius:6px;border:1px solid #334155;background:#1e293b;color:#e2e8f0;font-size:0.9rem;outline:none;">
  <option value="">League: Any</option>
  {"".join(f'<option value="{lg}">{lg}</option>' for lg in sorted(set(str(r.get('league', '')).replace('"', '') for r in filtered if r.get('league'))))}
</select>
<select id="filterEdge" style="padding:8px 12px;border-radius:6px;border:1px solid #334155;background:#1e293b;color:#e2e8f0;font-size:0.9rem;outline:none;">
  <option value="">League edge: Any</option>
  <option value="above">Beats base rate (reliable)</option>
  <option value="e5">Edge +5pts or more</option>
  <option value="e10">Edge +10pts or more</option>
  <option value="below">Below base rate</option>
</select>
<select id="filterDrawRisk" style="padding:8px 12px;border-radius:6px;border:1px solid #334155;background:#1e293b;color:#e2e8f0;font-size:0.9rem;outline:none;">
  <option value="">Draw risk: Any</option>
  <option value="capped">Confidence capped only</option>
  <option value="clear">Not draw-risk capped</option>
</select>
<select id="filterHot" style="padding:8px 12px;border-radius:6px;border:1px solid #334155;background:#1e293b;color:#e2e8f0;font-size:0.9rem;outline:none;">
  <option value="">League form (7d): Any</option>
  <option value="hotwarm">Hot or warm</option>
  <option value="hot">Hot only</option>
  <option value="cold">Cold or unknown</option>
</select>
<select id="filter1HFT" style="padding:8px 12px;border-radius:6px;border:1px solid #334155;background:#1e293b;color:#e2e8f0;font-size:0.9rem;outline:none;">
  <option value="">1H + FT conf: Any</option>
  <option value="both">Both at Medium-High or above</option>
</select>
<select id="filterDate" style="padding:8px 12px;border-radius:6px;border:1px solid #334155;background:#1e293b;color:#e2e8f0;font-size:0.9rem;outline:none;">
  <option value="">Date: Any</option>
  {"".join(f'<option value="{d}">{d}</option>' for d in sorted(set(r.get("date", "") for r in filtered if r.get("date"))))}
</select>
<select id="filterTime" style="padding:8px 12px;border-radius:6px;border:1px solid #334155;background:#1e293b;color:#e2e8f0;font-size:0.9rem;outline:none;">
  <option value="">Time: Any</option>
  <option value="morning">Morning (06-12)</option>
  <option value="afternoon">Afternoon (12-18)</option>
  <option value="evening">Evening (18-00)</option>
  <option value="night">Night (00-06)</option>
</select>
<button id="toggleDetails" type="button" style="padding:8px 12px;border-radius:6px;border:1px solid #334155;background:#1e293b;color:#e2e8f0;font-size:0.9rem;cursor:pointer;">Expand all</button>
</div>
{"".join(rows)}

<script>
const cards = document.querySelectorAll('.card');
const searchInput = document.getElementById('matchSearch');
const filterExp = document.getElementById('filterExpTotal');
const filterSide = document.getElementById('filterSide');
const filterConf = document.getElementById('filterConf');
const filterMarket = document.getElementById('filterMarket');
const filterLeague = document.getElementById('filterLeague');
const filterEdge = document.getElementById('filterEdge');
const filterDrawRisk = document.getElementById('filterDrawRisk');
const filterHot = document.getElementById('filterHot');
const filter1HFT = document.getElementById('filter1HFT');
const filterDate = document.getElementById('filterDate');
const filterTime = document.getElementById('filterTime');
const matchCount = document.getElementById('matchCount');

// Confidence tiers: labels are ordinal, so "Medium-High and above" is a rank
// cutoff, not a text match — Near Certain+High group as the top tier.
const CONF_RANK = {{'Near Certain': 0, 'High': 1, 'Medium-High': 2, 'Medium': 3, 'Low': 4, 'Medium-Low': 4}};
const CONF_MAX = {{'high': 1, 'mh': 2, 'med': 3}};

function applyFilters() {{
  const q = (searchInput.value || '').toLowerCase().trim();
  const expSel = filterExp.value;
  const maxExp = expSel && expSel.startsWith('lt') ? parseFloat(expSel.slice(2)) : null;
  const minExp = expSel && expSel.startsWith('gt') ? parseFloat(expSel.slice(2)) : null;
  const side = filterSide.value;
  const conf = filterConf.value;
  const market = filterMarket.value;
  const league = filterLeague.value;
  const edge = filterEdge.value;
  const drawRisk = filterDrawRisk.value;
  const hot = filterHot.value;
  const htft = filter1HFT.value;
  const date = filterDate.value;
  const timeSlot = filterTime.value;
  let visible = 0;
  cards.forEach(card => {{
    let show = true;
    // Team search
    if (q) {{
      const teams = card.querySelector('.teams');
      if (!teams || !q.split(/\\s+/).every(w => teams.textContent.toLowerCase().includes(w))) show = false;
    }}
    // Exp goals filter (total expected goals, either direction)
    if (show && (maxExp !== null || minExp !== null)) {{
      const t = parseFloat(card.dataset.expTotal);
      if (isNaN(t)) show = false;
      else if (maxExp !== null && t >= maxExp) show = false;
      else if (minExp !== null && t <= minExp) show = false;
    }}
    // Side filter — covers every market's pick vocabulary, not just 1X2
    if (show && side) {{
      const p = (card.dataset.pick || '').toLowerCase();
      const sl = side.toLowerCase();
      const hit =
        (sl === 'home' && (p.includes('home') || p === '1' || p === '1x' || p === '12')) ||
        (sl === 'away' && (p.includes('away') || p === '2' || p === 'x2' || p === '12')) ||
        (sl === 'draw' && (p.includes('draw') || p === 'x' || p === '1x' || p === 'x2')) ||
        (sl === 'over' && p.startsWith('over')) ||
        (sl === 'under' && p.startsWith('under')) ||
        (sl === 'yes' && p === 'yes') ||
        (sl === 'no' && p === 'no');
      if (!hit) show = false;
    }}
    // Confidence tier filter
    if (show && conf) {{
      const rank = CONF_RANK[card.dataset.conf];
      if (rank === undefined) show = false;
      else if (conf === 'Low') {{ if (rank < 4) show = false; }}
      else if (rank > CONF_MAX[conf]) show = false;
    }}
    // Market filter
    if (show && market) {{
      if (card.dataset.market !== market) show = false;
    }}
    // League filter
    if (show && league) {{
      if (card.dataset.league !== league) show = false;
    }}
    // League base-rate edge filter
    if (show && edge) {{
      const above = card.dataset.aboveBase === '1';
      const be = parseFloat(card.dataset.baseEdge);
      if (edge === 'above' && !above) show = false;
      else if (edge === 'below' && above) show = false;
      else if (edge === 'e5' && !(be >= 5)) show = false;
      else if (edge === 'e10' && !(be >= 10)) show = false;
    }}
    // Draw-risk cap filter
    if (show && drawRisk) {{
      const capped = card.dataset.drawRisk === '1';
      if (drawRisk === 'capped' && !capped) show = false;
      else if (drawRisk === 'clear' && capped) show = false;
    }}
    // League (7d) form filter — the same rating the --hot-leagues slate uses
    if (show && hot) {{
      const rating = card.dataset.hot || 'unknown';
      if (hot === 'hotwarm' && rating !== 'hot' && rating !== 'warm') show = false;
      else if (hot === 'hot' && rating !== 'hot') show = false;
      else if (hot === 'cold' && (rating === 'hot' || rating === 'warm')) show = false;
    }}
    // 1H + full-time confidence: both of the fixture's picks must clear Medium-High
    if (show && htft) {{
      const ftRank = CONF_RANK[card.dataset.conf];
      const htRank = CONF_RANK[card.dataset.conf1h];
      if (ftRank === undefined || htRank === undefined || ftRank > 2 || htRank > 2) show = false;
    }}
    // Date filter
    if (show && date) {{
      if (card.dataset.date !== date) show = false;
    }}
    // Time slot filter
    if (show && timeSlot) {{
      const t = card.dataset.time || '';
      const m = t.match(/(\\d{{1,2}}):(\\d{{2}})/);
      if (!m) {{ show = false; }}
      else {{
        const h = parseInt(m[1], 10);
        if (timeSlot === 'morning' && (h < 6 || h >= 12)) show = false;
        else if (timeSlot === 'afternoon' && (h < 12 || h >= 18)) show = false;
        else if (timeSlot === 'evening' && (h < 18 || h >= 24)) show = false;
        else if (timeSlot === 'night' && (h >= 6)) show = false;
      }}
    }}
    card.style.display = show ? '' : 'none';
    if (show) visible++;
  }});
  if (matchCount) matchCount.textContent = visible + ' / ' + cards.length;
}}

[searchInput, filterExp, filterSide, filterConf, filterMarket, filterLeague, filterEdge, filterDrawRisk, filterHot, filter1HFT, filterDate, filterTime].forEach(el => {{
  if (el) el.addEventListener(el.tagName === 'INPUT' ? 'input' : 'change', applyFilters);
}});
const detailsToggle = document.getElementById('toggleDetails');
if (detailsToggle) {{
  detailsToggle.addEventListener('click', () => {{
    const open = detailsToggle.dataset.open !== '1';
    document.querySelectorAll('details.card-details').forEach(d => d.open = open);
    detailsToggle.dataset.open = open ? '1' : '0';
    detailsToggle.textContent = open ? 'Collapse all' : 'Expand all';
  }});
}}
applyFilters();
</script>
</body>
</html>"""

    # ── Save HTML ──
    pred_dir = Path(__file__).parent / "predictions"
    pred_dir.mkdir(exist_ok=True)

    if _save_to:
        # Direct save. Stamp the filename with a timestamp so this run's
        # output never replaces an earlier one (secondary reports, the
        # single-link team card, in-progress batch/latest snapshots).
        _save_to = stamped_path(_save_to)
        _save_to.write_text(html)
        if not _primary:
            return _save_to

    # ── THE report ──
    # The reliability-gated report, written first and opened first because it
    # is the one that states how often the selections it recommends have
    # actually landed. See reliable_report.py.
    picks_path = None
    _planned_card_path = _save_to if _save_to else (stamped_path(pred_dir / "latest.html") if _primary else None)
    n_rel = 0
    try:
        import reliable_report as _rr
        picks_path = _rr.write_report(
            results, pred_dir / "picks.html",
            label=_title_suffix.strip(" ()—-") or "run",
            source=f"{len(results)} matches",
            card_path=_planned_card_path)
        rows = _rr.build_rows(results, _rr.load_ledger())
        n_rel = sum(1 for r in rows if r["tier"] == _rr.TIER_RELIABLE)
        log(f"Reliable picks report: {picks_path.resolve()} "
            f"({n_rel}/{len(results)} cleared the gate)")
    except Exception as _pe:
        log(f"Reliable picks report skipped: {_pe}")

    # The consensus slip is written beside the picks report by
    # reliable_report.write_report when qualifying legs exist.
    consensus_path = None
    if picks_path is not None:
        _cand = picks_path.with_name(
            picks_path.name.replace("picks", "consensus", 1))
        if _cand.is_file():
            consensus_path = _cand
            log(f"Consensus picks: {consensus_path.resolve()}")

    # The live progress view has served its purpose once a completed report
    # exists.  Deleting it here means an interrupted run leaves at most one
    # clearly-labelled progress.html behind, never a directory of partial
    # picks_<ts>.html snapshots.
    if _primary:
        for _stale in ("progress.html", "progress_slip.html"):
            try:
                (pred_dir / _stale).unlink()
            except FileNotFoundError:
                pass

    # ── Card-format output ──
    # The classic full view: every fixture as a card with filters, confidence
    # and reasoning. A slate run writes predictions/latest_<timestamp>.html (a
    # fresh file each run; the previous one simply stays on disk); a single-link
    # run already wrote predictions/<Team>_<timestamp>.html above and must not
    # clobber latest_<timestamp>.html, which holds the multi-link run.
    card_path = None
    if _primary:
        if _save_to:
            card_path = _save_to
        else:
            card_path = _planned_card_path or stamped_path(pred_dir / "latest.html")
            card_path.write_text(html)
            log(f"Card report: {card_path.resolve()}")

    def _write_run_index(picks_path=picks_path, card=card_path):
        """Link the reports this run actually wrote, not the newest files.

        ``write_report`` no longer repoints the index on every progress write,
        so this is the one place the entry page is updated.  Passing explicit
        paths keeps picks/latest from different runs from being mixed on the
        index.
        """
        if not _primary or not picks_path:
            return
        try:
            import reliable_report as _rr
            _rr.write_index(pred_dir, picks=picks_path, card=card_path)
        except Exception as _ie:
            log(f"Index update skipped: {_ie}")

    # Single-link run: team card + picks are written; stop here so
    # latest_<ts>.html and the other angle reports are never touched.
    if _primary and _save_to:
        _write_run_index(picks_path=picks_path, card=card_path)
        if _open_browser:
            if picks_path:
                webbrowser.open(str(picks_path.resolve()))
        if picks_path:
            print(f"→ predictions/{picks_path.name}  ({n_rel}/{len(results)} cleared "
                  f"the reliability gate)")
        if card_path:
            print(f"→ predictions/{card_path.name}  ({len(results)} match"
                  f"{'es' if len(results) != 1 else ''}, full card view)")
        if consensus_path:
            print(f"→ predictions/{consensus_path.name}  (consensus slip)")
        return card_path, None, None, None, None

    if not WRITE_LEGACY_REPORTS:
        if _open_browser:
            if picks_path:
                webbrowser.open(str(picks_path.resolve()))
            if card_path:
                webbrowser.open(str(card_path.resolve()))
        if picks_path:
            print(f"→ predictions/{picks_path.name}  ({n_rel}/{len(results)} cleared "
                  f"the reliability gate)")
        if card_path:
            print(f"→ predictions/{card_path.name}  ({len(results)} match"
                  f"{'es' if len(results) != 1 else ''}, full card view)")
        if consensus_path:
            print(f"→ predictions/{consensus_path.name}  (consensus slip)")
        _write_run_index(picks_path=picks_path, card=card_path)
        return card_path or picks_path, None, None, None, None

    # ── Legacy angle reports (opt-in via --all-reports) ──
    # latest_<ts>.html is already written above.
    report_path = card_path

    # ── Yellow-border (default pick confirmed by both models) report ──
    yellow_results = [r for r in results if _has_yellow_pick(r)]
    yellow_path = None
    if yellow_results:
        yellow_path = pred_dir / "best.html"
        yellow_path = _write_html(yellow_results, all_urls, compare_forebet, high_only=False,
                     _save_to=yellow_path, _open_browser=_open_browser,
                     _title_suffix=" (Best Picks — Yellow)")
        log(f"Best-picks (yellow) report: {yellow_path.resolve()} ({len(yellow_results)} matches)")

    # ── Consensus-consistent-with-best-pick report ──
    consistent_results = [r for r in results if _consensus_consistent_with_best(r)]
    consistent_path = None
    if consistent_results:
        consistent_path = pred_dir / "consistent.html"
        consistent_path = _write_html(consistent_results, all_urls, compare_forebet, high_only=False,
                     _save_to=consistent_path, _open_browser=_open_browser,
                     _title_suffix=" (Consensus ↔ Best)")
        log(f"Consensus↔Best report: {consistent_path.resolve()} ({len(consistent_results)} matches)")

    # ── High-conviction (>80%) report ──
    high80_results = [r for r in results if _high80_picks(r)]
    high80_path = None
    if high80_results:
        high80_path = pred_dir / "high80.html"
        high80_path = _write_html(high80_results, all_urls, compare_forebet, high_only=False,
                     _save_to=high80_path, _open_browser=_open_browser,
                     _title_suffix=" (High Conviction >80%)")
        log(f"High>80% report: {high80_path.resolve()} ({len(high80_results)} matches)")

    # ── Bankers report: highest probability-of-success matches, ranked ──
    banker_results = []
    for r in results:
        be = _banker_eval(r)
        if be and be["pct"] >= _banker_min_pct():
            r["_banker_pct"] = be["pct"]
            r["_banker_base"] = be["base"]
            r["_banker_signals"] = be["signals"]
            banker_results.append(r)
    banker_results.sort(key=lambda x: x["_banker_pct"], reverse=True)
    for i, r in enumerate(banker_results, 1):
        r["_banker_rank"] = i
    banker_path = None
    if banker_results:
        banker_path = pred_dir / "bankers.html"
        banker_path = _write_html(banker_results, all_urls, compare_forebet, high_only=False,
                     _save_to=banker_path, _open_browser=_open_browser,
                     _title_suffix=" (Bankers — Highest Success Probability)")
        log(f"Bankers report: {banker_path.resolve()} ({len(banker_results)} matches)")

    # ── Auto-open in browser ──
    if _open_browser:
        if picks_path:
            webbrowser.open(str(picks_path.resolve()))
        if report_path:
            webbrowser.open(str(report_path.resolve()))
        if yellow_path:
            webbrowser.open(str(yellow_path.resolve()))
        if consistent_path:
            webbrowser.open(str(consistent_path.resolve()))
        if high80_path:
            webbrowser.open(str(high80_path.resolve()))
        if banker_path:
            webbrowser.open(str(banker_path.resolve()))

    # ── Best-picks / consensus / high-conviction reports summary ──
    if picks_path:
        print(f"→ predictions/{picks_path.name}  ← THE report ({n_rel}/{len(results)} cleared the reliability gate)")
    if yellow_path:
        print(f"→ predictions/{yellow_path.name}  ({len([r for r in results if _has_yellow_pick(r)])} yellow-border matches)")
    if consistent_path:
        print(f"→ predictions/{consistent_path.name}  ({len([r for r in results if _consensus_consistent_with_best(r)])} consensus↔best matches)")
    if high80_path:
        n_same = len([r for r in results if _high80_data(r) and _high80_data(r)["shared"]])
        n_sep = len([r for r in results if _high80_data(r) and not _high80_data(r)["shared"] and _high80_data(r)["separate"]])
        print(f"→ predictions/{high80_path.name}  ({len([r for r in results if _high80_picks(r)])} matches >80% | {n_same} shared-outcome, {n_sep} separate-outcome)")
    if banker_path:
        print(f"→ predictions/{banker_path.name}  ({len(banker_results)} highest-probability-of-success matches)")
    _write_run_index(picks_path=picks_path, card=card_path)

    return report_path, yellow_path, consistent_path, high80_path, banker_path


def _update_index(pred_dir: Path, current_time: str):
    """Generate/update index.html with links to all reports."""
    reports = []
    for f in sorted(pred_dir.glob("*.html"), reverse=True):
        if f.name == "index.html":
            continue
        try:
            num = int(f.stem)
        except ValueError:
            continue

        # Extract basic info from the HTML file
        content = f.read_text()
        # Extract title (match names)
        title_match = re.search(r'<title>(.*?)</title>', content)
        title = title_match.group(1) if title_match else f"Report {num}"

        # Extract match info from first card
        teams_match = re.search(r'class="teams">(.*?) vs (.*?)</span>', content)
        home = teams_match.group(1) if teams_match else "?"
        away = teams_match.group(2) if teams_match else "?"

        # Extract date from card-meta
        meta_match = re.search(r'class="card-meta">(.*?)</div>', content)
        meta = meta_match.group(1) if meta_match else ""
        date_str = ""
        if " · " in meta:
            parts = meta.split(" · ")
            date_str = parts[1] if len(parts) > 1 else ""

        # Extract result if present
        result_match = re.search(r'RESULT: (\d+) - (\d+) \((.*?)\)', content)
        score = f"{result_match.group(1)}-{result_match.group(2)}" if result_match else "—"
        outcome = result_match.group(3) if result_match else ""

        # Extract verdict
        verdict_match = re.search(r'(Correct!|Incorrect)', content)
        verdict = verdict_match.group(1) if verdict_match else "—"

        # Extract accuracy from picks table (only if match has result)
        if result_match:
            correct_count = content.count('color:#22c55e;font-weight:700">✓</td>')
            incorrect_count = content.count('color:#ef4444;font-weight:700">✗</td>')
            total_evaluated = correct_count + incorrect_count
            accuracy = f"{correct_count}/{total_evaluated}" if total_evaluated > 0 else "—"
        else:
            accuracy = "Pending"

        reports.append({
            'num': num,
            'home': home,
            'away': away,
            'date': date_str,
            'score': score,
            'verdict': verdict,
            'accuracy': accuracy,
            'filename': f.name,
        })

    # Keep only last 100
    reports = reports[:100]

    # Generate index HTML
    index_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Predictions Index</title>
<style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; background:#0f172a; color:#e2e8f0; padding:20px; }}
h1 {{ font-size:1.4rem; margin-bottom:4px; }}
.sub {{ color:#94a3b8; font-size:0.85rem; margin-bottom:20px; }}
table {{ width:100%; border-collapse:collapse; margin:6px 0; }}
th, td {{ text-align:left; padding:8px 12px; }}
th {{ color:#94a3b8; font-weight:500; border-bottom:1px solid #334155; }}
tr:hover {{ background:#1e293b; }}
a {{ color:#60a5fa; text-decoration:none; }}
a:hover {{ text-decoration:underline; }}
.correct {{ color:#22c55e; }}
.incorrect {{ color:#ef4444; }}
</style>
</head>
<body>
<h1>⚽ Predictions Index</h1>
<p class="sub">Last updated: {current_time} &middot; {len(reports)} reports</p>
<table>
<tr><th>#</th><th>Match</th><th>Date</th><th>Score</th><th>Accuracy</th><th>Result</th><th>Link</th></tr>
"""
    for r in reports:
        verdict_class = "correct" if r['verdict'] == "Correct!" else "incorrect" if r['verdict'] == "Incorrect" else ""
        index_html += f"""<tr>
<td>{r['num']}</td>
<td>{r['home']} vs {r['away']}</td>
<td>{r['date']}</td>
<td>{r['score']}</td>
<td>{r['accuracy']}</td>
<td class="{verdict_class}">{r['verdict']}</td>
<td><a href="{r['filename']}">View</a></td>
</tr>
"""
    index_html += """</table>
</body>
</html>"""

    index_path = pred_dir / "index.html"
    index_path.write_text(index_html)
    log(f"Index updated: {index_path.resolve()}")


def _forebet_match_slug(name: str) -> str:
    """Build the URL slug Forebet uses for a team name.

    Matches the JS buildlnk() rule: lowercase, spaces→'-', drop anything that is
    not a letter/digit/'-' (accents kept), collapse runs of '-', strip edges.
    """
    x = name.lower().strip().replace(" ", "-")
    x = re.sub(r"[^a-z0-9\u00c0-\u024fäöüßéèêëñíìîúùûç-]", "", x)
    x = re.sub(r"-+", "-", x)
    return x.strip("-")


def _getrs_params(today_page: str, session) -> dict | None:
    """Extract the AJAX params Forebet uses to lazy-load today's match list.

    Returns a dict (tp, in, ord, tz, tzs, tze) parsed from the 'More' button's
    ltodrows(...) call on the today page, or None if not found. Fetches through
    ``fetch_with_retry`` so this bootstrap request gets the same Cloudflare
    handling (cf_clearance refresh, TLS-profile rotation, real-browser
    fallback) as every other scrape; a raw ``session.get`` here is what let a
    stale cf_clearance 403 the AJAX path and force the slow HTML fallback.
    """
    from webfetch import fetch_with_retry
    resp = fetch_with_retry(today_page, timeout=30, session=session)
    if resp is None or resp.status_code != 200:
        status = resp.status_code if resp is not None else "no response"
        print(f"[AJAX params unavailable ({status})]")
        return None
    m = re.search(r'ltodrows\("([^"]+)","([^"]+)","[^"]*","([^"]+)","([^"]+)","(\d+)","(\d+)"\)', resp.text)
    if m:
        return {
            "tp": m.group(1),
            "in": m.group(2),
            "ord": m.group(3),
            "tz": m.group(4),
            "tzs": m.group(5),
            "tze": m.group(6),
        }
    if ("Just a moment" in resp.text
            or "cf-browser-verification" in resp.text):
        reason = "Cloudflare challenge page served"
    else:
        reason = f"no ltodrows(...) in {len(resp.text)}-byte page body"
    print(f"[AJAX params unavailable ({reason})]")
    return None


def _fetch_getrs_matches(params: dict, session,
                         now: datetime, cutoff: datetime) -> tuple[list, dict, dict]:
    """Fetch all matches for a date from Forebet's getrs.php AJAX endpoint.

    Args:
        params: dict with tp, in, ord, tz, tzs, tze (see _getrs_params).
        session: cloudscraper session.
        now, cutoff: only matches with now <= kickoff < cutoff are kept.

    Returns (kept_matches, league_map, kept_by_league) where kept_matches is a
    list of dicts (url, home_team, away_team, kickoff, league), and
    kept_by_league maps league name → count.
    """
    url = ("https://www.forebet.com/scripts/getrs.php?ln=en"
           f"&tp={params['tp']}&in={params['in']}&ord={params['ord']}"
           f"&tz={params['tz']}&tzs={params['tzs']}&tze={params['tze']}")
    from webfetch import fetch_with_retry
    resp = fetch_with_retry(url, timeout=30, session=session)
    if resp is None or resp.status_code != 200:
        status = resp.status_code if resp is not None else "no response"
        print(f"[getrs.php {params.get('in')}: HTTP {status}]")
        return [], {}, {}
    try:
        data = json.loads(resp.text)
    except ValueError:
        print(f"[getrs.php {params.get('in')}: invalid JSON "
              f"({len(resp.text)} bytes)]")
        return [], {}, {}
    matches, league_map = data[0], data[1] if len(data) > 1 else {}

    kept = []
    by_league = {}
    for m in matches:
        if m.get("Host_SC") is not None:
            continue
        try:
            kickoff = datetime.strptime(m["DATE_BAH"], "%Y-%m-%d %H:%M:%S")
        except (KeyError, ValueError):
            continue
        if not (now <= kickoff < cutoff):
            continue
        host = (m.get("HOST_NAME") or "").strip()
        guest = (m.get("GUEST_NAME") or "").strip()
        if not host or not guest or not m.get("id"):
            continue
        mid = str(m["id"])
        url = (f"https://www.forebet.com/en/football/matches/"
               f"{_forebet_match_slug(host)}-{_forebet_match_slug(guest)}-{mid}")
        lmeta = league_map.get(m.get("league_id"))
        league = f"{lmeta[0]} — {lmeta[1]}" if lmeta and len(lmeta) >= 2 else ""
        kept.append({"url": url, "home_team": host, "away_team": guest,
                     "kickoff": kickoff, "league": league})
        if league:
            by_league[league] = by_league.get(league, 0) + 1
    return kept, league_map, by_league


def _page_links_with_kickoff(page_url: str, session) -> list:
    """Match rows (url, kickoff, league) from a server-rendered Forebet page.

    Forebet stopped embedding the ``ltodrows(...)`` AJAX bootstrap on the
    today page, so the server-rendered HTML is now the primary source. Each
    match lives in a ``div.rcnt`` row: the ``a.tnmscn`` anchor carries the
    href, a ``<time>``/``date_bah`` span carries the kickoff, and the flag's
    ``getstag(this,<id>,'<Country>','<League>',...)`` call names the
    competition (there is no per-league heading on the day pages).
    """
    from webfetch import fetch_with_retry
    from bs4 import BeautifulSoup

    try:
        resp = fetch_with_retry(page_url, timeout=30, session=session)
    except Exception as e:
        print(f"[page fetch failed ({e})]")
        return []
    if resp is None or resp.status_code != 200 or not resp.text:
        return []

    soup = BeautifulSoup(resp.text, "html.parser")
    out, seen = [], set()
    for row in soup.find_all("div"):
        classes = row.get("class") or []
        if not any(c == "rcnt" or c.startswith("rcnt ") or c.startswith("rcnt_")
                   for c in classes):
            continue
        anchor = row.find("a", class_="tnmscn")
        if anchor is None:
            continue
        href = anchor.get("href") or ""
        if href.startswith("//"):
            href = "https:" + href
        elif href.startswith("/"):
            href = "https://www.forebet.com" + href
        if not href.startswith("http") or not re.search(r"-\d{6,}$",
                                                        href.rstrip("/")):
            continue
        if href in seen:
            continue
        seen.add(href)
        league = ""
        for tag in row.find_all(attrs={"onclick": True}):
            m = re.search(r"getstag\(\s*this\s*,\s*\d+\s*,\s*'([^']*)'\s*,\s*'([^']*)'",
                          tag["onclick"])
            if m:
                league = f"{m.group(1)} — {m.group(2)}"
                break
        kickoff = None
        mark = anchor.find("span", class_="date_bah") or row.find("span", class_="date_bah")
        text = mark.get_text(" ", strip=True) if mark else ""
        for fmt in ("%d/%m/%Y %H:%M", "%d/%m/%Y", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
            try:
                kickoff = datetime.strptime(text.strip(), fmt)
                break
            except ValueError:
                continue
        out.append({"url": href, "kickoff": kickoff, "league": league})
    return out


def _today_page_links_with_kickoff(today_page: str, session) -> list:
    """Match URLs + kickoff hard-coded into the today page HTML.

    Thin alias over ``_page_links_with_kickoff`` kept for its callers: the
    page embeds match rows the getrs.php feed misses (promoted/overnight
    fixtures), and each row carries its kickoff inline, so no per-match
    request is needed.
    """
    return _page_links_with_kickoff(today_page, session)


def _write_links_file(out_file: str, urls, meta: dict | None = None) -> None:
    """Write a links file with a provenance header.

    These files carry the extension ``.html`` for historical reasons but hold
    nothing but one URL per line, which made them look like scraped HTML and
    invited the question "why doesn't pr parse this?". The header comment (the
    link reader already skips ``#``) records when the slate was generated, which
    is what lets ``pr links/today.html`` tell yesterday's finished fixtures from
    today's upcoming ones without guessing. ``meta`` carries the generation
    parameters so a custom slate can be refreshed with the same filter later.
    """
    urls = list(urls)
    os.makedirs(os.path.dirname(out_file) or ".", exist_ok=True)
    suffix = ""
    if meta:
        suffix = " [" + " ".join(f"{k}={v}" for k, v in meta.items()) + "]"
    with open(out_file, "w") as f:
        f.write(f"# generated {datetime.now().isoformat(timespec='seconds')} "
                f"— {len(urls)} match URL(s){suffix}\n")
        for u in urls:
            f.write(u + "\n")


def _slate_meta(path: str) -> dict:
    """Read key=value generation parameters from a links file header."""
    try:
        with open(path) as f:
            first = f.readline()
    except OSError:
        return {}
    m = re.search(r"\[([^\]]+)\]\s*$", first.strip())
    if not m:
        return {}
    out = {}
    for part in m.group(1).split():
        if "=" in part:
            k, v = part.split("=", 1)
            out[k] = v
    return out


def _links_generated_at(path: str):
    """Parse the generation stamp from a links file, or its mtime as a fallback.

    Files written before the header existed still work: their mtime is used, so
    an old hand-made file is judged on when it was last touched.
    """
    try:
        with open(path) as f:
            first = f.readline()
    except OSError:
        return None
    m = re.match(r"#\s*generated\s+([0-9T:\-]+)", first.strip())
    if m:
        try:
            return datetime.fromisoformat(m.group(1))
        except ValueError:
            pass
    try:
        return datetime.fromtimestamp(os.path.getmtime(path))
    except OSError:
        return None


def _slate_needs_refresh(path: str, kind: str):
    """Is a generated slate stale? Returns (stale, reason).

    ``today`` is stale the moment the calendar rolls over — yesterday's slate is
    a list of matches that have already been played, which is precisely the
    failure mode that makes a run look broken and leaves the gated report
    empty. ``weekday`` and ``weekend`` are rolling multi-day lists, so they
    only go stale once they are more than half a day old.
    """
    stamp = _links_generated_at(path)
    if stamp is None:
        return False, ""
    if kind == "today":
        if stamp.date() != datetime.now().date():
            return True, (f"it was built on {stamp.date()} and today is "
                          f"{datetime.now().date()}")
        return False, ""
    # Rolling slates (weekday / weekend) still have fixtures ahead of them.
    hours = (datetime.now() - stamp).total_seconds() / 3600.0
    if hours > 12:
        return True, f"it is {hours:.0f}h old"
    return False, ""


def _norm_league_key(text: str) -> str:
    """Normalise a competition label for matching feed rows to measured history.

    getrs.php labels a league ``"Romania — Superliga Women"`` while
    calibration_log stores ``"Romania Superliga Women"`` (and older rows carry
    standings noise such as ``"10th place ... 6th place"``). Stripping the
    standings markers and folding punctuation/diacritics makes both land on the
    same key.
    """
    import unicodedata
    from league_names import clean_league_name
    s = unicodedata.normalize("NFKD", clean_league_name(text or ""))
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _measured_league_accuracy(min_matches: int) -> dict:
    """Normalised league key -> (base-relative score, n).

    50 means the competition's picks land exactly at their own base rate; 70
    means a +20pt measured edge.  Markets and selections are no longer pooled
    behind one absolute hit-rate threshold.
    """
    try:
        import league_stats
        stats = league_stats.all_league_stats()
    except Exception as exc:
        print(f"[league accuracy lookup failed: {exc}]")
        return {}
    idx = {}
    for key, st in stats.items():
        if st["n"] >= min_matches:
            idx[key] = (round(50.0 + st["edge_pts"], 1), st["n"])
    return idx


def _filter_high_leagues(rows: list, min_accuracy: float, min_matches: int) -> list:
    """Keep fixtures whose league clears a measured-accuracy bar.

    A league the model has never resolved is unknown, not proven good, so it is
    dropped along with leagues measured below the bar. The printed summary names
    the qualifying leagues and the best rejected ones so the threshold can be
    tuned without guessing.
    """
    idx = _measured_league_accuracy(min_matches)
    if not idx:
        print("[no measured league accuracy — keeping every fixture]")
        return rows
    kept, passing, near = [], {}, {}
    for r in rows:
        key = _norm_league_key(r.get("league", ""))
        stat = idx.get(key)
        if not stat or stat[0] < min_accuracy:
            if stat:
                near[r.get("league") or key] = stat
            continue
        kept.append(r)
        name = r.get("league") or key
        entry = passing.setdefault(name, [stat[0], stat[1], 0])
        entry[2] += 1

    print(f"[high-league filter: ≥{min_accuracy:g}% base-relative score "
          f"(50 = own base rate) over ≥{min_matches} resolved picks]")
    if passing:
        print("  kept:")
        for name, (pct, n, cnt) in sorted(passing.items(), key=lambda x: -x[1][2]):
            print(f"    {name:42s} {pct:5.1f}%  n={n:4d}  {cnt} fixture(s)")
    dropped = len(rows) - len(kept)
    print(f"  dropped {dropped} fixture(s) from {len(near)} below-bar or "
          "unmeasured league(s)")
    if near:
        best = sorted(near.items(), key=lambda x: -x[1][0])[:5]
        print("  best rejected: " + ", ".join(
            f"{name} {pct:.1f}% (n={n})" for name, (pct, n) in best))
    return kept


def _filter_hot_leagues(rows: list, days: int = 7,
                        min_recent_matches: int = 5,
                        long_run_accuracy: float = 60.0,
                        min_long_run_matches: int = 30) -> list:
    """Keep fixtures from leagues in good form OR with a proven record.

    A league with a usable recent sample (>= ``min_recent_matches`` scored
    picks in the last ``days``) is kept when its rating is HOT or WARM and
    dropped when it is COLD. A league whose recent window is too thin to
    rate falls back to its long-run record: kept when that record clears
    ``long_run_accuracy`` over ``min_long_run_matches`` picks. A league with
    neither is dropped — unknown is not proven.

    The recent-only rule this replaces blocked nearly every fixture: only
    ~250 of 1,299 measured competitions have 5+ scored picks in a week, and
    n=5 is below the house sample floor anyway. The long-run fallback uses
    the same base-relative score as ``--high-leagues`` (50 = own base rate).
    """
    try:
        import league_stats
    except Exception as exc:
        print(f"[league accuracy lookup failed: {exc}]")
        return rows

    recent_cache, long_cache = {}, {}
    kept, passing, rejected = [], {}, {}
    for r in rows:
        name = r.get("league") or ""
        if name not in recent_cache:
            recent_cache[name] = league_stats.league_stat(name, days=days)
            long_cache[name] = league_stats.league_stat(name)
        recent, long_run = recent_cache[name], long_cache[name]
        if recent["n"] >= min_recent_matches:
            reason = "recent"
            ok = _recent_rating(recent) in ("hot", "warm")
            edge, n = recent["edge_pts"], recent["n"]
        else:
            reason = "long-run"
            ok = (long_run["n"] >= min_long_run_matches
                  and 50.0 + long_run["edge_pts"] >= long_run_accuracy)
            edge, n = long_run["edge_pts"], long_run["n"]
        if not ok:
            rejected[name] = [reason, edge, n]
            continue
        kept.append(r)
        entry = passing.setdefault(name, [reason, edge, n, 0])
        entry[3] += 1

    print(f"[hot-league filter: last {days}d HOT/WARM, or thin-recent leagues "
          f"with long-run score ≥{long_run_accuracy:g} over "
          f"≥{min_long_run_matches} picks]")
    if passing:
        print("  kept:")
        for name, (reason, edge, n, cnt) in sorted(
                passing.items(), key=lambda x: -x[1][3]):
            print(f"    {name:42s} {edge:+5.1f}pt  n={n:4d}  {reason:7s} "
                  f"{cnt} fixture(s)")
    print(f"  dropped {len(rows) - len(kept)} fixture(s) from {len(recent_cache)} "
          "league(s) cold or unproven")
    if rejected:
        best = sorted(rejected.items(), key=lambda x: -x[1][1])[:5]
        print("  best rejected: " + ", ".join(
            f"{name} {edge:+.1f}pt n={n} ({reason})"
            for name, (reason, edge, n) in best))
    return kept


def fetch_today_links(leagues_file: str = "data/leagues_db.json",
                      out_file: str | None = None,
                      today_page: str = "https://www.forebet.com/en/football-tips-and-predictions-for-today",
                      now: datetime | None = None,
                      days: int = 1,
                      high_leagues: bool = False,
                      hot_leagues: bool = False,
                      min_league_accuracy: float = 70.0,
                      min_league_matches: int = 30) -> str:
    """Fetch upcoming matches and write match URLs to a links file.

    Primary source: Forebet's getrs.php AJAX endpoint (the same one that powers
    the "Predictions for TODAY" counter on the page). It returns the complete
    fixture list, not just the ~40 rows rendered in the initial HTML. Falls back
    to scraping the today page + leagues_db.json league pages if the AJAX fails.

    ``days=1`` keeps the original window: now through tomorrow 06:00. ``days>1``
    loops the same feed once per day out to that horizon. With ``high_leagues``,
    only fixtures in leagues whose measured accuracy clears the bar are kept;
    with ``hot_leagues``, only fixtures from leagues in good recent form or
    with a proven long-run record (see ``_filter_hot_leagues``).
    """
    import time
    from datetime import timedelta
    from webfetch import create_session
    from forebet_scraper import scrape_league_upcoming

    days = max(1, int(days or 1))
    if out_file is None:
        tags = []
        if high_leagues:
            tags.append("high")
        if hot_leagues:
            tags.append("hot")
        if tags:
            out_file = f"links/{'_'.join(tags)}_{days}d.html"
        elif days > 1:
            out_file = f"links/today_{days}d.html"
        else:
            out_file = "links/today.html"

    now = now or datetime.now()
    day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if days <= 1:
        cutoff = day_start + timedelta(days=1, hours=6)
    else:
        cutoff = datetime.combine(
            now.date() + timedelta(days=days - 1), datetime.max.time())

    session = create_session()

    uniq = []
    per_league = {}
    used_ajax = False

    try:
        params = _getrs_params(today_page, session)
        if params:
            used_ajax = True
            day_batches = []
            if days <= 1:
                today_matches, _, today_by_league = _fetch_getrs_matches(
                    params, session, now, cutoff)
                tomorrow_params = dict(params)
                tomorrow_params["in"] = (day_start + timedelta(days=1)).strftime("%Y-%m-%d")
                tomorrow_params["tzs"] = str(int(params["tzs"]) + 86400)
                tomorrow_params["tze"] = str(int(params["tze"]) + 86400)
                tomorrow_matches, _, tomorrow_by_league = _fetch_getrs_matches(
                    tomorrow_params, session, now, cutoff)
                day_batches = [today_matches, tomorrow_matches]
                per_league = {**today_by_league}
                for league, n in tomorrow_by_league.items():
                    per_league[league] = per_league.get(league, 0) + n
            else:
                end_date = now.date() + timedelta(days=days - 1)
                base_tzs = int(params["tzs"])
                base_tze = int(params["tze"])
                d = now.date()
                while d <= end_date:
                    day_params = dict(params)
                    day_params["in"] = d.strftime("%Y-%m-%d")
                    shift = (d - now.date()).days * 86400
                    day_params["tzs"] = str(base_tzs + shift)
                    day_params["tze"] = str(base_tze + shift)
                    day_matches, _, day_by_league = _fetch_getrs_matches(
                        day_params, session, now, cutoff)
                    print(f"  {d.strftime('%a %Y-%m-%d')}: {len(day_matches)} matches")
                    day_batches.append(day_matches)
                    for league, n in day_by_league.items():
                        per_league[league] = per_league.get(league, 0) + n
                    d += timedelta(days=1)
            seen = set()
            for batch in day_batches:
                for r in batch:
                    if r["url"] not in seen:
                        seen.add(r["url"])
                        uniq.append(r)
        else:
            print("[AJAX unavailable — falling back to HTML scraping]")
    except Exception as e:
        print(f"[AJAX failed ({e}) — falling back to HTML scraping]")

    if uniq:
        ajax_urls = {r["url"] for r in uniq}
        extra = [
            m for m in _today_page_links_with_kickoff(today_page, session)
            if m["url"] not in ajax_urls
            and m["kickoff"] and now <= m["kickoff"] < cutoff
        ]
        if extra:
            print(f"[merging {len(extra)} today-page link(s) missing from AJAX]")
            for m in extra:
                uniq.append({"url": m["url"], "home_team": "", "away_team": "",
                             "kickoff": m["kickoff"],
                             "league": m.get("league") or ""})
    else:
        if not used_ajax:
            print("[HTML fallback — AJAX never ran]")
        else:
            print("[HTML fallback — AJAX returned nothing in the window]")
        all_by_url = {}

        def collect(name: str, rows: list) -> None:
            for r in rows:
                if not r.get("kickoff") or not (now <= r["kickoff"] < cutoff):
                    continue
                if r["url"] in all_by_url:
                    continue
                row = dict(r)
                row["league"] = row.get("league") or name
                all_by_url[r["url"]] = row
                per_league[row["league"]] = per_league.get(row["league"], 0) + 1

        # Server-rendered day pages first: one request each carries the whole
        # day (Forebet no longer embeds the ltodrows(...) AJAX bootstrap).
        base_page = today_page.rsplit("-for-today", 1)[0]
        for page in (today_page, base_page + "-for-tomorrow"):
            collect("", _page_links_with_kickoff(page, session))

        # League pages are the last resort: 200+ requests, so only pay for
        # them when the day pages produced nothing.
        if not all_by_url:
            with open(leagues_file) as f:
                leagues = json.load(f)

            paths = []
            for code, info in leagues.items():
                path = info.get("league_url_path")
                if not path:
                    continue
                name = f"{info.get('country', '')} — {info.get('league', code)}"
                paths.append((name, path))

            total = len(paths)
            for i, (name, path) in enumerate(paths, 1):
                if i == 1 or i % 25 == 0:
                    print(f"[{i}/{total}] {name}", flush=True)
                collect(name, scrape_league_upcoming(path, league_name=name,
                                                     session=session))
                time.sleep(0.5)

        uniq = list(all_by_url.values())

    if high_leagues and uniq:
        uniq = _filter_high_leagues(uniq, min_league_accuracy, min_league_matches)
    if hot_leagues and uniq:
        uniq = _filter_hot_leagues(uniq)
    if high_leagues or hot_leagues:
        # The country summary describes the slate that was written, not the
        # raw feed: a filtered-out fixture must not still be counted.
        per_league = {}
        for r in uniq:
            name = r.get("league") or "unknown"
            per_league[name] = per_league.get(name, 0) + 1

    os.makedirs(os.path.dirname(out_file) or ".", exist_ok=True)
    meta = {"days": days}
    if high_leagues:
        meta.update(high=1, acc=f"{min_league_accuracy:g}", n=min_league_matches)
    if hot_leagues:
        meta["hot"] = 1
    _write_links_file(out_file, [r["url"] for r in uniq], meta=meta)

    if days <= 1:
        span = "today + tonight (00:00–06:00)"
    else:
        span = f"the next {days} days ({now.date()} → {now.date() + timedelta(days=days-1)})"
    print(f"\nFetched {len(uniq)} matches for {span}")
    by_country = {}
    for name, n in per_league.items():
        country, _, league = name.partition(" — ")
        by_country.setdefault(country, [0, 0])
        by_country[country][0] += n
        by_country[country][1] += 1
    for country, (n, leagues_n) in sorted(by_country.items(), key=lambda x: -x[1][0])[:25]:
        print(f"  {country:16s} {n:3d} matches across {leagues_n} leagues")
    if not uniq:
        print("[warning] no fixtures survived — check the league filters "
              "(--hot-leagues / --min-league-accuracy)")
    elif days <= 1 and len(uniq) < 25:
        print(f"[warning] only {len(uniq)} fixtures — a busy evening should be "
              "40–90; re-run `pr --today` if this looks low")
    print(f"\nLinks written to {out_file} — run predictions with: pr {out_file}")
    return out_file


def _rolling_slate_dates(now: datetime, weekend: bool = False):
    """Dates covered by the next Mon–Fri or Sat–Sun slate.

    Kept separate from the fetch so the window rules can be tested offline.
    Weekday keeps its old behaviour: the current week's Mon–Fri while that
    window is under way, otherwise next week's Mon–Fri. Weekend is the coming
    Sat–Sun; on Sunday the current weekend is effectively over, so it rolls to
    the next one — the same forward-looking rule --weekday uses on the weekend.
    """
    from datetime import timedelta

    today = now.date()
    dow = today.weekday()  # 0 = Monday
    if weekend:
        if dow == 5:
            start = today                      # Saturday: today + Sunday
        elif dow == 6:
            start = today + timedelta(days=6)  # Sunday: next weekend
        else:
            start = today + timedelta(days=5 - dow)
        return start, start + timedelta(days=1)
    if dow < 5:
        return (today - timedelta(days=dow),
                today + timedelta(days=4 - dow))
    start = today + timedelta(days=7 - dow)
    return start, start + timedelta(days=4)


def _fetch_rolling_links(weekend: bool = False,
                         leagues_file: str = "data/leagues_db.json",
                         out_file: str | None = None,
                         today_page: str = "https://www.forebet.com/en/football-tips-and-predictions-for-today",
                         now: datetime | None = None,
                         hot_leagues: bool = False) -> str:
    """Shared fetch for the rolling Mon–Fri / Sat–Sun slates.

    Primary source: Forebet's getrs.php AJAX endpoint (one call per target
    day), the same endpoint that powers --today. Falls back to scraping the
    league pages from leagues_db.json if the AJAX fetch fails. Matches already
    in progress (kickoff < now) are dropped. ``out_file=None`` picks the mode's
    default path; the CLI passes ``args.out`` through unchanged. With
    ``hot_leagues``, only fixtures from leagues in good recent form or with a
    proven long-run record are kept.
    """
    import time
    from datetime import timedelta
    from webfetch import create_session
    from forebet_scraper import scrape_league_upcoming

    label = "Sat–Sun" if weekend else "Mon–Fri"
    if not out_file:
        base = "weekend" if weekend else "weekday"
        out_file = f"links/hot_{base}.html" if hot_leagues else f"links/{base}.html"

    now = now or datetime.now()
    start_date, end_date = _rolling_slate_dates(now, weekend)
    cutoff = datetime.combine(end_date, datetime.max.time())

    session = create_session()
    uniq = []
    per_league = {}
    used_ajax = False

    try:
        params = _getrs_params(today_page, session)
        if params:
            used_ajax = True
            base_tzs = int(params["tzs"]) + (start_date - now.date()).days * 86400
            base_tze = int(params["tze"]) + (start_date - now.date()).days * 86400
            d = start_date
            while d <= end_date:
                day_params = dict(params)
                day_params["in"] = d.strftime("%Y-%m-%d")
                shift = (d - start_date).days
                day_params["tzs"] = str(base_tzs + shift * 86400)
                day_params["tze"] = str(base_tze + shift * 86400)
                day_matches, _, day_by_league = _fetch_getrs_matches(
                    day_params, session, now, cutoff)
                print(f"  {d.strftime('%A %Y-%m-%d')}: {len(day_matches)} matches")
                seen = {m["url"] for m in uniq}
                for r in day_matches:
                    if r["url"] not in seen:
                        seen.add(r["url"])
                        uniq.append(r)
                for league, n in day_by_league.items():
                    per_league[league] = per_league.get(league, 0) + n
                d += timedelta(days=1)
        else:
            print("[AJAX unavailable — falling back to HTML scraping]")
    except Exception as e:
        print(f"[AJAX failed ({e}) — falling back to HTML scraping]")

    if not uniq:
        if not used_ajax:
            print("[HTML fallback — AJAX never ran]")
        else:
            print("[HTML fallback — AJAX returned nothing in the window]")
        all_by_url = {}

        def collect(name: str, rows: list) -> None:
            for r in rows:
                if not r.get("kickoff") or not (now <= r["kickoff"] < cutoff):
                    continue
                if r["url"] in all_by_url:
                    continue
                row = dict(r)
                row["league"] = row.get("league") or name
                all_by_url[r["url"]] = row
                per_league[row["league"]] = per_league.get(row["league"], 0) + 1

        # Server-rendered day pages first (one request each); the getrs.php
        # AJAX bootstrap is no longer embedded in them.
        base_page = today_page.rsplit("-for-today", 1)[0]
        page_urls = [today_page, base_page + "-for-tomorrow"]
        if weekend:
            page_urls.append(base_page + "-for-the-weekend")
        for page in page_urls:
            collect("", _page_links_with_kickoff(page, session))

        # League pages are the last resort: 200+ requests, so only pay for
        # them when the day pages produced nothing.
        if not all_by_url:
            with open(leagues_file) as f:
                leagues = json.load(f)

            paths = []
            for code, info in leagues.items():
                path = info.get("league_url_path")
                if not path:
                    continue
                name = f"{info.get('country', '')} — {info.get('league', code)}"
                paths.append((name, path))

            total = len(paths)
            for i, (name, path) in enumerate(paths, 1):
                if i == 1 or i % 25 == 0:
                    print(f"[{i}/{total}] {name}", flush=True)
                collect(name, scrape_league_upcoming(path, league_name=name,
                                                     session=session))
                time.sleep(0.5)

        uniq = list(all_by_url.values())

    if hot_leagues and uniq:
        uniq = _filter_hot_leagues(uniq)
        # Summarise the slate that was written, not the raw feed.
        per_league = {}
        for r in uniq:
            name = r.get("league") or "unknown"
            per_league[name] = per_league.get(name, 0) + 1

    # _write_links_file() makes the parent directory. Passing args.out=None
    # straight through used to crash here on os.path.dirname(None).
    if hot_leagues:
        _write_links_file(out_file, [r["url"] for r in uniq], meta={"hot": 1})
    else:
        _write_links_file(out_file, [r["url"] for r in uniq])

    print(f"\nFetched {len(uniq)} matches {label} ({start_date} → {end_date})")
    by_country = {}
    for name, n in per_league.items():
        country, _, league = name.partition(" — ")
        by_country.setdefault(country, [0, 0])
        by_country[country][0] += n
        by_country[country][1] += 1
    for country, (n, leagues_n) in sorted(by_country.items(), key=lambda x: -x[1][0])[:25]:
        print(f"  {country:16s} {n:3d} matches across {leagues_n} leagues")
    print(f"\nLinks written to {out_file} — run predictions with: pr {out_file}")
    return out_file


def fetch_weekday_links(leagues_file: str = "data/leagues_db.json",
                        out_file: str | None = None,
                        today_page: str = "https://www.forebet.com/en/football-tips-and-predictions-for-today",
                        now: datetime | None = None,
                        hot_leagues: bool = False) -> str:
    """Fetch all upcoming Mon–Fri matches → links/weekday.html.

    Covers this week's remaining fixtures mid-week, next week's on the
    weekend. AJAX per day, with the league-page fallback if it is unavailable.
    """
    return _fetch_rolling_links(False, leagues_file=leagues_file,
                                out_file=out_file, today_page=today_page,
                                now=now, hot_leagues=hot_leagues)


def fetch_weekend_links(leagues_file: str = "data/leagues_db.json",
                        out_file: str | None = None,
                        today_page: str = "https://www.forebet.com/en/football-tips-and-predictions-for-today",
                        now: datetime | None = None,
                        hot_leagues: bool = False) -> str:
    """Fetch all upcoming Sat–Sun matches → links/weekend.html.

    Covers the coming Saturday and Sunday (today + Sunday on a Saturday; on
    Sunday, the following weekend). Same AJAX-per-day path and league-page
    fallback as the weekday slate.
    """
    return _fetch_rolling_links(True, leagues_file=leagues_file,
                                out_file=out_file, today_page=today_page,
                                now=now, hot_leagues=hot_leagues)


def _resolve_links_path(path: str) -> str:
    """Find a links file, searching the usual places if it isn't in the cwd.

    A bare name like ``jp03.html`` is the normal thing to type, but the repo has
    its slates in ``links/`` and ad-hoc ones often sit in the home directory.
    Guessing silently would be worse than useless, so this only searches when
    the given path genuinely does not exist, and it says which file it used.
    """
    if os.path.isfile(path):
        return path
    base = os.path.basename(path)
    here = os.path.dirname(os.path.abspath(__file__))
    for folder in (os.getcwd(), os.path.join(here, "links"),
                   os.path.join(here, "data"), os.path.expanduser("~")):
        cand = os.path.join(folder, base)
        if os.path.isfile(cand):
            log(f"[{path} not found here — using {cand}]")
            return cand
    searched = "\n  ".join(
        [os.getcwd(), os.path.join(here, "links"),
         os.path.join(here, "data"), os.path.expanduser("~")])
    log(f"No links file called '{base}'. Looked in:\n  {searched}")
    log("Give a full path, or drop the file into links/ and try again.")
    raise SystemExit(1)


def _read_links_file(path: str) -> list:
    """Read match URLs from a links file, one per line or embedded in HTML.

    The generated slates are plain URL lists wearing an ``.html`` extension, so
    the line-based read is the normal path. But the name invites handing it a
    saved page, and reading that line by line yields a few hundred fragments of
    markup instead of an error — so if the file actually contains tags, pull the
    Forebet match URLs out of it instead.
    """
    resolved = _resolve_links_path(path)
    with open(resolved, encoding="utf-8", errors="ignore") as f:
        text = f.read()

    if "<" in text and ">" in text:
        found = re.findall(
            r"https?://(?:www\.)?forebet\.com/en/football/matches/[^\"'<>\\\s]+", text)
        uniq = list(dict.fromkeys(found))
        if uniq:
            log(f"[{resolved} looks like HTML — extracted {len(uniq)} match URL(s)]")
            return uniq
        log(f"No Forebet match URLs found inside {resolved}")
        return []

    urls = [ln.strip() for ln in text.splitlines()
            if ln.strip() and not ln.startswith("#")]
    if not urls:
        log(f"No URLs found in {resolved}")
    return urls


def run_forebet_predictions(links_path: str, show_reasoning: bool = True,
                            high_only: bool = False, json_out: bool = False, html_out: bool = False,
                            compare_forebet: bool = True,
                            use_ml: bool = False, single_link: bool = False,
                            workers: int = 2, analysis: str = "default",
                            high_success_min_accuracy: float = 60.0,
                            high_success_min_matches: int = 10,
                            high_success_top: int = 0,
                            high_success_reliable_only: bool = False,
                            high_success_min_market_accuracy: float = 0.0,
                            high_success_min_market_matches: int = 5,
                            write_high_success: bool = False,
                            open_reports: bool = True):
    """Read Forebet links, scrape, analyze, store, and output predictions."""
    urls = _read_links_file(links_path)

    if not urls:
        return

    # Filter to only /football/matches/ URLs (skip /previews/), strip
    # fragments/queries (#google_vignette), and deduplicate by Forebet match id.
    from database import canonical_forebet_url as _canon_url, forebet_match_id as _fid_fn
    raw_match_urls = [u for u in urls if "/football/matches/" in u]
    skipped = len(urls) - len(raw_match_urls)
    if skipped:
        log(f"[Skipped {skipped} preview/other URLs — only match pages used]")
    match_urls = []
    _seen_url_keys = set()
    for _u in raw_match_urls:
        _cu = _canon_url(_u)
        _key = _fid_fn(_cu) or _cu
        if _key in _seen_url_keys:
            continue
        _seen_url_keys.add(_key)
        match_urls.append(_cu)
    dup_urls = len(raw_match_urls) - len(match_urls)
    if dup_urls:
        log(f"[Skipped {dup_urls} duplicate match URL(s) by Forebet match id]")

    log(f"Processing {len(match_urls)} Forebet match links...\n")

    # Scrape injuries page ONCE per run (shared across all matches) — not once
    # per link.  A single request pulls every team's injury/suspension list;
    # per-team summaries are then derived locally.  Failure is non-fatal:
    # injury data is an optional signal, never a reason to abort the slate.
    from forebet_scraper import scrape_injuries, get_team_injury_summary
    log("Scraping injury data...")
    try:
        injuries = scrape_injuries()
    except Exception as exc:
        injuries = {}
        log(f"  Injury scrape failed ({exc}); continuing without it")
    if injuries:
        log(f"  Found injury data for {len(injuries)} teams")
    else:
        log("  No injury data available")

    BATCH_SIZE = _publish_every()  # flush HTML every N matches
    results = []
    batch_num = 0          # how many batches flushed so far
    _pred_dir = Path(__file__).parent / "predictions"
    _pred_dir.mkdir(exist_ok=True)

    def _flush_batch(results_so_far: list, batch_index: int, is_final: bool = False) -> None:
        """Write a batch HTML file and update latest.html with cumulative results.

        Batch files exist so a long run can be inspected mid-flight, but they
        are a side effect nobody asked for: a 15-batch run produced 15 files
        totalling ~46MB, each reprinting the same picks at a different
        progress point.  They are opt-in via --all-reports; the default run
        writes only predictions/picks_<timestamp>.html at the end.
        """
        if not results_so_far or single_link or json_out or not WRITE_LEGACY_REPORTS:
            return
        # Named batch file: predictions/batch_001_<timestamp>.html, batch_002_<timestamp>.html, …
        batch_label = f"batch_{batch_index:03d}"
        batch_path = _pred_dir / f"{batch_label}.html"
        batch_path = _write_html(
            results_so_far,
            match_urls,
            compare_forebet,
            high_only,
            _save_to=batch_path,
            _open_browser=open_reports,
            _title_suffix=f" — Batch {batch_index} ({len(results_so_far)} matches, running total)",
        )
        log(f"  ✓ Flushed {batch_path.name}  ({len(results_so_far)} matches total so far)")
        # Also update latest_<timestamp>.html so it always shows the most recent full picture
        _latest = _pred_dir / "latest.html"
        if not is_final:
            _write_html(
                results_so_far,
                match_urls,
                compare_forebet,
                high_only,
                _save_to=_latest,
                _open_browser=open_reports,
                _title_suffix=f" (in progress — {len(results_so_far)}/{len(match_urls)} done)",
            )

    def _publish_progress(done: int, total: int) -> None:
        """Refresh one live report mid-run, in place.

        A 1,521-match slate can take hours, so the report is rewritten every
        50 matches.  It must be the *same* file each time: calling
        ``write_report`` with a fresh stamp here left a partial
        ``picks_<ts>.html`` snapshot every 50 matches (~60
        files for one slate), each a different half-finished snapshot, and
        repointed ``index.html`` at the newest one.  ``progress.html`` is
        overwritten in place and removed once the completed report is written.
        """
        if not results or single_link or json_out:
            return
        try:
            import reliable_report as _rr
            # auto_rebuild=False: a stale ledger triggers a full DB re-audit, and
            # doing that on every 50-match publish would re-audit ~20 times a
            # run. The final report is the one that may rebuild.
            _rr.write_report(
                results, _pred_dir / "progress.html",
                label=f"{done}/{total} done",
                source=f"{len(results)} of {total} matches predicted so far",
                auto_rebuild=False, stamp=False)
            rows = _rr.build_rows(results, _rr.load_ledger())
            n_ok = sum(1 for r in rows if r["tier"] == _rr.TIER_RELIABLE)
            log(f"  ✓ progress.html updated ({done}/{total} matches, "
                f"{n_ok} cleared the gate) — open it now, it keeps refreshing")
        except Exception as exc:
            log(f"  [progress report skipped: {exc}]")

    _last_publish = 0
    _finished_seen = 0
    for i, (url, data) in enumerate(_prefetch_scrape(match_urls, workers), 1):
        log(f"[{i}/{len(match_urls)}]", end=" ")
        if data.get("home_team"):
            log(f" {data['home_team'][:24]} vs {data['away_team'][:24]}")
        elif data.get("_scrape_error"):
            log(f"  [Skipped — scrape error: {data['_scrape_error'][:60]}]")
        if not data.get("home_team"):
            if data.get("_blocked"):
                log("  [Skipped — Cloudflare rate-limited; wait and re-run]")
            elif not data.get("_scrape_error"):
                log("  [Skipped — no data]")
            continue

        # Inject scraped injury data into the analysis dict (role-weighted
        # in analyze_from_data/analyze_ml_only via _injury_goal_adjustment).
        home_team = data.get("home_team", "")
        away_team = data.get("away_team", "")
        if injuries:
            _hs = get_team_injury_summary(injuries, home_team) or {}
            _as = get_team_injury_summary(injuries, away_team) or {}
            # source key in get_team_injury_summary -> key read by
            # _injury_goal_adjustment.  `total_injured` must land on
            # `<side>_injured_total`; writing `<side>_total_injured` (as before)
            # left _injury_goal_adjustment's `prefix_injured_total` check at 0,
            # so the role-weighted adjustment never fired.
            _inj_fields = (
                ("total_injured", "injured_total"),
                ("forwards_out", "forwards_out"),
                ("midfielders_out", "midfielders_out"),
                ("defenders_out", "defenders_out"),
                ("keepers_out", "keepers_out"),
                ("key_players_out", "key_players_out"),
                ("suspended", "suspended"),
            )
            for _side in ("home", "away"):
                _s = _hs if _side == "home" else _as
                for _src, _dst in _inj_fields:
                    data[f"{_side}_{_dst}"] = _s.get(_src, 0)

        # Analyze. `--analysis pipeline` swaps in the seven-step pipeline that
        # used to live in predict2.py; its return dict carries the same contract
        # fields (pick/confidence/score_lean/_poisson_probs/_ml/...), so every
        # downstream step, DB write and pending-result registration is shared.
        # Both backends store to the same columns, which is the point: it makes
        # them directly comparable once results come back.
        if analysis == "pipeline":
            from pipeline import run_pipeline as _run_pipeline
            pred = _run_pipeline(data, use_ml=True, verbose=show_reasoning)
        else:
            pred = analyze_from_data(data, use_ml=use_ml)

        # Skip if analysis produced no prediction (e.g. thin data, unresolvable market)
        if not pred:
            log("  [Skipped — no prediction produced]")
            continue

        # ── Minimum odds check for primary pick (improvement 12) ──
        min_odds = 1.10
        if pred["confidence"] == "Near Certain":
            min_odds = 1.08
        elif pred["confidence"] == "High":
            min_odds = 1.15
        elif pred["confidence"] == "Medium-High":
            min_odds = 1.25
        elif pred["confidence"] == "Medium":
            min_odds = 1.50

        # Get the pick's odds and skip if too low
        pick = pred.get("pick", "")
        market = pred.get("market", "")
        pick_odds_val = None
        if market == "1X2":
            pick_odds_val = {"Home win": data.get("odds_home"), "Draw": data.get("odds_draw"), "Away win": data.get("odds_away")}.get(pick)
        elif market == "O/U":
            if "Over" in pick:
                pick_odds_val = data.get("odds_over25")
            elif "Under" in pick:
                pick_odds_val = data.get("odds_under25")

        if pick_odds_val and pick_odds_val <= min_odds:
            # Downgrade confidence — market too short for meaningful value
            conf_rank = CONF_RANK.get(pred["confidence"], 99)
            if conf_rank < CONF_RANK["Medium-High"]:
                pred["confidence"] = "Medium-High"
                log(f"  [odds] Downgraded {pick} (odds {pick_odds_val:.2f} < min {min_odds:.2f})")

        # Detect finished match result
        actual_hg = data.get("actual_home_goals")
        actual_ag = data.get("actual_away_goals")
        actual_outcome = None
        correct_pick = None
        if actual_hg is not None and actual_ag is not None:
            _finished_seen += 1
            if actual_hg > actual_ag:
                actual_outcome = "Home win"
            elif actual_hg < actual_ag:
                actual_outcome = "Away win"
            else:
                actual_outcome = "Draw"
            # Check if our primary pick matches
            # Use the actual primary pick (market + pick), not just 1X2
            our_main = pred["pick"]
            our_market = pred.get("market", "")
            correct_pick = False
            if our_market == "1X2":
                correct_pick = (our_main == actual_outcome)
            elif our_market == "O/U":
                total_g = actual_hg + actual_ag
                if "Over" in our_main:
                    correct_pick = (total_g > float(our_main.split()[-1]))
                elif "Under" in our_main:
                    correct_pick = (total_g <= float(our_main.split()[-1]))
            elif our_market == "BTTS":
                both = actual_hg > 0 and actual_ag > 0
                correct_pick = (our_main == "Yes" and both) or (our_main == "No" and not both)
            elif our_market == "DNB":
                if actual_outcome == "Draw":
                    correct_pick = None  # Push
                else:
                    correct_pick = (our_main == "Home" and actual_outcome == "Home win") or (our_main == "Away" and actual_outcome == "Away win")
            elif our_market == "DC":
                if our_main == "1X": correct_pick = actual_outcome in ("Home win", "Draw")
                elif our_main == "X2": correct_pick = actual_outcome in ("Away win", "Draw")
                elif our_main == "12": correct_pick = actual_outcome in ("Home win", "Away win")
            elif our_market == "1H":
                hth, hta = data.get("ht_home_goals"), data.get("ht_away_goals")
                if hth is not None and hta is not None:
                    ht_outcome = "Home win" if hth > hta else ("Away win" if hth < hta else "Draw")
                    correct_pick = (our_main == ht_outcome)

        # Store in DB (map analysis keys to DB column names)
        poisson_probs = pred.get("_poisson_probs", (None, None, None))
        ml_pred = pred.get("_ml")

        # Get injury summaries for this match
        home_team = data.get("home_team", "")
        away_team = data.get("away_team", "")
        home_summary = get_team_injury_summary(injuries, home_team) if injuries else {}
        away_summary = get_team_injury_summary(injuries, away_team) if injuries else {}

        db_data = {
            **data,
            "our_prediction": pred["pick"],
            "our_confidence": pred["confidence"],
            "our_score_lean": pred["score_lean"],
            "our_stake": pred.get("_kelly_stake", 0.0),
            "our_market": pred.get("market", ""),
            # The picked candidate's model probability, so the calibration_log
            # row written when the result arrives carries model_prob instead
            # of NULL (which made per-pick EV and calibration unauditable).
            "our_probability": next(
                (p.get("model_prob") for p in pred.get("all_picks", [])
                 if p.get("market") == pred.get("market")
                 and p.get("pick") == pred["pick"]),
                None,
            ),
            # Tag the backend so `pr` and `pr2` runs can be told apart in history.db.
            # predict2.py stored "+pipeline" on every row, so keeping the marker
            # preserves continuity with those 2,183 rows.
            "method_used": pred.get("_method", "") + ("+pipeline" if analysis == "pipeline" else ""),
            "poisson_prob_home": poisson_probs[0] if poisson_probs else None,
            "poisson_prob_draw": poisson_probs[1] if poisson_probs else None,
            "poisson_prob_away": poisson_probs[2] if poisson_probs else None,
            "ml_prob_home": ml_pred.get("ml_prob_home") if ml_pred else None,
            "ml_prob_draw": ml_pred.get("ml_prob_draw") if ml_pred else None,
            "ml_prob_away": ml_pred.get("ml_prob_away") if ml_pred else None,
            "ml_prob_over": ml_pred.get("ml_prob_over") if ml_pred else None,
            "ml_prob_under": ml_pred.get("ml_prob_under") if ml_pred else None,
            # Injury data (map summary keys → DB column names)
            "home_injured_total": home_summary.get("total_injured", 0),
            "home_forwards_out": home_summary.get("forwards_out", 0),
            "home_midfielders_out": home_summary.get("midfielders_out", 0),
            "home_defenders_out": home_summary.get("defenders_out", 0),
            "home_key_players_out": home_summary.get("key_players_out", 0),
            "home_suspended": home_summary.get("suspended", 0),
            "away_injured_total": away_summary.get("total_injured", 0),
            "away_forwards_out": away_summary.get("forwards_out", 0),
            "away_midfielders_out": away_summary.get("midfielders_out", 0),
            "away_defenders_out": away_summary.get("defenders_out", 0),
            "away_key_players_out": away_summary.get("key_players_out", 0),
            "away_suspended": away_summary.get("suspended", 0),
        }
        match_id = save_prediction(db_data)

        # Compute proxy xG from Forebet shot/attack data
        if match_id:
            from database import compute_proxy_xg
            compute_proxy_xg(match_id, data)

        # Track unfinished matches for later result scraping
        if match_id and actual_hg is None:
            url = data.get("forebet_url", "")
            if url:
                add_pending_result(match_id, url, home_team, away_team)

        # Update DB with result if match is finished
        if actual_hg is not None and actual_ag is not None and match_id:
            update_result(match_id, actual_hg, actual_ag)
            # Store all market picks for accuracy tracking
            store_market_results(match_id, pred.get("all_picks", []),
                                actual_hg, actual_ag, actual_outcome, data)
            
            # Record ML vs Poisson accuracy for per-league tracking
            if use_ml:
                try:
                    from database import record_ml_league_result
                    from predict import detect_league
                    league_key = detect_league(data.get("league", ""))
                    
                    # Get pure Poisson 1X2 pick from stored Poisson probs
                    poisson_probs = pred.get("_poisson_probs", (None, None, None))
                    if poisson_probs and all(p is not None for p in poisson_probs):
                        p_h, p_d, p_a = poisson_probs
                        poisson_top = max(p_h, p_d, p_a)
                        if poisson_top == p_h:
                            poisson_12_pick = "Home win"
                        elif poisson_top == p_d:
                            poisson_12_pick = "Draw"
                        else:
                            poisson_12_pick = "Away win"
                    else:
                        poisson_12_pick = pred.get("pick", "")
                    
                    # Check 1X2 accuracy for both
                    ml_12 = [p for p in pred.get("all_picks", []) if p["market"] == "1X2"]
                    ml_12_pick = ml_12[0]["pick"] if ml_12 else pred.get("pick", "")
                    
                    ml_correct = (ml_12_pick == actual_outcome)
                    poisson_correct = (poisson_12_pick == actual_outcome)
                    
                    record_ml_league_result(league_key, "1X2", ml_correct, poisson_correct)

                    # ── Per-market model strengths (FB model pick vs ML model pick)
                    # Drives the Best-alt weighting; records every market both models carry.
                    # Candidates are sorted best-first, so a plain dict comprehension
                    # kept the LAST (weakest) pick in each market. Keep the first.
                    from database import record_model_market_result
                    _ml_an = pred.get("_ml_analysis") or {}
                    fb_picks = {m: p["pick"]
                                for m, p in _best_pick_by_market(pred.get("all_picks")).items()}
                    ml_picks = {m: p["pick"]
                                for m, p in _best_pick_by_market(_ml_an.get("all_picks")).items()}
                    for _mkt in sorted(set(fb_picks) & set(ml_picks)):
                        _fb_c = _pick_correct_for_result(_mkt, fb_picks[_mkt], actual_hg, actual_ag)
                        _ml_c = _pick_correct_for_result(_mkt, ml_picks[_mkt], actual_hg, actual_ag)
                        if _fb_c is not None:
                            record_model_market_result("fb", _mkt, _fb_c)
                        if _ml_c is not None:
                            record_model_market_result("ml", _mkt, _ml_c)
                except Exception:
                    pass

                # ── Record external signals (LLM agent, tipster, etc.) ──
                # Any external code can populate data["_external_signals"] with a
                # list of dicts: {signal_source, signal_type, market, pick,
                # probability, confidence}. Each is logged to signal_log for
                # later measurement against the reliability gate.
                try:
                    from database import record_signal_prediction
                    _ext_signals = data.get("_external_signals") or []
                    for _sig in _ext_signals:
                        record_signal_prediction(
                            signal_source=_sig.get("signal_source", "unknown"),
                            signal_type=_sig.get("signal_type", "1X2"),
                            league=data.get("league", ""),
                            market=_sig.get("market", "1X2"),
                            pick=_sig.get("pick", ""),
                            probability=_sig.get("probability"),
                            confidence=_sig.get("confidence"),
                            match_id=match_id,
                            forebet_url=data.get("forebet_url", ""),
                        )
                except Exception:
                    pass

        results.append({
            "url": url,
            "home": data.get("home_team", "?"),
            "away": data.get("away_team", "?"),
            "league": data.get("league", ""),
            "date": data.get("match_date", ""),
            "time": data.get("match_time", ""),
            **pred,
            "forebet": data.get("forebet_pred", ""),
            "forebet_pct": (data.get("forebet_home_pct"),
                           data.get("forebet_draw_pct"),
                           data.get("forebet_away_pct")),
            "forebet_over25_pct": data.get("forebet_over25_pct"),
            "forebet_btts_yes_pct": data.get("forebet_btts_yes_pct"),
            # Match result (finished games)
            "actual_home_goals": actual_hg,
            "actual_away_goals": actual_ag,
            "actual_outcome": actual_outcome,
            "correct_pick": correct_pick,
            "ht_home_goals": data.get("ht_home_goals"),
            "ht_away_goals": data.get("ht_away_goals"),
            # Injury data
            "home_injured": home_summary.get("total_injured", 0),
            "away_injured": away_summary.get("total_injured", 0),
            "home_key_out": home_summary.get("key_players_out", 0),
            "away_key_out": away_summary.get("key_players_out", 0),
            # Raw data for table display
            "home_form": data.get("home_form", ""),
            "away_form": data.get("away_form", ""),
            "home_pos": data.get("home_pos"),
            "away_pos": data.get("away_pos"),
            "league_size": data.get("league_size"),
            "odds_home": data.get("odds_home"),
            "odds_draw": data.get("odds_draw"),
            "odds_away": data.get("odds_away"),
            "odds_over25": data.get("odds_over25"),
            "odds_under25": data.get("odds_under25"),
            "odds_btts_yes": data.get("odds_btts_yes"),
            "odds_btts_no": data.get("odds_btts_no"),
            "h2h_matches": data.get("h2h_matches", 0),
            "h2h_home_wins": data.get("h2h_home_wins", 0),
            "h2h_draws": data.get("h2h_draws", 0),
            "h2h_away_wins": data.get("h2h_away_wins", 0),
            "h2h_details": data.get("h2h_details") or [],
            "h2h_goals_for": data.get("h2h_goals_for", 0),
            "h2h_goals_against": data.get("h2h_goals_against", 0),
            "h2h_avg_total_goals": data.get("h2h_avg_total_goals", 0),
            "home_home_avg_goals_for": data.get("home_home_avg_goals_for"),
            "home_home_avg_goals_against": data.get("home_home_avg_goals_against"),
            "away_away_avg_goals_for": data.get("away_away_avg_goals_for"),
            "away_away_avg_goals_against": data.get("away_away_avg_goals_against"),
            "home_home_matches": data.get("home_home_matches"),
            "away_away_matches": data.get("away_away_matches"),
            "home_over15_pct": data.get("home_over15_pct"),
            "home_under15_pct": data.get("home_under15_pct"),
            "away_over15_pct": data.get("away_over15_pct"),
            "away_under15_pct": data.get("away_under15_pct"),
            "home_over25_pct": data.get("home_over25_pct"),
            "home_under25_pct": data.get("home_under25_pct"),
            "away_over25_pct": data.get("away_over25_pct"),
            "away_under25_pct": data.get("away_under25_pct"),
            "home_over35_pct": data.get("home_over35_pct"),
            "home_under35_pct": data.get("home_under35_pct"),
            "away_over35_pct": data.get("away_over35_pct"),
            "away_under35_pct": data.get("away_under35_pct"),
            "home_btts_yes_pct": data.get("home_btts_yes_pct"),
            "home_btts_no_pct": data.get("home_btts_no_pct"),
            "away_btts_yes_pct": data.get("away_btts_yes_pct"),
            "away_btts_no_pct": data.get("away_btts_no_pct"),
            "home_scored_pct": data.get("home_scored_pct"),
            "home_conceded_pct": data.get("home_conceded_pct"),
            "away_scored_pct": data.get("away_scored_pct"),
            "away_conceded_pct": data.get("away_conceded_pct"),
            "home_total_shots_pg": data.get("home_total_shots_pg"),
            "home_shots_ontarget_pct": data.get("home_shots_ontarget_pct"),
            "away_total_shots_pg": data.get("away_total_shots_pg"),
            "away_shots_ontarget_pct": data.get("away_shots_ontarget_pct"),
            "home_clean_sheets_pct": data.get("home_clean_sheets_pct"),
            "away_clean_sheets_pct": data.get("away_clean_sheets_pct"),
            "match_id": match_id,
            # Red-flag data-quality trail
            "stat_fixes": data.get("stat_fixes") or [],
            # New fields
            "method": pred.get("_method", ""),
            "kelly_stake": pred.get("_kelly_stake", 0),
            "pick_odds": pred.get("_odds"),
            "league_difficulty": _get_league_difficulty(data.get("league", "")),
            "league_recent": _get_league_recent_performance(data.get("league", "")),
        })

        # ── Publish every BATCH_SIZE matches ──
        # Legacy batch files stay opt-in; by default this refreshes the single
        # canonical picks.html so a long run has live output to open.
        if len(results) % BATCH_SIZE == 0:
            batch_num += 1
            _flush_batch(results, batch_num, is_final=False)
            _publish_progress(i, len(match_urls))

    # ── Output ──
    if results and _finished_seen == len(results):
        log(f"\n⚠ All {len(results)} fixtures in {links_path} have already been "
            f"played — these are finished matches, not upcoming ones.")
        if not json_out and not single_link:
            log("  Nothing here is bettable. Refresh the slate:")
            log(f"    pr --today            (or drop --no-refresh on this command)")

    if json_out:
        json.dump(results, indent=2, ensure_ascii=False, fp=sys.stdout)
        return

    # ── Handle empty results: all fixtures skipped or already played ──
    if not results:
        if single_link:
            log("  [Single link: no prediction produced]")
            report_path, yellow_path, consistent_path, high80_path, banker_path = None, None, None, None, None
        else:
            log(f"\n⚠ All {len(results)} fixtures in {links_path} have already been "
                f"played — these are finished matches, not upcoming ones.")
            if not json_out:
                log("  Nothing here is bettable. Refresh the slate:")
                log(f"    pr --today            (or drop --no-refresh on this command)")
        return
    
    # ── Always generate HTML ──
    # Single-link searches write a home-team-named report and must NOT clobber
    # latest_<timestamp>.html (which holds the multi-link run).
    # ── Save terminal output as HTML if requested ──
    if html_out:
        _save_html_output(results, match_urls, compare_forebet, high_only, _pred_dir, args.out or "predictions/output.html")
    
    # Single-link searches write a home-team-named report and must NOT clobber
    # latest_<timestamp>.html (which holds the multi-link run).
    if single_link and len(results) == 1:
        _r0 = results[0]
        _base = re.sub(r'[^\w\s-]', '', _r0.get("home", "match"))
        _base = re.sub(r'\s+', ' ', _base).strip().replace(" ", "_") or "match"
        _single_path = Path(__file__).parent / "predictions" / f"{_base}.html"
        report_path, yellow_path, consistent_path, high80_path, banker_path = _write_html(results, match_urls, compare_forebet, high_only,
                    _save_to=_single_path, _primary=True, _open_browser=False,
                    _title_suffix=f" — {_r0.get('home', '')} vs {_r0.get('away', '')}")
        _single_path = report_path
        log(f"HTML report: {_single_path.resolve()}")
        report_path, yellow_path, consistent_path, high80_path, banker_path = _single_path, None, None, None, None
    elif single_link:
        # No usable result for a single-link search — don't touch latest_<ts>.html.
        report_path, yellow_path, consistent_path, high80_path, banker_path = None, None, None, None, None
    else:
        report_path, yellow_path, consistent_path, high80_path, banker_path = _write_html(results, match_urls, compare_forebet, high_only, _primary=True, _open_browser=open_reports)

    # ── High-success-rate leagues: their own highestsuccess.html ──
    # Score is base-relative: 50 means "at this competition's own base rate",
    # so an 80% 1X2 hit rate and a 50% DC hit rate can be compared honestly.
    min_score = float(high_success_min_accuracy)
    min_n = int(high_success_min_matches)
    top_n = int(high_success_top)
    min_mkt_acc = float(high_success_min_market_accuracy)
    min_mkt_n = int(high_success_min_market_matches)
    high_sr_results = []
    high_sr_leagues = {}
    for r in results:
        ld = r.get("league_difficulty") or {}
        raw_acc = float(ld.get("accuracy", 0) or 0)
        edge = float(ld.get("edge_pts", 0) or 0)
        score = 50.0 + edge if "edge_pts" in ld else raw_acc
        matches = int(ld.get("matches", 0) or 0)
        if score < min_score or matches < min_n:
            continue
        mkt_acc_info = None
        if min_mkt_acc > 0:
            mkt = r.get("market", "")
            mkt_acc_info = _get_league_market_accuracy(r.get("league", ""), mkt)
            mkt_edge = float(mkt_acc_info.get("edge_pts", 0) or 0)
            mkt_score = 50.0 + mkt_edge
            mkt_total = int(mkt_acc_info.get("total", 0) or 0)
            if mkt_total < min_mkt_n or mkt_score < min_mkt_acc:
                continue
            r["_high_sr_market_acc"] = mkt_acc_info
        high_sr_results.append(r)
        league = r.get("league", "Unknown")
        if league not in high_sr_leagues:
            high_sr_leagues[league] = {"accuracy": score, "raw_accuracy": raw_acc,
                                       "edge_pts": edge, "matches": matches}

    if top_n > 0 and high_sr_leagues:
        ranked_leagues = sorted(
            high_sr_leagues.items(),
            key=lambda x: (-x[1]["accuracy"], -x[1]["matches"], x[0]),
        )[:top_n]
        allowed = {lg for lg, _ in ranked_leagues}
        high_sr_leagues = {lg: info for lg, info in high_sr_leagues.items() if lg in allowed}
        high_sr_results = [r for r in high_sr_results if r.get("league", "Unknown") in allowed]

    if high_success_reliable_only and high_sr_results:
        try:
            from reliable_report import load_ledger, classify_pick, TIER_RELIABLE, TIER_WATCH
            ledger = load_ledger()
        except Exception:
            ledger = None
        filtered_sr = []
        for r in high_sr_results:
            tier = None
            try:
                cls = classify_pick(
                    r.get("pick", ""), r.get("confidence", ""),
                    ledger, market=r.get("market"), res=r,
                )
                tier = cls.get("tier")
            except Exception:
                tier = None
            r["_high_sr_tier"] = tier
            if tier in (TIER_RELIABLE, TIER_WATCH):
                filtered_sr.append(r)
        high_sr_results = filtered_sr
        # drop leagues that no longer have matches
        kept = {r.get("league", "Unknown") for r in high_sr_results}
        high_sr_leagues = {lg: info for lg, info in high_sr_leagues.items() if lg in kept}
    else:
        # annotate tiers for console/summary even when not filtering
        try:
            from reliable_report import load_ledger, classify_pick
            ledger = load_ledger()
            for r in high_sr_results:
                try:
                    cls = classify_pick(
                        r.get("pick", ""), r.get("confidence", ""),
                        ledger, market=r.get("market"), res=r,
                    )
                    r["_high_sr_tier"] = cls.get("tier")
                except Exception:
                    r["_high_sr_tier"] = None
        except Exception:
            pass

    high_sr_results.sort(
        key=lambda r: (
            -(float((r.get("league_difficulty") or {}).get("accuracy", 0) or 0)),
            -CONF_RANK.get(r.get("confidence", ""), 0),
        )
    )
    high_sr_path = None
    if high_sr_results and write_high_success:
        high_sr_path = Path(__file__).parent / "predictions" / "highestsuccess.html"
        suffix_bits = [f">={min_score:g}%", f"n>={min_n}"]
        if top_n > 0:
            suffix_bits.append(f"top {top_n} leagues")
        if min_mkt_acc > 0:
            suffix_bits.append(f"market >={min_mkt_acc:g}% n>={min_mkt_n}")
        if high_success_reliable_only:
            suffix_bits.append("RELIABLE/WATCH only")
        high_sr_path = _write_html(high_sr_results, match_urls, compare_forebet, high_only=False,
                    _save_to=high_sr_path,
                    _open_browser=open_reports,
                    _title_suffix=f" (High Success Rate Leagues {' / '.join(suffix_bits)})")
        log(f"High-success-rate leagues report: {high_sr_path.resolve()} "
            f"({len(high_sr_results)} matches from {len(high_sr_leagues)} leagues)")
        print(f"→ predictions/{high_sr_path.name}  ({len(high_sr_results)} matches "
              f"from {len(high_sr_leagues)} leagues with >={min_score:g}% base-relative score, n>={min_n}"
              + (f", top {top_n} leagues" if top_n > 0 else "")
              + (f", market >={min_mkt_acc:g}% n>={min_mkt_n}" if min_mkt_acc > 0 else "")
              + (", RELIABLE/WATCH only" if high_success_reliable_only else "") + ")")
        for lg, info in sorted(high_sr_leagues.items(), key=lambda x: (-x[1]["accuracy"], -x[1]["matches"])):
            lg_matches = [r for r in high_sr_results if r.get("league", "Unknown") == lg]
            tiers = [r.get("_high_sr_tier") for r in lg_matches if r.get("_high_sr_tier")]
            tier_str = ""
            if tiers:
                rel = sum(1 for t in tiers if t == "RELIABLE")
                watch = sum(1 for t in tiers if t == "WATCH")
                held = sum(1 for t in tiers if t == "HELD")
                tier_str = f" | tiers R/W/H={rel}/{watch}/{held}"
            print(f"    {lg}: {info['accuracy']:.0f}% ({info['matches']} matches, {len(lg_matches)} in slate{tier_str})")
        # Inject a summary banner at top of the report
        try:
            import html
            summary_rows = []
            show_mkt_col = min_mkt_acc > 0
            for lg, info in sorted(high_sr_leagues.items(), key=lambda x: (-x[1]["accuracy"], -x[1]["matches"])):
                lg_matches = [r for r in high_sr_results if r.get("league", "Unknown") == lg]
                tiers = [r.get("_high_sr_tier") for r in lg_matches if r.get("_high_sr_tier")]
                rel = sum(1 for t in tiers if t == "RELIABLE")
                watch = sum(1 for t in tiers if t == "WATCH")
                held = sum(1 for t in tiers if t == "HELD")
                tier_cell = f"{rel}/{watch}/{held}" if tiers else "—"
                mkt_cell = ""
                if show_mkt_col:
                    mkt_vals = []
                    for mr in lg_matches:
                        ma = mr.get("_high_sr_market_acc") or {}
                        if ma.get("total"):
                            mkt_vals.append(f"{mr.get('market','?')} {ma.get('pct',0):.0f}%({ma.get('total',0)})")
                    # dedupe preserving order
                    seen = set()
                    uniq = []
                    for mv in mkt_vals:
                        if mv not in seen:
                            seen.add(mv)
                            uniq.append(mv)
                    mkt_cell = f"<td>{html.escape(', '.join(uniq[:3]))}</td>"
                summary_rows.append(
                    f"<tr><td>{html.escape(lg)}</td><td>{info['accuracy']:.0f}%</td>"
                    f"<td>{info['matches']}</td><td>{len(lg_matches)}</td><td>{tier_cell}</td>{mkt_cell}</tr>"
                )
            mkt_header = "<th style='text-align:left;color:#94a3b8;padding:4px 6px;'>Market acc</th>" if show_mkt_col else ""
            banner = (
                "<div style='background:#0f172a;border:1px solid #334155;border-radius:10px;"
                "padding:14px 16px;margin:12px 0 18px;'>"
                "<div style='font-weight:700;color:#86efac;margin-bottom:8px;'>"
                f"High success rate leagues: {len(high_sr_leagues)} leagues, {len(high_sr_results)} matches"
                f" (threshold >={min_score:g}%, n>={min_n}"
                + (f", top {top_n}" if top_n > 0 else "")
                + (f", market >={min_mkt_acc:g}% n>={min_mkt_n}" if min_mkt_acc > 0 else "")
                + (", RELIABLE/WATCH only" if high_success_reliable_only else "")
                + ")</div>"
                "<table style='width:100%;border-collapse:collapse;font-size:0.85rem;'>"
                "<tr><th style='text-align:left;color:#94a3b8;padding:4px 6px;'>League</th>"
                "<th style='text-align:left;color:#94a3b8;padding:4px 6px;'>Accuracy</th>"
                "<th style='text-align:left;color:#94a3b8;padding:4px 6px;'>History n</th>"
                "<th style='text-align:left;color:#94a3b8;padding:4px 6px;'>Slate</th>"
                "<th style='text-align:left;color:#94a3b8;padding:4px 6px;'>Tiers R/W/H</th>"
                + mkt_header + "</tr>"
                + "".join(summary_rows)
                + "</table></div>"
            )
            page = high_sr_path.read_text(encoding="utf-8")
            marker = "<body>"
            if marker in page:
                page = page.replace(marker, marker + banner, 1)
                high_sr_path.write_text(page, encoding="utf-8")
        except Exception as e:
            log(f"High-success summary banner skipped: {e}")

        try:
            if open_reports:
                import webbrowser
                webbrowser.open(str(high_sr_path.resolve()))
        except Exception:
            pass
    elif not write_high_success:
        # Measured on a walk-forward holdout: the hot-league filter scored
        # +1.1pt base-relative over taking every 1X2 pick (SE ~2.4pt), so it
        # is not a measured edge -- it is another card view over the same
        # picks.  Opt in with --high-success when you want it.
        log("High-success-rate report not written (opt-in: --high-success).")
    else:
        reason = f">={min_score:g}% base-relative score (n>={min_n})"
        if top_n > 0:
            reason += f", top {top_n} leagues"
        if min_mkt_acc > 0:
            reason += f", market >={min_mkt_acc:g}% (n>={min_mkt_n})"
        if high_success_reliable_only:
            reason += ", RELIABLE/WATCH only"
        log(f"No leagues with {reason} in this run; highestsuccess.html not written.")

    # Filter by confidence
    if high_only:
        results = [r for r in results if r["confidence"] in ("Near Certain", "High")]

    # ── Minimal text summary ──
    preds_made = 0

    ANSI_ESCAPE = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')

    def visible_len(text: str) -> int:
        clean = ANSI_ESCAPE.sub('', text)
        extra_width = 0
        for char in clean:
            cp = ord(char)
            if cp >= 0x2600 and cp <= 0x27BF:
                extra_width += 1
        return len(clean) + extra_width

    for i, r in enumerate(results, 1):
        preds_made += 1

        # ── Minimal summary line ──
        home = r['home']
        away = r['away']
        league = r.get('league', '')
        date = r.get('date', '')
        pick = r['pick']
        market = r.get('market', '')
        conf = r['confidence']

        # Line 1: Match info
        match_info = f"{home} vs {away}"
        if league:
            match_info += f"  •  {league}"
        if date:
            match_info += f"  •  {date}"
        print(f"\n\033[1m{i}. {match_info}\033[0m")

        # Line 1b: League recent performance
        lr = r.get("league_recent", {})
        if lr and lr.get("overall", {}).get("total", 0) > 0:
            rating = lr.get("rating", "unknown")
            if rating == "hot":
                _lc = "\033[1;32m"  # green
                _icon = "🔥"
            elif rating == "warm":
                _lc = "\033[1;33m"  # yellow
                _icon = "~"
            elif rating == "cold":
                _lc = "\033[1;31m"  # red
                _icon = "❄"
            else:
                _lc = "\033[0m"
                _icon = "?"
            _ov = lr["overall"]
            _perf_str = f"{_icon} League: {_lc}{_ov['pct']:.0f}% ({_ov['correct']}/{_ov['total']})\033[0m (7d)"
            _mkt_parts = []
            for _mk, _mv in lr.get("markets", {}).items():
                _mkt_parts.append(f"{_mk} {_mv['pct']:.0f}%({_mv['correct']}/{_mv['total']})")
            if _mkt_parts:
                _perf_str += f" | {' '.join(_mkt_parts)}"
            print(f"  {_perf_str}")

        for _kind, _text in _team_context_lines(r):
            if _kind == "position":
                print(f"  {_position_line_ansi(r)}")
            elif _kind == "form":
                print(f"  {_form_line_ansi(r)}")
            elif _kind == "h2h":
                print(f"  {_h2h_upset_line_ansi(r)}")

        # ── Red flags: prominent, before the pick line ──
        for _rf in r.get("_red_flags") or []:
            if _rf["severity"] == "critical":
                print(f"  \033[1;41;97m 🚩 {_rf['msg']} \033[0m")
            elif _rf["severity"] == "high":
                print(f"  \033[1;93m ⚠ {_rf['msg']} \033[0m")
            else:
                print(f"  \033[0;90m ℹ️ {_rf['msg']} \033[0m")
        for _fix in (r.get("stat_fixes") or []):
            print(f"  \033[0;96m 🔧 Stat corrected: {_fix} \033[0m")

        # Line 2: Result (if finished)
        if r.get("actual_home_goals") is not None and r.get("actual_away_goals") is not None:
            hg = r["actual_home_goals"]
            ag = r["actual_away_goals"]
            outcome = r.get("actual_outcome", "")
            ht_h = r.get("ht_home_goals")
            ht_a = r.get("ht_away_goals")
            ht_str = f"  HT: {ht_h}-{ht_a}" if ht_h is not None and ht_a is not None else ""

            if r.get("correct_pick") is True:
                verdict = "\033[1;32m✓ Correct\033[0m"
            elif r.get("correct_pick") is False:
                # Use the actual primary pick (market + pick) for verdict display
                our_main = f"{r['market']}: {r['pick']}"
                verdict = f"\033[1;31m✗ Incorrect\033[0m (picked {our_main})"
            else:
                verdict = ""

            print(f"RESULT: \033[1m{hg} - {ag}\033[0m ({outcome}){ht_str}  {verdict}")

        # Line 3: Single best pick (collapsed — no backup/ML sub-lines)
        pick_line = f"Pick: \033[1m{pick}\033[0m ({market}) • {conf}"
        if r.get("score_lean"):
            pick_line += f" • Score: {r['score_lean']}"
        eh, ea = r.get("_exp_goals", (None, None))
        if eh is not None and ea is not None:
            pick_line += f" • \033[35mExp: {eh:.1f}-{ea:.1f}\033[0m"
        _tw = _three_way_1x2(r)
        if _tw["fb"]:
            if _tw["all_agree"]:
                pick_line += (f" • \033[36mForebet agrees — all three: "
                              f"{_1X2_SHORT[_tw['fb']]} ✓\033[0m")
            elif _tw["models_agree"]:
                pick_line += (f" • \033[33mPoisson + ML: {_1X2_SHORT[_tw['poisson']]} · "
                              f"Forebet: {_1X2_SHORT[_tw['fb']]} ✗\033[0m")
            else:
                pick_line += (f" • Forebet: {_1X2_SHORT[_tw['fb']]} "
                              f"(Poisson {_1X2_SHORT.get(_tw['poisson'], '—')}, "
                              f"ML {_1X2_SHORT.get(_tw['ml'], '—')})")
        kelly_pct = r.get("kelly_stake", 0) * 100
        if kelly_pct > 0:
            pick_line += f" • Kelly: {kelly_pct:.1f}% ({_kelly_interpretation(kelly_pct)})"
        print(pick_line)

        ht_pick = next((p for p in (r.get("all_picks") or []) if p.get("market") == "1H"), None)
        if ht_pick:
            _ht_conf = ht_pick.get("confidence", "Low")
            ht_line = f"Half-time (1H): \033[1m{ht_pick['pick']}\033[0m • {_ht_conf}"
            _ht_mp = ht_pick.get("model_prob")
            if _ht_mp:
                ht_line += f" • {_ht_mp:.0%}"
            _ht_reason = ht_pick.get("reason", "")
            _ht_m = re.search(r'\(1H exp ([\d.]+)-([\d.]+)\)', _ht_reason)
            if _ht_m:
                _h1eh, _h1ea = float(_ht_m.group(1)), float(_ht_m.group(2))
                ht_line += f" • exp {_h1eh:.1f}-{_h1ea:.1f}"
                _h1s_h = max(0, min(5, round(_h1eh)))
                _h1s_a = max(0, min(5, round(_h1ea)))
                _ft_score = r.get("score_lean")
                ht_line += f" • 1H {_h1s_h}-{_h1s_a}"
                if _ft_score:
                    ht_line += f" / FT {_ft_score}"
            print(ht_line)

        # Line 4: HTML path
        if report_path:
            print(f"→ {report_path}")
    print(f"\nSaved to database: history.db")

    # ── Hot leagues summary ──
    hot_count = len([r for r in results if r.get("league_recent", {}).get("rating") == "hot"])
    if hot_count:
        # Deduplicate by exact normalized competition key (not country word)
        import league_stats as _ls_hot
        hot_leagues = {}
        for r in results:
            lr = r.get("league_recent", {})
            if lr.get("rating") == "hot":
                league = r.get("league", "")
                lkey = _ls_hot.league_key(league) or league
                if lkey not in hot_leagues:
                    hot_leagues[lkey] = (league or lkey, lr)
        print(f"\n\033[1;32m🔥 Hot Leagues (7d): {hot_count} matches from {len(hot_leagues)} leagues\033[0m")
        for _lkey, (lname, lr) in sorted(hot_leagues.items(), key=lambda x: x[1][1]["overall"]["pct"], reverse=True):
            ov = lr["overall"]
            mk_parts = " | ".join(f"{mk} {mv['pct']:.0f}%" for mk, mv in lr.get("markets", {}).items())
            print(f"  \033[32m{lname}\033[0m {ov['pct']:5.1f}% ({ov['correct']}/{ov['total']})  {mk_parts}")

    # Schedule retrain ~18h after games finish
    if preds_made > 0:
        schedule_retrain(delay_hours=18.0)


# ─────────────────────────────────────────────
# Review mode
# ─────────────────────────────────────────────

def _extract_result_from_forebet(soup) -> tuple | None:
    """Try to extract final score from Forebet page. Returns (h, a) or None."""
    if not soup:
        return None

    candidates = []

    # 1. Check all divs for clean score text (e.g. "3 - 2", "1-0")
    for div in soup.find_all("div"):
        text = div.get_text(strip=True)
        m = re.match(r"^(\d+)\s*[-–:]\s*(\d+)$", text)
        if m:
            h, a = int(m.group(1)), int(m.group(2))
            # Filter out implausible scores (times like "13-2", max realistic football score ~10)
            if h <= 10 and a <= 10 and h + a <= 15 and not (h == 0 and a == 0):
                candidates.append((h, a))

    # 2. Check h1
    h1 = soup.find("h1")
    if h1:
        m = re.search(r"(\d+)\s*[-–:]\s*(\d+)", h1.get_text())
        if m:
            h, a = int(m.group(1)), int(m.group(2))
            if h <= 10 and a <= 10 and h + a <= 15:
                candidates.append((h, a))

    # 3. Check stat-content tables
    tables = soup.find_all("table", {"class": "stat-content"})
    for table in tables:
        rows = table.find_all("tr")
        for row in rows[:5]:
            cells = row.find_all("td")
            if len(cells) >= 3:
                m = re.search(r"(\d+)\s*[-–:]\s*(\d+)", cells[-1].get_text())
                if m:
                    h, a = int(m.group(1)), int(m.group(2))
                    if h <= 10 and a <= 10 and h + a <= 15:
                        candidates.append((h, a))

    if not candidates:
        return None

    # Return the most common score (likely the match result, not a timestamp or odd)
    from collections import Counter
    best = Counter(candidates).most_common(1)[0][0]
    return best


def run_review(urls_file: str | None = None):
    """Review predictions — auto-fetch from Forebet, fall back to manual input.

    If urls_file is given, read URLs from that file, fetch each, extract score, update DB.
    Otherwise, read unreviewed matches from history.db.
    """
    init_db()
    updated = 0

    if urls_file:
        with open(urls_file) as f:
            urls = [line.strip() for line in f if line.strip() and not line.startswith("#")]
        print(f"Reviewing {len(urls)} URLs from {urls_file}\n")
        for i, url in enumerate(urls, 1):
            print(f"[{i}/{len(urls)}]", end=" ")
            scraper = ForebetScraper(url)
            if scraper.fetch():
                score = _extract_result_from_forebet(scraper.soup)
                if score:
                    # Match against DB by URL
                    conn = get_db()
                    row = conn.execute("SELECT id FROM matches WHERE forebet_url = ?", (url,)).fetchone()
                    conn.close()
                    if row:
                        update_result(row["id"], score[0], score[1])
                        print(f"✓ {score[0]}-{score[1]} (ID {row['id']})")
                        updated += 1
                    else:
                        print(f"  {score[0]}-{score[1]} (no matching DB record)")
                else:
                    print(f"  No score on page")
            else:
                print(f"  Could not fetch")
        print(f"\nUpdated {updated} match results.")
        return

    # DB-based review (existing behavior)
    pending = get_unreviewed_matches(limit=100)
    if not pending:
        print("No unreviewed matches found.")
        return

    print(f"Found {len(pending)} unreviewed matches.\n")
    for m in pending:
        print(f"ID {m['id']}: {m['home_team']} vs {m['away_team']} ({m['match_date']})")
        score = None
        if m.get('forebet_url'):
            scraper = ForebetScraper(m['forebet_url'])
            if scraper.fetch():
                score = _extract_result_from_forebet(scraper.soup)
                if score:
                    update_result(m['id'], score[0], score[1])
                    print(f"  ✓ Auto: {score[0]}-{score[1]}")
        if not score:
            print(f"  URL: {m.get('forebet_url', 'N/A')}")
            try:
                resp = input("  Score (e.g. 2-1) or Enter to skip: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if resp and re.match(r"\d+-\d+", resp):
                parts = resp.split("-")
                update_result(m['id'], int(parts[0]), int(parts[1]))
                print(f"  ✓ Result recorded: {resp}")
            else:
                print("  — Skipped")


def run_learn(url: str):
    """Scrape a results list page and update local database."""
    from forebet_scraper import scrape_results_list
    log(f"Learning from results: {url}")
    
    results = scrape_results_list(url)
    if not results:
        log("No results found on page.")
        return
        
    log(f"Found {len(results)} scores on page. Matching against history.db...")
    
    init_db()
    pending = get_unreviewed_matches(limit=1000)
    pending_map = {m['forebet_url']: m['id'] for m in pending if m.get('forebet_url')}
    
    log(f"Debug: pending_map has {len(pending_map)} entries")
    if results:
        log(f"Debug: first result url: {results[0]['url']}")
    if pending_map:
        log(f"Debug: first pending url: {list(pending_map.keys())[0]}")

    updated = 0
    for res in results:
        match_url = res['url']
        # Try exact match or match without query params
        match_id = pending_map.get(match_url) or pending_map.get(match_url.split('?')[0])
        
        if match_id:
            update_result(match_id, res['home_goals'], res['away_goals'])
            updated += 1
            
    log(f"Successfully updated {updated} match results.")
    if updated > 0:
        print("\n" + "="*55)
        print("NEW CALIBRATION INSIGHTS")
        run_calibration()


# ─────────────────────────────────────────────
# Calibration mode
# ─────────────────────────────────────────────

def run_calibration():
    """Show accuracy stats and calibration data."""
    init_db()
    stats = get_calibration_summary()

    if stats["total"] == 0:
        print("No calibration data yet. Review predictions first with --review.")
        return

    print("=" * 55)
    print("MODEL CALIBRATION REPORT")
    print("=" * 55)
    print(f"\nTotal reviewed: {stats['total']}")
    print(f"Our accuracy:    {stats['our_correct']}/{stats['total']} ({stats['our_pct']}%)")
    print(f"Forebet acc:     {stats['fb_correct']}/{stats['total']} ({stats['fb_pct']}%)")

    if stats["by_confidence"]:
        print(f"\n{'='*55}")
        print("ACCURACY BY CONFIDENCE LEVEL")
        print(f"{'Confidence':<20} {'Total':<8} {'Correct':<8} {'Rate':<8}")
        print("-" * 44)
        for row in stats["by_confidence"]:
            print(f"{row['confidence']:<20} {row['total']:<8} {row['correct']:<8} {row['pct']}%")

    if stats["by_league"]:
        print(f"\n{'='*55}")
        print("ACCURACY BY LEAGUE")
        print(f"{'League':<30} {'Vol':<6} {'Total':<8} {'Correct':<8} {'Rate':<8}")
        print("-" * 60)
        for row in stats["by_league"]:
            league_key = detect_league(row["league"])
            profile = get_profile(league_key)
            vol = profile.get("volatility", 0.1)
            if vol >= 0.25:
                vol_str = f"\033[91m{vol:.2f}\033[0m"
            elif vol >= 0.15:
                vol_str = f"\033[93m{vol:.2f}\033[0m"
            else:
                vol_str = f"\033[92m{vol:.2f}\033[0m"
            # Strip ANSI for width calculation
            plain_vol = f"{vol:.2f}"
            padding = 6 - len(plain_vol)
            print(f"{row['league'][:28]:<30} {vol_str}{' '*padding} {row['total']:<8} {row['our_correct']:<8} {row['our_pct']}%")

    # Suggest profile adjustments
    print(f"\n{'='*55}")
    print("CALIBRATION SUGGESTIONS (LEARNING)")
    for row in stats["by_league"]:
        # Get actual avg goals vs predicted if possible
        league = row["league"]
        total = row["total"]
        acc = row["our_pct"]
        
        if total >= 3:
            if acc < 45:
                print(f"  ⚠ {league}: Low accuracy ({acc}%). Try increasing 'volatility' or 'draw_boost'.")
            elif acc > 75:
                print(f"  ✓ {league}: High accuracy ({acc}%). Profile is well-calibrated.")
            
            # Note: A more advanced version would query goals from DB here

    print(f"\n{'='*55}")
    print("ACTIVE FILTERS (from calibration)")
    print(f"  Min odds: Near Certain ≥ 1.10, High ≥ 1.18, Medium-High ≥ 1.28, Medium ≥ 1.50")
    print(f"  1X2: Near Certain ≥ 58% (≥60% margin≥10%), High ≥ 50% (margin≥10%), MH ≥ 42% (margin≥6%), Medium ≥ 38% (margin≥4%)")
    print(f"  Draw: MH ≥ 36% (margin≥4%), Medium ≥ 33%")
    print(f"  DNB: Home margin ≥ 8% (Medium ≥ 46%), Away margin ≥ 10% (Medium ≥ 48%). Away penalized in volatile leagues.")
    print(f"  DC:  Threshold at 72% combined prob (Medium); MH ≥ 82%")
    print(f"  O/U: Near Certain needs 45% deviation, High ≥ 35%, MH ≥ 18%, Medium ≥ 10%")
    print(f"  BTTS: Yes requires value > 8% (>58% prob), No requires value > 6% (>56% prob)")
    print(f"  All picks filtered through odds-based value check at recommendation time")

    # Show active bias corrections
    try:
        from database import get_calibration_biases, MIN_BIAS_SAMPLES
        biases = get_calibration_biases(min_samples=MIN_BIAS_SAMPLES)
        if biases:
            print(f"\n{'='*55}")
            print("ACTIVE BIAS CORRECTIONS (from calibration learning)")
            print(f"  {'League':<20} {'Market':<8} {'Threshold':<12} {'Bucket':<10} {'Bias':<8} {'Samples':<8}")
            print(f"  {'-'*66}")
            for b in biases[:15]:
                direction = "+" if b['bias'] >= 0 else ""
                print(f"  {b['league'][:18]:<20} {b['market'][:6]:<8} {b['threshold'][:10]:<12} "
                      f"{b['bucket']:<10} {direction}{b['bias']:.3f}  {int(b['sample_count']):<8}")
            if len(biases) > 15:
                print(f"  ... and {len(biases) - 15} more")
    except Exception:
        pass

    print()


# ─────────────────────────────────────────────
# Legacy odds-based mode
# ─────────────────────────────────────────────

def ensure_alias():
    """Create command aliases in ~/.local/bin/ for easy access.

    POSIX: symlinks to the venv-aware `pr` wrapper.
    Windows: .cmd shims invoking .venv\\Scripts\\python.exe (a symlink to
    predict.py is not executable there, and symlinks need admin rights).
    """
    bindir = Path.home() / ".local" / "bin"
    bindir.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).resolve()
    repo = src.parent

    if os.name == "nt":
        venv_py = repo / ".venv" / "Scripts" / "python.exe"
        py = venv_py if venv_py.exists() else Path(sys.executable)
        for name in ("pr", "predict", "predictor"):
            shim = bindir / f"{name}.cmd"
            body = (
                "@echo off\r\n"
                "rem Football Match Predictor\r\n"
                f'"{py}" "{src}" %*\r\n'
            )
            try:
                if shim.exists() and shim.read_text(encoding="utf-8", errors="replace") == body:
                    continue
                shim.write_text(body, encoding="utf-8")
                print(f"Alias created: {shim} -> {py} {src.name}")
            except Exception as e:
                print(f"Warning: could not create alias for {name}: {e}")
        return

    wrapper = repo / "pr"
    target = wrapper if wrapper.exists() else src
    for name in ("pr", "predict", "predictor"):
        bin_path = bindir / name
        if bin_path.exists() and bin_path.samefile(target):
            continue
        try:
            if bin_path.exists() or bin_path.is_symlink():
                bin_path.unlink()
            bin_path.symlink_to(target)
            print(f"Alias created: {bin_path} -> {target}")
        except Exception as e:
            print(f"Warning: could not create alias for {name}: {e}")


# ─────────────────────────────────────────────
# Run logging
# ─────────────────────────────────────────────

class _TeeStream:
    """Write to the terminal *and* to this run's log file.

    Attributes it does not define are forwarded to the real stream, so
    libraries probing ``isatty()`` / ``fileno()`` / ``encoding`` keep seeing
    the terminal they always did.
    """

    def __init__(self, primary, log_file):
        self._primary = primary
        self._log_file = log_file

    def write(self, data):
        if not isinstance(data, str):
            data = str(data)
        try:
            self._primary.write(data)
        except Exception:
            pass
        try:
            self._log_file.write(data)
        except Exception:
            pass
        return len(data)

    def flush(self):
        for stream in (self._primary, self._log_file):
            try:
                stream.flush()
            except Exception:
                pass

    def __getattr__(self, name):
        return getattr(self._primary, name)


_RUN_LOG = {"file": None, "path": None}


def _start_run_log(argv=(), log_dir=None):
    """Tee this run's stdout/stderr into ``logs/run_<timestamp>.log``.

    Every invocation gets its own file, so repeated or concurrent runs never
    overwrite each other's output.  Returns the log path, or None when the log
    cannot be opened (a read-only checkout must still predict).  Calling it
    twice is a no-op.
    """
    if _RUN_LOG["file"] is not None:
        return _RUN_LOG["path"]

    directory = Path(log_dir) if log_dir else Path(__file__).resolve().parent / "logs"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = directory / f"run_{stamp}.log"
        n = 1
        while True:
            try:
                # "x" makes the same-second collision check atomic.
                log_file = open(path, "x", encoding="utf-8", errors="replace")
                break
            except FileExistsError:
                n += 1
                path = directory / f"run_{stamp}_{n}.log"
    except OSError:
        return None

    log_file.write(
        f"# {datetime.now().isoformat(timespec='seconds')}  "
        f"{shlex.join(['pr', *map(str, argv)])}\n"
    )
    log_file.write(f"# cwd: {Path.cwd()}\n\n")
    log_file.flush()

    sys.stdout = _TeeStream(sys.stdout, log_file)
    sys.stderr = _TeeStream(sys.stderr, log_file)
    _RUN_LOG["file"] = log_file
    _RUN_LOG["path"] = path

    latest = directory / "latest.log"
    try:
        if latest.is_symlink():
            latest.unlink()
        if not latest.exists():
            latest.symlink_to(path.name)
    except OSError:
        pass

    atexit.register(_finish_run_log)
    return path


def _finish_run_log(exit_code=None):
    """Close this run's log (idempotent; also called from the __main__ guard)."""
    log_file = _RUN_LOG["file"]
    if log_file is None:
        return
    _RUN_LOG["file"] = None
    status = "" if exit_code is None else f" exit={exit_code}"
    try:
        log_file.write(
            f"\n# run finished {datetime.now().isoformat(timespec='seconds')}{status}\n"
        )
        log_file.flush()
        log_file.close()
    except Exception:
        pass


# ─────────────────────────────────────────────
# Main CLI
# ─────────────────────────────────────────────

def main():
    _start_run_log(sys.argv[1:])
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(
        description="Football Match Predictor v2 — Forebet-powered analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes:
  predict.py links.txt              Scrape Forebet links → predict → save to DB
  predict.py --today --days 30 --high-leagues
                                    30-day slate of measured-high-accuracy leagues
                                    → links/high_30d.html; tune the bar with
                                    --min-league-accuracy / --min-league-matches
  predict.py --today --hot          Today's slate restricted to leagues in
                                    form (7d HOT/WARM, or proven long-run)
                                    → links/hot_1d.html; also works with
                                    --tomorrow/--weekday/--weekend
  predict.py results                Update existing reports with match results (no duplicates)
  predict.py --review               Review past predictions vs actual results
  predict.py --learn <url>           Automated learning from results page
  predict.py --auto-learn            Run continuous learning pipeline (results + calibrate + retrain)
  predict.py --calibrate             Show calibration/accuracy stats
  predict.py --learn-calibration     Analyze bias, store corrections, retrain ML if needed
  predict.py --calibration-report    Generate detailed calibration quality report
  predict.py --force-retrain         Force ML model retraining from all data

Options:
  --high-only    Show only High / Near Certain predictions
  --json         JSON output for scripting
  --no-compare   Skip Forebet comparison display
  --no-reasoning Hide reasoning
  --no-ml, --classic  Disable ML-enhanced model (use classic Poisson only)
        """
    )
    parser.add_argument("file", nargs="?", help="File with Forebet URLs")
    parser.add_argument("--review", nargs="?", const=True, default=None, help="Review past predictions, or review URLs from a file")
    parser.add_argument("--auto", action="store_true", help="Auto-review by re-scraping")
    parser.add_argument("--learn", help="URL of Forebet results page to learn from")
    parser.add_argument("--auto-learn", action="store_true", help="Run continuous learning pipeline (scrape results + calibrate + retrain)")
    parser.add_argument("--calibrate", action="store_true", help="Show calibration stats")
    parser.add_argument("--learn-calibration", action="store_true", help="Run calibration learning: analyze bias and retrain ML model if needed")
    parser.add_argument("--calibration-report", action="store_true", help="Generate detailed calibration quality report")
    parser.add_argument("--force-retrain", action="store_true", help="Force ML model retraining from all available data")
    parser.add_argument("--high-only", action="store_true", help="Show only confident picks")
    parser.add_argument("--html", action="store_true", help="Output as HTML file (predictions.html)")
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    parser.add_argument("--no-open", action="store_true",
                        help="Don't open generated HTML reports in the browser")
    parser.add_argument("--no-compare", action="store_true", help="Skip Forebet comparison")
    parser.add_argument("--no-reasoning", action="store_true", help="Hide reasoning")
    parser.add_argument("--no-ml", "--classic", action="store_true", help="Disable ML-enhanced prediction (use classic model)")
    parser.add_argument("--train-weights", action="store_true", help="Train ensemble weights from historical predictions")
    parser.add_argument("--today", action="store_true", help="Fetch today's upcoming matches per league and write links/today.html")
    parser.add_argument("--tomorrow", action="store_true", help="Fetch tomorrow's upcoming matches per league and write links/tomorrow.html")
    parser.add_argument("--weekday", action="store_true", help="Fetch all Mon–Fri matches and write links/weekday.html (AJAX per day, league-page fallback)")
    parser.add_argument("--weekend", action="store_true", help="Fetch all Sat–Sun matches and write links/weekend.html (AJAX per day, league-page fallback)")
    parser.add_argument("--days", type=int, default=1, metavar="N",
                        help="With --today, fetch N days ahead instead of just "
                             "today + tonight (default: 1)")
    parser.add_argument("--high-leagues", action="store_true",
                        help="With --today, keep only leagues whose measured "
                             "base-relative score clears --min-league-accuracy "
                             "over at least --min-league-matches resolved picks")
    parser.add_argument("--hot-leagues", "--hot", action="store_true",
                        dest="hot_leagues",
                        help="With --today/--tomorrow/--weekday/--weekend, keep "
                             "only leagues in good form: HOT/WARM over the last "
                             "7 days, or (when that sample is thin) a long-run "
                             "base-relative score ≥60 over ≥30 resolved picks")
    parser.add_argument("--min-league-accuracy", type=float, default=70.0,
                        metavar="PCT", help="Minimum base-relative league score "
                        "for --high-leagues (50 = base rate; default: 70)")
    parser.add_argument("--min-league-matches", type=int, default=30,
                        metavar="N", help="Minimum resolved matches before a "
                        "league can qualify for --high-leagues (default: 30)")
    parser.add_argument("--out", help="Write the generated slate to this file "
                        "instead of the default links/<mode>.html")
    parser.add_argument("--fbref", nargs="?", const="all", default=None, help="Scrape FBref xG stats for leagues (e.g. --fbref 9 or --fbref all)")
    parser.add_argument("--all-reports", action="store_true",
                        help="Also write the legacy secondary reports (best/"
                             "consistent/high80/bankers + batch files). Off by "
                             "default; every run already writes the timestamped "
                             "picks/<ts>.html report and the card view")
    parser.add_argument("--high-success", action="store_true",
                        help="Also write the high-success-rate-leagues card view. "
                             "Off by default: on a walk-forward holdout its picks "
                             "scored only +1.1pt base-relative over taking every "
                             "1X2 pick (SE ~2.4pt), so it is not a measured edge.")
    parser.add_argument("--high-success-min-accuracy", type=float, default=60.0,
                        help="Minimum base-relative reliability score (%%) for a "
                             "match to enter the high-success-rate report. 50 = "
                             "the competition's own base rate, so 60 means a "
                             "+10pt measured edge (default: 60)")
    parser.add_argument("--high-success-min-matches", type=int, default=10,
                        help="Minimum scored league+market picks required before "
                             "a league qualifies for the high-success-rate report "
                             "(default: 10)")
    parser.add_argument("--high-success-top", type=int, default=0,
                        help="If > 0, include only the top N qualifying leagues "
                             "by historical accuracy in the high-success-rate report "
                             "(default: 0 = all qualifying leagues)")
    parser.add_argument("--high-success-reliable-only", action="store_true",
                        help="In the high-success-rate report, keep only picks "
                             "whose reliability ledger tier is RELIABLE or WATCH")
    parser.add_argument("--high-success-min-market-accuracy", type=float, default=0.0,
                        help="Optional market-aware filter: minimum base-relative "
                             "league+market score (%%, last 7 days; 50 = base "
                             "rate) for the pick's market. 0 disables (default: 0)")
    parser.add_argument("--high-success-min-market-matches", type=int, default=5,
                        help="Minimum league+market sample size when "
                             "--high-success-min-market-accuracy is enabled "
                             "(default: 5)")
    parser.add_argument("--no-refresh", action="store_true",
                        help="Predict a generated slate exactly as it is on disk. "
                             "By default pr links/today.html re-fetches today's "
                             "fixtures first if the file was built on an earlier "
                             "date, since yesterday's list is already-played matches.")
    parser.add_argument("--workers", type=int, default=2, metavar="N",
                        help="Concurrent Forebet scrapes (default 2). Scraping is "
                             "93%% of run time, so overlapping fetches is the only "
                             "real speedup — but Forebet throttles by volume per IP, "
                             "so keep it low. Sustained: 1 worker 2.50s/match, "
                             "2 workers 1.71s (best), 4 workers 1.89s, 8 workers "
                             "6.57s. A short burst flatters higher numbers, so "
                             "don't read a 20-match test as the real rate.")
    parser.add_argument("--analysis", choices=("default", "pipeline"), default="default",
                        help="Analysis backend. 'pipeline' routes each match through "
                             "pipeline.run_pipeline (the old predict2.py path). Both "
                             "backends write the same DB columns and queue results, "
                             "so their accuracy is directly comparable over time.")

    args = parser.parse_args()

    ensure_alias()
    init_db()

    # Every run writes the timestamped picks report (the reliability-gated
    # report) and the timestamped card view (latest_<ts>.html or <Team>_<ts>.html).
    # The remaining
    # per-angle reports (best/consistent/high80/bankers/batch_NNN) each
    # reprint the model's own stated probability without any statement of how
    # often that kind of pick has actually landed, which is why so many of
    # them read as confident and are wrong. They stay available behind
    # --all-reports for anyone who wants the raw views.
    global WRITE_LEGACY_REPORTS
    WRITE_LEGACY_REPORTS = bool(getattr(args, "all_reports", False))

    # Handle "results" as a special positional command (pr results)
    if args.file and args.file.lower() == "results":
        from update_results import main as update_results_main
        update_results_main()
        return

    # Handle "output" as a special positional command (pr output): regenerate
    # the filtered report predictions/output_<ts>.html from predictions/latest_<ts>.html.
    if args.file and args.file.lower() == "output":
        import importlib.util as _ilu
        import reliable_report as _rr
        _spec = _ilu.spec_from_file_location("filter_output",
                                            Path(__file__).parent / "scripts" / "filter_output.py")
        _mod = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        _pred_dir = Path(__file__).parent / "predictions"
        _src_card = _rr.latest_stamp(_pred_dir, "latest") or _pred_dir / "latest.html"
        _mod.main(src=_src_card, dst=_pred_dir / "output.html")
        return

    # Handle "output2" as a special positional command (pr output2): green
    # league 7d + Forebet agrees.
    if args.file and args.file.lower() == "output2":
        import importlib.util as _ilu
        import reliable_report as _rr
        _spec = _ilu.spec_from_file_location("filter_output2",
                                            Path(__file__).parent / "scripts" / "filter_output2.py")
        _mod = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        _pred_dir = Path(__file__).parent / "predictions"
        _src_card = _rr.latest_stamp(_pred_dir, "latest") or _pred_dir / "latest.html"
        _mod.main(src=_src_card, dst=_pred_dir / "output2.html")
        return

    # Handle "consensus" (or "agreement"): all three 1X2 sources agree, plus
    # the tier where Poisson + ML agree and only Forebet differs.
    if args.file and args.file.lower() in ("consensus", "agreement"):
        import importlib.util as _ilu
        import reliable_report as _rr
        _spec = _ilu.spec_from_file_location("filter_agreement",
                                            Path(__file__).parent / "scripts" / "filter_agreement.py")
        _mod = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        _pred_dir = Path(__file__).parent / "predictions"
        _src_card = _rr.latest_stamp(_pred_dir, "latest") or _pred_dir / "latest.html"
        _mod.main(src=_src_card, dst=_pred_dir / "agreement.html")
        return

    # Auto-run calibration learning on prediction runs (analyze bias + check retrain)
    # Disabled by default: step_scrape_results is slow and blocks predictions.
    # Run explicit modes instead: --auto-learn, --learn-calibration, --calibration-report
    if args.file and not args.no_ml and False:
        _maybe_auto_calibrate()

    if args.auto_learn:
        try:
            from auto_learn import run_full_pipeline
        except ImportError:
            from scripts.auto_learn import run_full_pipeline
        run_full_pipeline(
            days_back=30,
            delay=0.3,
            max_matches=500,
        )
        return

    if args.learn:
        run_learn(args.learn)
        return

    if args.fbref:
        from fbref_scraper import FBrefSquadScraper, save_fbref_stats, update_matches_with_fbref, FBREF_LEAGUES
        leagues_to_scrape = list(FBREF_LEAGUES.keys()) if args.fbref == "all" else [args.fbref]
        for lid in leagues_to_scrape:
            if lid not in FBREF_LEAGUES:
                print(f"Unknown league ID: {lid}. Available: {', '.join(FBREF_LEAGUES.keys())}")
                continue
            print(f"Scraping FBref for {FBREF_LEAGUES[lid]['name']} (ID {lid})...")
            scraper = FBrefSquadScraper(use_selenium=False)
            stats = scraper.scrape_league(lid)
            if stats:
                save_fbref_stats(stats)
                update_matches_with_fbref(lid)
            else:
                print(f"  No stats scraped for {FBREF_LEAGUES[lid]['name']}")
        return

    if args.learn_calibration:
        from calibration_learner import run_calibration_learning
        run_calibration_learning(analyze=True, retrain=True, report=False)
        return

    if args.calibration_report:
        from calibration_learner import calibration_report
        calibration_report(verbose=True)
        return

    if args.force_retrain:
        from calibration_learner import auto_retrain
        did = auto_retrain(force=True)
        print(f"Retrain {'succeeded' if did else 'failed or not needed'}")
        return

    if args.calibrate:
        run_calibration()
        return

    if args.train_weights:
        from database import train_weights_from_history
        print("Training ensemble weights from historical predictions...")
        result = train_weights_from_history(market="1X2", min_samples=10)
        print(f"Updated weights for {result['leagues_updated']} leagues")
        # Show top 10 by sample size
        sorted_leagues = sorted(result['details'].items(), key=lambda x: x[1]['total'], reverse=True)[:10]
        print("\nTop 10 leagues:")
        for league, info in sorted_leagues:
            print(f"  {league[:30]:30s} n={info['total']:3d} FB={info['forebet_acc']}% PM={info['poisson_ml_acc']}%")
            print(f"    Weights: FB={info['weights']['forebet']:.1%} P={info['weights']['poisson']:.1%} ML={info['weights']['ml']:.1%}")
        return

    if args.review:
        run_review(urls_file=None if args.review is True else args.review)
        return

    if args.today:
        fetch_today_links(
            out_file=args.out, days=args.days, high_leagues=args.high_leagues,
            hot_leagues=args.hot_leagues,
            min_league_accuracy=args.min_league_accuracy,
            min_league_matches=args.min_league_matches)
        return

    if args.tomorrow:
        # Fetch a 2-day window (today + tomorrow) and note it clearly.
        out_file = args.out or ("links/hot_tomorrow.html" if args.hot_leagues
                                else "links/tomorrow.html")
        fetch_today_links(
            out_file=out_file,
            days=2,
            high_leagues=args.high_leagues,
            hot_leagues=args.hot_leagues,
            min_league_accuracy=args.min_league_accuracy,
            min_league_matches=args.min_league_matches)
        # Add a note in the links file
        try:
            with open(out_file) as f:
                lines = f.readlines()
            with open(out_file, "w") as f:
                f.write(lines[0] + "\n")
                f.write("# Note: This is a 2-day window (today + tomorrow).\n")
                f.write("# Run 'pr links/tomorrow.html' to predict these matches.\n")
                for line in lines[1:]:
                    if line.strip():
                        f.write(line + "\n")
        except Exception:
            pass
        return

    if args.weekday:
        fetch_weekday_links(out_file=args.out, hot_leagues=args.hot_leagues)
        return

    if args.weekend:
        fetch_weekend_links(out_file=args.out, hot_leagues=args.hot_leagues)
        return

    if args.file:
        # A generated slate goes stale silently: yesterday's links/today.html is
        # a list of matches that have already been played, so the run "succeeds"
        # while predicting nothing bettable. Refresh it in place so one command
        # is all it takes. Custom slates (links/high_30d.html etc.) carry their
        # generation parameters in the header so they refresh the same way.
        if not args.no_refresh:
            base = os.path.basename(args.file)
            kind = {"today.html": "today", "weekday.html": "weekday",
                    "weekend.html": "weekend",
                    "hot_weekday.html": "weekday",
                    "hot_weekend.html": "weekend",
                    "hot_tomorrow.html": "today"}.get(base)
            if kind is None and re.match(
                    r"^(?:(?:high|hot)(?:_(?:high|hot))?|today)_\d+d\.html$", base):
                kind = "today"
            if kind:
                stale, why = _slate_needs_refresh(args.file, kind)
                if stale:
                    log(f"[{args.file}] is out of date — {why}. Refreshing…")
                    try:
                        meta = _slate_meta(args.file)
                        hot = bool(int(meta.get("hot", 0)))
                        if kind == "today":
                            fetch_today_links(
                                out_file=args.file,
                                days=int(meta.get("days", 1)),
                                high_leagues=bool(int(meta.get("high", 0))),
                                hot_leagues=hot,
                                min_league_accuracy=float(meta.get("acc", 70.0)),
                                min_league_matches=int(meta.get("n", 30)))
                        elif kind == "weekend":
                            fetch_weekend_links(out_file=args.file, hot_leagues=hot)
                        else:
                            fetch_weekday_links(out_file=args.file, hot_leagues=hot)
                    except Exception as exc:
                        log(f"  [refresh failed: {exc} — using the existing file]")

        # Detect if argument is a URL or a file path
        if args.file.startswith("http://") or args.file.startswith("https://"):
            import tempfile
            with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as f:
                f.write(args.file + "\n")
                tmp_path = f.name
            run_forebet_predictions(
                tmp_path,
                show_reasoning=not args.no_reasoning,
                high_only=args.high_only,
                json_out=args.json,
                html_out=args.html,
                compare_forebet=not args.no_compare,
                use_ml=not args.no_ml,
                single_link=True,
                workers=args.workers,
                analysis=args.analysis,
                high_success_min_accuracy=args.high_success_min_accuracy,
                high_success_min_matches=args.high_success_min_matches,
                high_success_top=args.high_success_top,
                high_success_reliable_only=args.high_success_reliable_only,
                high_success_min_market_accuracy=args.high_success_min_market_accuracy,
                high_success_min_market_matches=args.high_success_min_market_matches,
                write_high_success=args.high_success,
                open_reports=False,
            )
            os.unlink(tmp_path)
        else:
            run_forebet_predictions(
                args.file,
                show_reasoning=not args.no_reasoning,
                high_only=args.high_only,
                json_out=args.json,
                html_out=args.html,
                compare_forebet=not args.no_compare,
                use_ml=not args.no_ml,
                workers=args.workers,
                analysis=args.analysis,
                high_success_min_accuracy=args.high_success_min_accuracy,
                high_success_min_matches=args.high_success_min_matches,
                high_success_top=args.high_success_top,
                high_success_reliable_only=args.high_success_reliable_only,
                high_success_min_market_accuracy=args.high_success_min_market_accuracy,
                high_success_min_market_matches=args.high_success_min_market_matches,
                write_high_success=args.high_success,
                open_reports=not args.no_open,
            )
    else:
        parser.print_help()


def _save_html_output(results, match_urls, compare_forebet, high_only, pred_dir, html_out_path):
    """Save terminal output as HTML summary file.

    Generates an HTML file with key results and statistics from the prediction run.
    The file is saved as output_<timestamp>.html in the predictions directory.
    """
    import datetime
    from pathlib import Path
    from reliable_report import load_ledger, classify_pick, TIER_RELIABLE, TIER_WATCH, TIER_HELD

    now = datetime.datetime.now()
    ts = now.strftime('%Y%m%d_%H%M%S')
    output_file = pred_dir / f'output_{ts}.html'

    # Load ledger for tier information
    try:
        ledger = load_ledger()
    except Exception:
        ledger = {}

    # Calculate statistics
    total = len(results)
    if total == 0:
        html_lines = [
            '<!DOCTYPE html>',
            '<html lang="en">',
            '<head>',
            '<meta charset="UTF-8">',
            '<meta name="viewport" content="width=device-width, initial-scale=1.0">',
            '<title>Prediction Output Summary</title>',
            '<style>',
            '* { margin:0; padding:0; box-sizing:border-box; }',
            'body { font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:#0f172a; color:#e2e8f0; padding:20px; }',
            '.h1 { font-size:1.4rem; margin-bottom:4px; }',
            '.sub { color:#94a3b8; font-size:0.85rem; margin-bottom:22px; max-width:62ch; line-height:1.5; }',
            '.card { display:block; max-width:34rem; padding:16px 18px; border:1px solid #334155; border-left:4px solid #22c55e; border-radius:8px; text-decoration:none; color:inherit; background:#1e293b; }',
            '.card:hover { border-color:#22c55e; }',
            '.card b { display:block; font-size:1.05rem; margin-bottom:5px; color:#f1f5f9; }',
            '.card span { color:#94a3b8; font-size:0.82rem; line-height:1.5; display:block; }',
            'code { background:#1e293b; border:1px solid #334155; border-radius:4px; padding:1px 5px; font-size:0.85em; }',
            '</style>',
            '</head>',
            '<body>',
            '<h1>&#9917; Prediction Output Summary</h1>',
            '<p class="sub">No results were generated from this run.</p>',
            '</body>',
            '</html>'
        ]
        output_file = Path(html_out_path)
        output_file.write_text("\n".join(html_lines))
        return

    # Tier counts
    reliable = 0
    watch = 0
    held = 0
    correct = 0
    incorrect = 0

    for r in results:
        tier = r.get('tier', 'Unknown')
        if tier == 'RELIABLE':
            reliable += 1
        elif tier == 'WATCH':
            watch += 1
        elif tier == 'HELD':
            held += 1

        # Check if pick was correct
        actual_hg = r.get('actual_home_goals')
        actual_ag = r.get('actual_away_goals')
        if actual_hg is not None and actual_ag is not None:
            if r.get('correct_pick') is True:
                correct += 1
            elif r.get('correct_pick') is False:
                incorrect += 1

    accuracy_pct = f"{correct/total*100:.1f}%" if total > 0 else "N/A"

    html_lines = [
        '<!DOCTYPE html>',
        '<html lang="en">',
        '<head>',
        '<meta charset="UTF-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1.0">',
        '<title>Prediction Output Summary</title>',
        '<style>',
        '* { margin:0; padding:0; box-sizing:border-box; }',
        'body { font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:#0f172a; color:#e2e8f0; padding:20px; }',
        '.h1 { font-size:1.4rem; margin-bottom:4px; }',
        '.sub { color:#94a3b8; font-size:0.85rem; margin-bottom:22px; max-width:62ch; line-height:1.5; }',
        '.card { display:block; max-width:34rem; padding:16px 18px; border:1px solid #334155; border-left:4px solid #22c55e; border-radius:8px; text-decoration:none; color:inherit; background:#1e293b; }',
        '.card:hover { border-color:#22c55e; }',
        '.card b { display:block; font-size:1.05rem; margin-bottom:5px; color:#f1f5f9; }',
        '.card span { color:#94a3b8; font-size:0.82rem; line-height:1.5; display:block; }',
        'code { background:#1e293b; border:1px solid #334155; border-radius:4px; padding:1px 5px; font-size:0.85em; }',
        '</style>',
        '</head>',
        '<body>',
        '<h1>&#9917; Prediction Output Summary</h1>',
        '<p class="sub">Run completed at ' + now.strftime('%Y-%m-%d %H:%M') + '</p>',
        '<div class="card">',
        '<b>Total matches:</b> ' + str(total) + '<br>',
        '<b>RELIABLE picks:</b> ' + str(reliable) + '<br>',
        '<b>WATCH picks:</b> ' + str(watch) + '<br>',
        '<b>HELD picks:</b> ' + str(held) + '<br>',
        '<b>Correct picks:</b> ' + str(correct) + '<br>',
        '<b>Incorrect picks:</b> ' + str(incorrect) + '<br>',
        '<b>Accuracy:</b> ' + accuracy_pct + '</div>',
        '</body>',
        '</html>'
    ]

    output_file = Path(html_out_path)
    output_file.write_text("\n".join(html_lines))


if __name__ == "__main__":
    _exit_code = 0
    try:
        main()
    except SystemExit as _exc:
        _exit_code = (_exc.code if isinstance(_exc.code, int)
                      else (0 if _exc.code is None else 1))
        raise
    except KeyboardInterrupt:
        _exit_code = 130
        raise
    except BaseException:
        _exit_code = 1
        raise
    finally:
        _finish_run_log(_exit_code)
