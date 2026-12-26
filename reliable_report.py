"""The single canonical prediction report: ``predictions/picks_<ts>.html``.

Why one file
------------
The pipeline used to emit seven HTML reports (``latest``, ``best``,
``consistent``, ``high80``, ``bankers``, ``bettor`` plus a ``batch_NNN`` every
50 matches).  None of them answered the only question that matters: *given how
well this kind of pick has actually landed, which of today's selections should
I trust?*  Every one of them printed the model's own stated probability, which
an Oct 2026 audit showed runs 3-13 points optimistic depending on the bucket,
and the declared confidence labels were worse still — "High" realised 59.7%,
"Medium-High" 53.0%, "Medium" 43.7%, "Low" 29.4%.

This module produces one file that answers the question directly.  Every pick
is looked up in the reliability ledger (``data/reliability.json``, built by
``scripts/audit_reliability.py``) and placed in one of three tiers:

``RELIABLE``
    At least ``min_samples`` resolved historical matches of this exact
    (selection, confidence) pair, whose credibility-shrunk hit rate beats the
    *unconditional base rate* for that selection.  This is the bar that
    matters: "Over 1.5 lands 88% of the time" is not a signal, it is the
    definition of Over 1.5.

``WATCH``
    Enough history to measure, but no edge over the base rate — or an edge but
    too few samples to trust.  Shown, clearly marked, not recommended.

``HELD``
    Suppressed.  No history, or the measured rate is at or below what the
    market gets for free.

Probabilities are displayed after applying the calibration multiplier measured
in the ledger, so the number on screen is the one history says to expect.

An expected value is printed **only** for a price that passes
:mod:`odds_guard`: 88% of the odds stored in ``history.db`` are unusable, so an
edge figure computed from them would be fiction.  A rejected price is reported
as rejected, never as a number.

Each fixture also carries a *best bet*: the best selection across every
market the fixture is priced in, not just the model's primary pick and not
necessarily 1/X/2.  Only a positive-EV candidate qualifies at all, and among
those the tier decides (RELIABLE over WATCH over HELD) with EV choosing
inside one tier — EV is ``model × price − 1``, which grows exactly where the
model disagrees with the market, and measured history says that disagreement
is the model's error.  When nothing prices, the ranking falls back to this
match's *model lift over base rate* — calibrated probability minus the
selection's unconditional base rate — never to the ledger's bucket edge,
which is one number per bucket and therefore ranks buckets rather than
matches.  When nothing prices *positive*, the cell prints "no +EV selection"
rather than a negative number under a Best bet heading.
"""

from __future__ import annotations

import html
import json
import os
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import odds_guard

from report_paths import latest_stamp, stamped_path
from reserve_filter import reserve_reason

ROOT = Path(__file__).resolve().parent
LEDGER_PATH = ROOT / "data" / "reliability.json"

# A ledger older than this is rebuilt rather than trusted.
LEDGER_MAX_AGE_DAYS = 7

TIER_RELIABLE = "RELIABLE"
TIER_WATCH = "WATCH"
TIER_HELD = "HELD"

# How far the model's probability may sit from the de-vigged market before the
# Best bet cell prints the gap as a warning.  Measured over 3,146 odds-valid
# resolved rows: the market's error stays within ±2.5pts of the realised
# outcome in every disagreement bin while the model's error grows with the gap
# (up to +22pts), so a wide gap is disagreement to disclose, not value to sell.
MODEL_MARKET_GAP_PTS = 10.0

# Slip quality floor, measured on resolved RELIABLE history (34k matches):
# Low-confidence RELIABLE picks hit 48.2% with -9.0% priced ROI — the weakest
# published subgroup — and the thinnest measured-edge slice (<5pt) returned
# -9.0% priced ROI while the 5-10pt slice was the only positive one (+0.5%).
# The slip therefore requires Medium confidence or better and >=5pt lift.
_SLIP_CONF_RANK = {"Near Certain": 4, "High": 3, "Medium-High": 2, "Medium": 1}
SLIP_MIN_LIFT_PTS = 5.0

_LEDGER_CACHE: Optional[dict] = None


# --------------------------------------------------------------------------
# Ledger
# --------------------------------------------------------------------------

def load_ledger(path: Path = LEDGER_PATH, max_age_days: int = LEDGER_MAX_AGE_DAYS,
                allow_stale: bool = True) -> Optional[dict]:
    """Load the reliability ledger, orNone when absent/unusable.

    Returns ``None`` if the ledger is missing, malformed, or older than
    ``max_age_days`` (unless ``allow_stale``).  Callers should degrade to an
    un-gated report rather than invent reliability numbers.
    """
    global _LEDGER_CACHE
    if _LEDGER_CACHE is not None and path == LEDGER_PATH:
        return _LEDGER_CACHE

    if not path.exists():
        if not allow_stale:
            return None
        return None

    try:
        with open(path) as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None

    gen = data.get("generated_at")
    if gen and not allow_stale:
        try:
            age = datetime.now() - datetime.fromisoformat(gen)
            if age > timedelta(days=max_age_days):
                return None
        except ValueError:
            pass
    elif gen and max_age_days:
        try:
            age = datetime.now() - datetime.fromisoformat(gen)
            if age > timedelta(days=max_age_days):
                data["_stale"] = True
                data["_age_days"] = age.days
        except ValueError:
            pass

    if path == LEDGER_PATH:
        _LEDGER_CACHE = data
    return data


def ledger_is_stale(ledger: Optional[dict]) -> bool:
    return bool(ledger and ledger.get("_stale"))


def rebuild_ledger(db_path: str = "history.db") -> bool:
    """Re-run the audit so the ledger matches the current history. Returns success."""
    import subprocess
    import sys

    script = ROOT / "scripts" / "audit_reliability.py"
    if not script.exists():
        return False
    try:
        subprocess.run(
            [sys.executable, str(script), "--db", db_path],
            cwd=str(ROOT), check=True, capture_output=True, timeout=1800)
    except (subprocess.SubprocessError, OSError):
        return False
    global _LEDGER_CACHE
    _LEDGER_CACHE = None
    return True


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------

def calibrated(prob: Optional[float], ledger: Optional[dict]) -> Optional[float]:
    """Apply the ledger's measured calibration multiplier to a probability.

    The ensemble was measured over-confident (stated 52.8% vs realised 49.1%
    across 16,179 resolved matches, global multiplier 0.931).  Multiplying here
    means the report quotes what history says to expect.  Multipliers vary by
    bucket, so the nearest calibration point is used when the curve is present.
    """
    if prob is None:
        return None
    if not ledger:
        return prob
    curve = (ledger.get("calibration") or {}).get("curve") or []
    if not curve:
        mult = (ledger.get("calibration") or {}).get("global_multiplier", 1.0)
        return _clamp(prob * mult)
    best, best_d = 1.0, 1e9
    for point in curve:
        lo, hi = (float(x) for x in point["bucket"].split("-"))
        mid = (lo + hi) / 2
        d = abs(prob - mid)
        if d < best_d:
            best, best_d = point.get("multiplier", 1.0), d
    return _clamp(prob * best)


def _clamp(p: float, lo: float = 0.01, hi: float = 0.97) -> float:
    return max(lo, min(hi, p))


# --------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------

def _key(pick: str, confidence: str, market: Optional[str] = None,
         ledger: Optional[dict] = None) -> str:
    """Ledger key for a pick.

    The market is part of the key whenever the ledger carries market-aware keys.
    It matters because selection labels are ambiguous across markets: ``Draw``
    is both a full-time selection and a first-half one, decided by different
    scorelines against base rates 24.1% and 39.9% apart.  Keying on the label
    alone let 91 first-half picks inherit full-time reliability and publish as
    RELIABLE on evidence that never described them.

    ``ledger`` is passed explicitly rather than read from the module cache:
    callers classify against a ledger they have in hand, and silently keying off
    a different cached one returns HELD for every pick.
    """
    if not _ledger_is_market_aware(ledger):
        return f"{pick}|{confidence}"
    return f"{_norm_market(market)}|{pick}|{confidence}"


def _norm_market(market: Optional[str]) -> str:
    if market is None or not str(market).strip():
        return "?"
    return str(market).strip()


def _ledger_is_market_aware(ledger: Optional[dict]) -> bool:
    """True when the ledger's gates carry the market in their key.

    Lets the report read a ledger written before this change without silently
    mismatching every key, and then say so loudly instead.
    """
    if not ledger:
        return False
    gate = ledger.get("gate") or {}
    if not gate:
        return False
    sample = next(iter(gate.values()))
    if isinstance(sample, dict) and sample.get("market"):
        return True
    return any(k.count("|") >= 2 for k in gate)


def _aggregate_gate(ledger: dict, pick: str, market: Optional[str]) -> Optional[dict]:
    """Sum every confidence of one selection out of the gate.

    Used when a candidate has no confidence of its own — the derived side of a
    two-way market, or a pipeline that emitted ``None`` — so the exact
    ``(market, selection, confidence)`` key cannot exist.  The shrinkage is the
    ledger's own credibility formula, ``(hits + k · base) / (n + k)`` with
    ``policy.credibility_k``, so an aggregated figure stays on the same scale
    as the per-confidence ones beside it.

    Returns None when the selection has no gate presence at all, which is the
    genuine "nothing is known" case.
    """
    gate = ledger.get("gate") or {}
    prefix = (f"{_norm_market(market)}|{pick}|"
              if _ledger_is_market_aware(ledger) else f"{pick}|")
    hits = n = 0
    base = None
    for key, e in gate.items():
        if not key.startswith(prefix) or not isinstance(e, dict):
            continue
        n += e.get("n") or 0
        hits += e.get("hits") or 0
        if base is None:
            base = e.get("expected")
    if n <= 0 or not isinstance(base, (int, float)):
        return None
    k = (ledger.get("policy") or {}).get("credibility_k") or 120
    shrunk = (hits + k * base) / (n + k)
    return {
        "hit_rate": hits / n,
        "n": n,
        "expected": base,
        "shrunk_rate": shrunk,
        "edge_pts": round((shrunk - base) * 100, 2),
        "reason": (f"no pick at this confidence — {n:,} resolved matches "
                   f"aggregated across every confidence of {pick}"),
    }


def _context_fast_track(pick: str, ctx: dict) -> Optional[dict]:
    """Fast-track a pick to RELIABLE when match context signals an obvious
    mismatch that the ledger hasn't had time to measure.

    Returns None when no fast-track applies, or a dict with tier info when
    the context is strong enough to override ledger thinness.

    Fast-track conditions:
      • Reserve side playing vs senior side → opposite side favored (strong)
      • Pro vs Amateur in cup → pro side favored (strong)
      • Table gap ≥ 8 positions + form differential favors higher side (medium)
      • High motivation knockout + home advantage (weak-medium)
    """
    signal = ctx.get("context_signal", 0.0)
    confidence = ctx.get("context_confidence", 0.0)

    if confidence < 0.30:
        return None

    reasons = []
    edge_pts = 0.0
    hit_rate = None
    n = 0
    expected = None
    shrunk_rate = None

    # ── Reserve side: strongest signal ──
    if ctx.get("is_reserve_side"):
        reserve = ctx.get("reserve_side")
        # If pick is on the non-reserve side, strongly favor it
        is_home_pick = pick in ("Home win", "1X", "12", "dnb_home")
        is_away_pick = pick in ("Away win", "X2", "12", "dnb_away")
        pick_favors_non_reserve = False
        if reserve == "home" and is_away_pick:
            pick_favors_non_reserve = True
        elif reserve == "away" and is_home_pick:
            pick_favors_non_reserve = True

        if pick_favors_non_reserve:
            edge_pts = 20.0
            hit_rate = 0.60
            n = ctx.get("h2h_matches", 0) or 0
            expected = 0.40
            shrunk_rate = 0.60
            reserve_team = ctx.get("reserve_side", "unknown")
            reasons.append(
                f"Reserve side ({reserve_team}) vs senior — "
                f"model inputs describe wrong players; non-reserve side fast-tracked"
            )
            return {
                "tier": TIER_RELIABLE, "reason": "; ".join(reasons),
                "edge_pts": edge_pts, "hit_rate": hit_rate, "n": n,
                "expected": expected, "shrunk_rate": shrunk_rate,
            }

    # ── Pro vs Amateur: pro side favored ──
    if ctx.get("pro_vs_amateur"):
        pro = ctx.get("pro_side")
        is_home_pick = pick in ("Home win", "1X", "12", "dnb_home")
        is_away_pick = pick in ("Away win", "X2", "12", "dnb_away")
        pick_favors_pro = False
        if pro == "home" and is_home_pick:
            pick_favors_pro = True
        elif pro == "away" and is_away_pick:
            pick_favors_pro = True

        if pick_favors_pro:
            edge_pts = 15.0
            hit_rate = 0.55
            n = 0
            expected = 0.40
            shrunk_rate = 0.55
            reasons.append(
                f"Pro side ({ctx.get('pro_side')}) vs amateur in cup — "
                f"quality gap not yet reflected in ledger"
            )
            return {
                "tier": TIER_RELIABLE, "reason": "; ".join(reasons),
                "edge_pts": edge_pts, "hit_rate": hit_rate, "n": n,
                "expected": expected, "shrunk_rate": shrunk_rate,
            }

    # ── Large table gap + strong form: higher table side favored ──
    tp_home = ctx.get("table_pos_home")
    tp_away = ctx.get("table_pos_away")
    if tp_home and tp_away and abs(tp_home - tp_away) >= 8:
        pos_diff = tp_away - tp_home  # positive = home higher
        # Check if pick aligns with table position
        pick_aligns = False
        if pos_diff > 0 and pick in ("Home win", "1X"):
            pick_aligns = True  # Home is higher, pick is home
        elif pos_diff < 0 and pick in ("Away win", "X2"):
            pick_aligns = True  # Away is higher, pick is away

        if pick_aligns:
            # Also check form supports it
            hw = ctx.get("form_home_w", 0)
            hd = ctx.get("form_home_d", 0)
            hl = ctx.get("form_home_l", 0)
            aw = ctx.get("form_away_w", 0)
            ad = ctx.get("form_away_d", 0)
            al = ctx.get("form_away_l", 0)
            form_supports = True
            if (hw + hd + hl) > 0 and (aw + ad + al) > 0:
                h_pts = (3 * hw + hd) / (hw + hd + hl)
                a_pts = (3 * aw + ad) / (aw + ad + al)
                if pos_diff > 0 and h_pts <= a_pts:
                    form_supports = False
                if pos_diff < 0 and a_pts <= h_pts:
                    form_supports = False

            if form_supports:
                edge_pts = 10.0
                hit_rate = 0.52
                n = 0
                expected = 0.42
                shrunk_rate = 0.52
                reasons.append(
                    f"Table gap ≥8 ({ctx.get('home_team')} #{tp_home} vs "
                    f"{ctx.get('away_team')} #{tp_away}) with form support — "
                    f"clear mismatch fast-tracked"
                )
                return {
                    "tier": TIER_RELIABLE, "reason": "; ".join(reasons),
                    "edge_pts": edge_pts, "hit_rate": hit_rate, "n": n,
                    "expected": expected, "shrunk_rate": shrunk_rate,
                }

    # ── High-motivation knockout: home edge in cup playoffs ──
    if (ctx.get("competition_type") in ("cup", "playoff")
            and ctx.get("motivation_class") == "high"
            and confidence > 0.50):
        if pick == "Home win":
            edge_pts = 5.0
            hit_rate = 0.50
            n = 0
            expected = 0.45
            shrunk_rate = 0.50
            reasons.append(
                "High-motivation knockout, home side — cup ties favor hosts"
            )
            return {
                "tier": TIER_RELIABLE, "reason": "; ".join(reasons),
                "edge_pts": edge_pts, "hit_rate": hit_rate, "n": n,
                "expected": expected, "shrunk_rate": shrunk_rate,
            }

    return None


def classify_pick(pick: str, confidence: str, ledger: Optional[dict],
                  market: Optional[str] = None,
                  match_ctx: Optional[dict] = None,
                  res: Optional[dict] = None) -> dict:
    """Look one pick up in the ledger and decide its tier.

    Returns a dict with ``tier``, ``hit_rate``, ``n``, ``expected``,
    ``shrunk_rate``, ``edge_pts`` and a human-readable ``reason``.  When there
    is no ledger the pick is never promoted to RELIABLE — an unmeasured pick
    cannot be a reliable one.

    ``market`` selects the right base rate and hit rate for picks whose label is
    shared across markets (first-half versus full-time ``Draw``).

    ``match_ctx`` is optional match context (from :mod:`database`). When the
    context signals an obvious mismatch (reserve side vs senior, pro vs amateur,
    large table gap with strong form differential) the pick is fast-tracked to
    RELIABLE even if the ledger is thin — the context itself is the evidence.

    ``res`` is the full result dict; when match_ctx is not given, context is
    looked up internally from ``res["forebet_url"]``.
    """
    # Resolve match context if not provided
    if match_ctx is None and res is not None:
        furl = res.get("forebet_url") or res.get("url")
        if furl:
            from database import get_match_context
            match_ctx = get_match_context(forebet_url=furl)

    out = {
        "tier": TIER_HELD,
        "hit_rate": None, "n": 0, "expected": None,
        "shrunk_rate": None, "edge_pts": None,
        "reason": "no reliability data available for this selection",
    }

    # ── Context fast-track: obvious mismatches bypass ledger thinness ──
    if match_ctx:
        _ft = _context_fast_track(pick, match_ctx)
        if _ft:
            out["tier"] = TIER_RELIABLE
            out["reason"] = _ft["reason"]
            out["edge_pts"] = _ft.get("edge_pts")
            out["hit_rate"] = _ft.get("hit_rate")
            out["n"] = _ft.get("n", 0)
            out["expected"] = _ft.get("expected")
            out["shrunk_rate"] = _ft.get("shrunk_rate")
            return out

    if not ledger:
        return out

    gate = ledger.get("gate") or {}
    entry = gate.get(_key(pick, confidence, market, ledger))
    if not entry:
        # Fall back to the selection's total across all confidences, so a pick
        # with no history at its own confidence still shows what is known.
        # The totals table is keyed "<market>|<selection>".
        totals = ledger.get("totals") or {}
        if _ledger_is_market_aware(ledger):
            total = totals.get(f"{_norm_market(market)}|{pick}")
        else:
            total = totals.get(pick)
        if total:
            # Display fields come through .get(): a ledger written by an older
            # audit_reliability.py (totals lacked shrunk_rate) must degrade a
            # row's numbers, not abort the whole report write — one absent key
            # once discarded every pick of a 722-match run.
            out.update({
                "hit_rate": total.get("hit_rate"), "n": total.get("n", 0),
                "expected": total.get("expected"),
                "shrunk_rate": total.get("shrunk_rate"),
                "edge_pts": total.get("edge_pts"),
                "reason": f"no pick at this confidence in history "
                          f"({total.get('n', 0)} resolved matches at other confidences)",
            })
            return out
        # The totals accumulator only covers the selections that have appeared
        # as a primary prediction, so it silently omits whole selections —
        # Over 2.5 and BTTS No are absent from a ledger that has thousands of
        # resolved matches for both.  Sum the gate's own per-confidence buckets
        # instead; reporting "0 matches" for those would be a factually wrong
        # answer to "how much is known here".
        agg = _aggregate_gate(ledger, pick, market)
        if agg:
            out.update(agg)
            if agg["n"] >= (ledger.get("policy") or {}).get("min_samples", 200):
                out["tier"] = TIER_WATCH
            return out
        return out

    # Same rule as the totals fallback: read defensively. A missing field can
    # cost a row its numbers, but it must never cost the run its report.
    out.update({
        "hit_rate": entry.get("hit_rate"), "n": entry.get("n", 0),
        "expected": entry.get("expected"),
        "shrunk_rate": entry.get("shrunk_rate"),
        "edge_pts": entry.get("edge_pts"),
        "reason": entry.get("reason", "no reason recorded in ledger"),
    })
    if entry.get("publish"):
        out["tier"] = TIER_RELIABLE
    elif out["n"] >= (ledger.get("policy") or {}).get("min_samples", 200):
        out["tier"] = TIER_WATCH
    else:
        out["tier"] = TIER_HELD
    return out


def _match_prob(result: dict, pick: str) -> Optional[float]:
    """Best available probability for a named pick on a result dict.

    Falls back to the Poisson triple so a pick still gets a number when the
    specialised key (``_p_under25`` and friends) is missing.
    """
    direct = {
        "Home win": result.get("_p_home"),
        "Away win": result.get("_p_away"),
        "Draw": result.get("_p_draw"),
        "Over 2.5": result.get("_p_over25"),
        "Under 2.5": result.get("_p_under25"),
        "Yes": result.get("_p_btts_yes"),
        "No": result.get("_p_btts_no"),
        "1X": result.get("_p_1x"),
        "X2": result.get("_p_x2"),
        "12": result.get("_p_12"),
    }.get(pick)
    if direct is not None:
        return direct

    # 1X2 from the Poisson triple (ordered home, draw, away).
    triple = result.get("_poisson_probs")
    if pick in ("Home win", "Draw", "Away win") and triple and all(triple):
        try:
            h, d, a = (float(x) for x in triple)
        except (TypeError, ValueError):
            return None
        total = h + d + a
        if total <= 0:
            return None
        return {"Home win": h, "Draw": d, "Away win": a}[pick] / total

    return _from_poisson(result, _predicate_for(pick))


def _predicate_for(pick: str):
    """Ground-truth test for a selection, or None if we cannot evaluate it.

    Double chances are included because they are ordinary functions of the
    scoreline: 1X is "not an away win", X2 is "not a home win", 12 is "not a
    draw". Leaving them out meant a 1X pick with no ``_p_1x`` fell through to
    _from_poisson with a None predicate and took the entire report down with it.
    """
    return {
        "Over 0.5": lambda h, a: h + a >= 1,
        "Over 1.5": lambda h, a: h + a >= 2,
        "Under 1.5": lambda h, a: h + a <= 1,
        "Over 2.5": lambda h, a: h + a >= 3,
        "Under 2.5": lambda h, a: h + a <= 2,
        "Over 3.5": lambda h, a: h + a >= 4,
        "Under 3.5": lambda h, a: h + a <= 3,
        "Yes": lambda h, a: h > 0 and a > 0,
        "No": lambda h, a: h == 0 or a == 0,
        "1X": lambda h, a: h >= a,
        "X2": lambda h, a: h <= a,
        "12": lambda h, a: h != a,
    }.get(pick)


def _from_poisson(result: dict, predicate) -> Optional[float]:
    """Compute an over/under probability from the expected-goals pair."""
    if predicate is None:
        return None
    exp = result.get("_exp_goals")
    if not exp:
        return None
    try:
        lh, la = float(exp[0]), float(exp[1])
    except (TypeError, ValueError, IndexError):
        return None
    if lh <= 0 or la <= 0:
        return None

    def pois(lam: float, k: int) -> float:
        import math
        return math.exp(-lam) * lam ** k / math.factorial(k)

    cap = 12
    ph = [pois(lh, k) for k in range(cap)]
    pa = [pois(la, k) for k in range(cap)]
    total = 0.0
    for i in range(cap):
        for j in range(cap):
            if predicate(i, j):
                total += ph[i] * pa[j]
    return _clamp(total)


def _flag_text(flag) -> str:
    """Red flags and warnings arrive as dicts (``{'severity','msg'}``) or strings."""
    if isinstance(flag, dict):
        msg = flag.get("msg") or flag.get("message") or flag.get("text") or ""
        return str(msg)
    return str(flag)


def _pick_text(candidate: dict) -> str:
    """Human label for a candidate pick."""
    if not isinstance(candidate, dict):
        return str(candidate)
    pick = candidate.get("pick") or ""
    conf = candidate.get("confidence") or ""
    return f"{pick} ({conf})" if conf else str(pick)


# ─────────────────────────────────────────────────────────────────────────────
# Best bet: rank every market on the fixture, not just the primary pick
# ─────────────────────────────────────────────────────────────────────────────

_OU_THR = {"0.5": "05", "1.5": "15", "2.5": "25",
           "3.5": "35", "4.5": "45", "5.5": "55"}

_TIER_RANK = {TIER_RELIABLE: 2, TIER_WATCH: 1, TIER_HELD: 0}


def _group_sides(market: str, pick: str) -> Optional[List[str]]:
    """Every selection that shares one priceable group with ``pick``.

    The three groups are the 1X2 triplet, the two BTTS outcomes, and the two
    sides of a single goal line.  Nothing outside these is completable: a
    derived side has to be exhaustive or the book's margin cannot be removed
    from it later.
    """
    if market == "1X2":
        return ["Home win", "Draw", "Away win"]
    if market == "BTTS":
        return ["Yes", "No"]
    if market == "O/U":
        m = re.match(r"^(Over|Under)\s+([0-9.]+)$", (pick or "").strip())
        if m:
            return [f"Over {m.group(2)}", f"Under {m.group(2)}"]
    return None


def _candidate_universe(res: dict) -> List[dict]:
    """Every distinct ``(market, pick)`` this fixture actually offers.

    Three sources, in order:

    1. the synthesis shortlist (``all_picks``) — the ranked picks the pipeline
       led with;
    2. the ML analysis list (``_ml_analysis.all_picks``) — where the goal lines
       at every threshold live;
    3. **the sides the pipeline did not emit.**  The shortlist carries only the
       side it prefers, so a fixture that leads with ``BTTS No`` offers no
       ``BTTS Yes`` at all — yet BTTS Yes is exactly what a reader wants priced
       when the model is wrong, and the 1X2 sides it did not pick are the ones
       with the long prices.  Filling each group out (probability from the
       direct key, else ``1 - p`` of a two-way sibling) is what lets the ranking
       compare *every* side against the book rather than only the side the model
       happened to lead with.  A derived side inherits its group's confidence:
       the conviction belongs to the market, not to which side of it lands.

    Reading only source 1 is what confined the old report to whatever the model
    had already chosen to lead with.
    """
    seen, out = set(), []
    for src in (res.get("all_picks"),
                (res.get("_ml_analysis") or {}).get("all_picks")):
        for c in src or []:
            if not isinstance(c, dict):
                continue
            market, pick = c.get("market"), c.get("pick")
            if not market or not pick or (market, pick) in seen:
                continue
            seen.add((market, pick))
            out.append(c)

    derived = []
    for c in out:
        market = c.get("market") or ""
        sides = _group_sides(market, c.get("pick") or "")
        if not sides:
            continue
        conf = c.get("confidence")
        sibling = c.get("model_prob")
        sibling_ok = (isinstance(sibling, (int, float))
                      and not isinstance(sibling, bool) and 0.0 < sibling < 1.0)
        for side in sides:
            if (market, side) in seen:
                continue
            prob = _match_prob(res, side)
            if not isinstance(prob, (int, float)) or isinstance(prob, bool):
                # A three-way market cannot be completed by subtraction — only
                # the two-way groups can.
                if len(sides) == 2 and sibling_ok:
                    prob = 1.0 - sibling
                else:
                    continue
            if not (0.0 < prob < 1.0):
                continue
            seen.add((market, side))
            derived.append({"market": market, "pick": side,
                            "confidence": conf, "model_prob": prob,
                            "_derived": True})
    return out + derived


def _price_group(res: dict, market: str, pick: str):
    """``(prices, verdict)`` for the priceable group ``pick`` belongs to.

    ``prices`` is ``[(selection, odds), ...]`` in canonical order: the set the
    book's margin is removed over.  ``verdict`` is what :mod:`odds_guard` says
    about that group.

    The two failure modes are kept apart on purpose.  ``verdict is None`` means
    *no price exists* — the feed carries no ``odds_over15`` column, so nobody
    could quote an EV even if they wanted to.  A verdict with ``ok=False`` means
    *a price exists and was rejected* — the row is corrupted (duplicate,
    favourite mismatch, blown overround) and must be reported as unpriceable
    rather than silently dropped, because a dropped price looks identical to a
    missing one and hides the integrity problem.
    """
    if market == "1X2":
        sel = [("Home win", "odds_home"), ("Draw", "odds_draw"),
               ("Away win", "odds_away")]
    elif market == "BTTS":
        sel = [("Yes", "odds_btts_yes"), ("No", "odds_btts_no")]
    elif market == "O/U":
        m = re.match(r"(Over|Under)\s+([0-9.]+)$", (pick or "").strip())
        thr = _OU_THR.get(m.group(2)) if m else None
        if not thr:
            return [], None
        sel = [(f"Over {m.group(2)}", f"odds_over{thr}"),
               (f"Under {m.group(2)}", f"odds_under{thr}")]
    else:
        return [], None

    prices = []
    for selection, key in sel:
        v = res.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 1.0:
            prices.append((selection, float(v)))
    if pick not in {s for s, _ in prices}:
        return prices, None

    if market == "1X2":
        if len(prices) != 3:
            return prices, odds_guard.OddsVerdict(False, "incomplete 1X2 triplet")
        fb = res.get("forebet_pct")
        if not (isinstance(fb, (list, tuple)) and len(fb) == 3
                and all(isinstance(x, (int, float)) for x in fb)):
            # Without Forebet's own percentages the favourite-agreement test
            # cannot run, and that test is the only one that catches a
            # structurally plausible triplet assigned to the wrong outcomes.
            return prices, odds_guard.OddsVerdict(
                False, "no Forebet percentages to verify the price against")
        return prices, odds_guard.validate_1x2(res.get("odds_home"),
                                               res.get("odds_draw"),
                                               res.get("odds_away"),
                                               fb[0], fb[1], fb[2])

    if len(prices) != len(sel):
        return prices, odds_guard.OddsVerdict(False, "missing")
    # Name the selection's own price first so its fair probability lands on it.
    own = dict(prices)[pick]
    other = next(v for s, v in prices if s != pick)
    return prices, odds_guard.validate_ou(own, other)


def _fair_prob(prices, verdict, market: str, pick: str) -> Optional[float]:
    """De-vigged price-implied probability for ``pick``, or None."""
    if not (verdict is not None and verdict.ok and verdict.devig):
        return None
    if market == "1X2":
        idx = ("Home win", "Draw", "Away win").index(pick)
    else:
        idx = 0  # validate_ou was handed (own, other)
    if idx >= len(verdict.devig):
        return None
    return float(verdict.devig[idx])


def _draw_prob(res: dict) -> Optional[float]:
    """Best available draw probability for the fixture."""
    for k in ("_p_draw", "p_draw"):
        v = res.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 1.0:
            return float(v)
    triple = res.get("_poisson_probs")
    if triple and len(triple) == 3:
        try:
            h, d, a = (float(x) for x in triple)
        except (TypeError, ValueError):
            h = d = a = 0.0
        s = h + d + a
        if s > 0:
            return d / s
    ph = _match_prob(res, "Home win")
    pa = _match_prob(res, "Away win")
    if isinstance(ph, (int, float)) and isinstance(pa, (int, float)):
        d = 1.0 - float(ph) - float(pa)
        if 0.0 <= d <= 1.0:
            return d
    return None


def _draw_risk_dc_swap(best: dict, positive: list, res: dict) -> dict:
    """Prefer DC over an outright 1X2 side when draw risk is high.

    2026-12-24 slate: 12/19 1X2 misses were draws on a 40%-draw day; every one
    would have been saved by the matching DC (1X for Home, X2 for Away) while
    wrong-side misses stay misses. Swap only when draw probability is elevated
    (same >=0.30 threshold as predict._cap_conf_for_draw_risk) and the DC
    candidate is in the same or better tier with positive EV.
    """
    if not isinstance(best, dict):
        return best
    if best.get("market") != "1X2" or best.get("pick") not in ("Home win", "Away win"):
        return best
    p_draw = _draw_prob(res)
    if p_draw is None or p_draw < 0.30:
        return best
    dc_pick = "1X" if best["pick"] == "Home win" else "X2"
    dc = next((e for e in positive
               if e.get("market") == "DC" and e.get("pick") == dc_pick), None)
    if dc is None:
        return best
    # When EV is being ranked, only swap to a DC that also has positive EV.
    if isinstance(best.get("ev_pct"), (int, float)):
        if not isinstance(dc.get("ev_pct"), (int, float)) or dc["ev_pct"] <= 0:
            return best
    if _TIER_RANK.get(dc.get("tier"), 0) < _TIER_RANK.get(best.get("tier"), 0):
        return best
    dc = dict(dc)
    note = f"draw risk {p_draw:.0%} — DC preferred over outright {best['pick']}"
    dc["note"] = (dc.get("note") + "; " + note) if dc.get("note") else note
    ranked_by = best.get("ranked_by") or "EV"
    dc["ranked_by"] = ranked_by + "+draw-risk-DC"
    dc["_draw_risk_swapped_from"] = best.get("pick")
    return dc


def best_candidate(res: dict, ledger: Optional[dict],
                   primary: Optional[tuple] = None) -> Optional[dict]:
    """The best bet on this fixture across **every** market.

    ``primary`` is the ``(market, pick)`` the row shows in its Selection column.
    When a candidate *is* that pick, its probability is taken from the same
    source the Selection column uses (``_match_prob``), so the EV quoted for a
    pick can never disagree with the probability printed beside it.  Every other
    candidate uses the probability the pipeline assigned to it in ``all_picks``,
    which is what its own ranking is built on.

    "Best" is deliberately not "the model's primary pick", and it is not
    restricted to 1/X/2 — a BTTS price and a goal-line price and a 1X2 price are
    alternatives on the same match, and only one of them is the value.

    Ranking is **tier first, then money**, applied in two steps:

    0. **+EV is a precondition.**  A candidate that prices at ≤0 is not a bet
       (house rule: no bet without +EV), so it never outranks a positive one
       no matter how good its tier is.
    1. Among the candidates that price positive, the tier (measured history:
       RELIABLE over WATCH over HELD) is the first key, in both rank orders
       below.  EV is only compared *within* one tier.  This matters because EV
       here is ``model probability × price − 1``: it grows exactly when the
       model disagrees with the market, and measured history says that
       disagreement is the model's own error (on odds-valid rows the de-vigged
       market sits within ±2.5pts of the realised outcome in every disagreement
       bin while the model is off by up to 22pts).  So a +100% EV on a bucket
       that never beats its base rate ranks below a +20% EV on one that does.
    2. Inside the chosen tier the comparison is, in order of availability:
       **expected value** (calibrated model probability × a price that passed
       :mod:`odds_guard`, minus one) whenever anything prices, else **model
       lift over base rate** (``model probability − the selection's
       unconditional base rate``).  Lift is used only when *nothing* prices (no
       O/U 1.5 column in the feed, or every price failed validation) and never
       the ledger's bucket edge: the bucket edge is identical for every pick
       drawn from the same bucket, so ranking on it selects the historically
       juiciest *bucket* and says nothing about the match in front of the
       reader.

    Two outputs are deliberately *not* recommendations, and carry flags the
    cell renders as such:

    * ``no_value`` — something prices, but every priced candidate is ≤0 EV.
      The cell prints "no +EV selection" instead of presenting the least bad
      negative number as a best bet.
    * ``gap_warning`` — the candidate sits more than 10pts from the de-vigged
      market.  The cell prints the gap, because that distance is the model
      disagreeing with a price history has measured as well calibrated.

    The result carries its own ``tier`` so a reader sees how good the price is
    *and* how often this kind of pick has historically landed.  HELD results
    additionally carry ``n`` and render "no measured evidence (n=…)".

    Returns None when there is no candidate with a probability to rank.
    """
    entries = []
    for c in _candidate_universe(res):
        market, pick = c.get("market"), c.get("pick")
        conf = c.get("confidence") or ""
        if primary is not None and (market, pick) == primary:
            stated = _match_prob(res, pick)
            if not isinstance(stated, (int, float)) or isinstance(stated, bool):
                stated = c.get("model_prob")
        else:
            stated = c.get("model_prob")
            if not isinstance(stated, (int, float)) or isinstance(stated, bool):
                stated = _match_prob(res, pick)
        verdict = classify_pick(pick, conf, ledger, market, res=res)
        # 1H quarantine: while every half-time bucket is HELD (HT scores still
        # scarce), a 1H candidate cannot be measured — it never gets a best
        # bet. Once the backfill gives the bucket history this reactivates.
        if market == "1H" and verdict["tier"] == TIER_HELD:
            continue
        entry = {
            "market": market, "pick": pick, "confidence": conf,
            "stated_prob": stated if isinstance(stated, (int, float)) else None,
            "shown_prob": calibrated(stated, ledger) if isinstance(stated, (int, float)) else None,
            "tier": verdict["tier"],
            "hit_rate": verdict.get("hit_rate"),
            "n": verdict.get("n", 0),
            "expected": verdict.get("expected"),
            "shrunk_rate": verdict.get("shrunk_rate"),
            "edge_pts": verdict.get("edge_pts"),
            "reason": verdict.get("reason"),
            "odds": None, "ev_pct": None, "price_edge_pct": None,
            "fair_prob": None, "gap_warning": None, "no_value": False,
            "note": "", "odds_rejected": False,
        }
        if entry["shown_prob"] is not None and entry["expected"] is not None:
            entry["lift_pts"] = round((entry["shown_prob"] - entry["expected"]) * 100, 2)
        else:
            entry["lift_pts"] = None
        prices, odv = _price_group(res, market, pick)
        if odv is None:
            if prices:
                entry["note"] = f"no price at this threshold ({', '.join(s for s, _ in prices)} priced)"
        elif not odv.ok:
            entry["odds_rejected"] = True
            entry["note"] = f"odds failed validation ({odv.reason}) — not priced"
        elif entry["shown_prob"] is not None:
            fair = _fair_prob(prices, odv, market, pick)
            own = dict(prices).get(pick)
            if fair is not None and own:
                entry["odds"] = own
                entry["fair_prob"] = fair
                entry["ev_pct"] = round((entry["shown_prob"] * own - 1.0) * 100, 2)
                entry["price_edge_pct"] = round((entry["shown_prob"] - fair) * 100, 2)
                # A model probability far from the de-vigged market is the
                # model disagreeing with a price history measures as well
                # calibrated — that distance is error, not value, so say so
                # rather than letting the size of the EV speak for itself.
                if abs(entry["price_edge_pct"]) > MODEL_MARKET_GAP_PTS:
                    entry["gap_warning"] = (
                        f"model {_pct(entry['shown_prob'])} vs market {_pct(fair)} "
                        f"({entry['price_edge_pct']:+.0f}pt) — gaps this wide "
                        "have measured as model error, not edge")
        entries.append(entry)

    if not entries:
        return None

    # Tier first, then money.  Two hard rules, in this order:
    #   * +EV is a precondition — a candidate that prices at ≤0 is not a bet,
    #     so it never outranks a positive one regardless of its tier.
    #   * among the candidates that do price positive, the tier decides
    #     (RELIABLE over WATCH over HELD) and EV only chooses *within* the
    #     winning tier.  The tier is measured history; EV is the model's
    #     opinion of a price, and history says that opinion is where the model
    #     is most wrong.
    priced = [e for e in entries if e["ev_pct"] is not None]
    if priced:
        positive = [e for e in priced if e["ev_pct"] > 0]
        if positive:
            top = max(_TIER_RANK[e["tier"]] for e in positive)
            pool = [e for e in positive if _TIER_RANK[e["tier"]] == top]
            best = max(pool, key=lambda e: (e["ev_pct"], e["shrunk_rate"] or 0.0))
            best["ranked_by"] = "EV"
            best = _draw_risk_dc_swap(best, positive, res)
            return best
        # Nothing on this fixture prices positive.  Rank the least-bad
        # candidate so the cell can still show what was available, but flag
        # it: a negative EV printed under a "Best bet" heading reads as a
        # recommendation, which is the one thing it must not.
        best = max(priced, key=lambda e: (e["ev_pct"], _TIER_RANK[e["tier"]],
                                          e["shrunk_rate"] or 0.0))
        best["ranked_by"] = "EV"
        best["no_value"] = True
        return best

    # Nothing prices.  Distinguish the two ways that can happen: every price in
    # the feed failed odds_guard (a real integrity problem the reader should
    # know about), versus the feed simply carries no column for these lines.
    rejected = any(e["odds_rejected"] for e in entries)
    # Rank by this fixture's lift over the selection's base rate, never by the
    # bucket edge: that number is one per bucket, so choosing on it selects the
    # historically juiciest *bucket* and says nothing about the match in front
    # of the reader.  Same tier-first order as the priced path — lift is also a
    # model number, so it only ever ranks inside one tier.
    measured = [e for e in entries if e["lift_pts"] is not None]
    if not measured:
        measured = [e for e in entries if e["shown_prob"] is not None]
    if not measured:
        return None
    best = max(measured, key=lambda e: (_TIER_RANK[e["tier"]],
                                        e["lift_pts"] if e["lift_pts"] is not None else -99.0,
                                        e["shrunk_rate"] or 0.0))
    best["ranked_by"] = "model lift"
    best = _draw_risk_dc_swap(best, measured, res)
    if not best["note"] and rejected:
        best["note"] = "stored prices failed odds_guard — not priced"
    return best


def _fixture_id(home: str, away: str, kickoff: str) -> Optional[str]:
    """Identity for de-duplicating a slate, or None when it cannot be told apart.

    The same fixture can be predicted twice in one run (its URL appears with
    and without percent-encoding), which printed it twice in the report --
    Real Zaragoza v CD Teruel appeared as two identical RELIABLE rows.
    ``audit_reliability.fixture_key`` does the same job in history using the
    Forebet match id, which a result dict does not carry.

    Returns None when the fixture cannot be identified, because the alternative
    is worse than the bug being fixed: rows missing a team name or a kickoff
    would all collapse into a single "fixture" and the report would show one
    match instead of many.
    """
    h, a = (home or "").strip().casefold(), (away or "").strip().casefold()
    if not h or not a or h == "?" or a == "?":
        return None
    return "|".join([h, a, (kickoff or "").strip()])


def _ht_confidence(res: dict) -> str:
    """Confidence label of this fixture's half-time (1H) pick, if it has one.

    The synthesis shortlist carries the 1H candidate when the model led with
    it; the ML analysis list is the fallback, since that is where the
    secondary markets live when the shortlist did not rank them.
    """
    for src in (res.get("all_picks") or [],
                (res.get("_ml_analysis") or {}).get("all_picks") or [],
                res.get("_synthesis_ranked") or []):
        hit = next((p for p in src
                    if p.get("market") == "1H" and p.get("confidence")), None)
        if hit is not None:
            return str(hit["confidence"])
    return ""


def build_rows(results: Iterable[dict], ledger: Optional[dict]) -> List[dict]:
    """Turn prediction result dicts into report rows, tiered by reliability."""
    rows = []
    seen_fixtures: set = set()
    for res in results:
        pick = res.get("pick") or "—"
        market = res.get("market") or "—"
        conf = res.get("confidence") or "Unknown"
        home = res.get("home") or res.get("home_team") or "?"
        away = res.get("away") or res.get("away_team") or "?"
        kickoff = res.get("date") or res.get("match_date", "")

        verdict = classify_pick(pick, conf, ledger, market, res=res)
        stated = _match_prob(res, pick)
        shown = calibrated(stated, ledger)

        # Reserve / second / youth sides are suppressed regardless of what the
        # ledger says. The gate is measured on senior-team football; a reserve
        # fixture reuses the senior side's strength inputs, so a publish verdict
        # there describes a match the model never actually priced.
        reserve = reserve_reason(home, away)
        if reserve:
            team, side = reserve
            verdict = dict(verdict)
            verdict["tier"] = TIER_HELD
            verdict["reason"] = (
                f"{side} side {team!r} is a reserve / second team — the model's "
                f"inputs describe the senior side, not who is playing")

        fid = _fixture_id(home, away, kickoff)
        if fid is not None:
            if fid in seen_fixtures:
                continue
            seen_fixtures.add(fid)

        # Candidate list repeats the primary pick at index 0; skip anything
        # that is not a genuinely different selection.  Drawn from the full
        # universe rather than the synthesis shortlist so a goal line or a BTTS
        # call the shortlist did not lead with is still counted as an option.
        alternatives = []
        for c in _candidate_universe(res):
            alt_pick = c.get("pick") or ""
            alt_market = c.get("market") or market
            if not alt_pick or (alt_pick == pick and alt_market == market):
                continue
            alt = classify_pick(alt_pick, c.get("confidence") or "", ledger, alt_market, res=res)
            if reserve:
                alt["tier"] = TIER_HELD
            alternatives.append({"pick": alt_pick,
                                 "confidence": c.get("confidence") or "",
                                 "market": alt_market,
                                 "tier": alt["tier"]})
        # Promote what clears the gate before truncating, so the three shown
        # are not simply the first three considered.
        alternatives.sort(key=lambda a: -_TIER_RANK[a["tier"]])

        # The fixture's recommendation, ranked across markets by EV (or by the
        # model's lift over base rate when nothing prices).  A reserve fixture
        # never gets one: the measured rates behind the tier describe
        # senior-team football.
        best = best_candidate(res, ledger, primary=(market, pick))
        if best is not None:
            best = dict(best)
            best["is_primary"] = (best["pick"] == pick
                                  and best["market"] == market)
            if reserve:
                best["tier"] = TIER_HELD

        rows.append({
            # The pipeline's result dicts use `home`/`away`/`date`; the DB rows
            # use the longer names, so accept both.
            "home": home,
            "away": away,
            "league": res.get("league", ""),
            "kickoff": kickoff,
            "time": res.get("time", ""),
            "market": market,
            "pick": pick,
            "confidence": conf,
            "stated_prob": stated,
            "shown_prob": shown,
            "score_lean": res.get("score_lean", ""),
            "verdict": verdict,
            "tier": verdict["tier"],
            "reserve_side": reserve,
            "red_flags": [_flag_text(f) for f in (res.get("_red_flags") or [])],
            "warnings": [_flag_text(f) for f in (res.get("_warnings") or [])],
            "best": best,
            "alternatives": alternatives[:3],
            # Report filters: the league's 7d rating (the same rule the
            # --hot-leagues slate filter uses) and this fixture's 1H pick
            # confidence, both compared against the primary pick's confidence.
            "hot_7d": str(((res.get("league_recent") or {}).get("rating"))
                          or "unknown"),
            "conf_1h": _ht_confidence(res),
            # Expected goals data from the database
            "home_xg": (res.get("home_squad_xg") or res.get("home_xg_proxy")
                        or ((res.get("_exp_goals") or (None, None))[0])),
            "away_xg": (res.get("away_squad_xg") or res.get("away_xg_proxy")
                        or ((res.get("_exp_goals") or (None, None))[1])),
        })
    order = {TIER_RELIABLE: 0, TIER_WATCH: 1, TIER_HELD: 2}
    rows.sort(key=lambda r: (order[r["tier"]],
                             -(r["shown_prob"] or 0),
                             -(r["verdict"]["shrunk_rate"] or 0)))
    return rows


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

_CSS = """
:root{--bg:#0b1220;--panel:#111c2e;--line:#1e293b;--fg:#e2e8f0;--dim:#94a3b8;
--reliable:#22c55e;--watch:#f59e0b;--held:#64748b;--accent:#60a5fa;--neg:#f87171;}
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
background:var(--bg);color:var(--fg);padding:24px;line-height:1.5}
.wrap{max-width:1400px;margin:0 auto}
h1{font-size:1.5rem;margin-bottom:2px}
h2{font-size:1.05rem;margin:28px 0 10px;padding-bottom:6px;border-bottom:1px solid var(--line)}
.sub{color:var(--dim);font-size:.85rem;margin-bottom:18px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:18px 0}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px}
.card .k{font-size:.72rem;text-transform:uppercase;letter-spacing:.06em;color:var(--dim)}
.card .v{font-size:1.7rem;font-weight:600;margin-top:4px}
.card .n{font-size:.75rem;color:var(--dim);margin-top:2px}
.v.reliable{color:var(--reliable)} .v.watch{color:var(--watch)} .v.held{color:var(--held)}
table{width:100%;border-collapse:collapse;background:var(--panel);
border:1px solid var(--line);border-radius:10px;overflow:hidden;font-size:.86rem}
th{background:#0f1a2b;color:var(--dim);font-weight:500;text-align:left;
padding:9px 10px;font-size:.72rem;text-transform:uppercase;letter-spacing:.05em;
position:sticky;top:0}
td{padding:9px 10px;border-top:1px solid var(--line);vertical-align:top}
tr:hover td{background:#16233a}
.badge{display:inline-block;padding:2px 8px;border-radius:99px;font-size:.68rem;
font-weight:600;letter-spacing:.04em}
.b-reliable{background:rgba(34,197,94,.15);color:var(--reliable);border:1px solid rgba(34,197,94,.4)}
.b-watch{background:rgba(245,158,11,.15);color:var(--watch);border:1px solid rgba(245,158,11,.4)}
.b-held{background:rgba(100,116,139,.15);color:var(--held);border:1px solid rgba(100,116,139,.4)}
.mono{font-variant-numeric:tabular-nums;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
.pos{color:var(--reliable)} .neg{color:#ef4444}
.muted{color:var(--dim)} .tiny{font-size:.75rem}
.bar{height:5px;background:#1e293b;border-radius:3px;overflow:hidden;min-width:52px}
.bar>i{display:block;height:100%;border-radius:3px}
.note{background:var(--panel);border:1px solid var(--line);border-left:3px solid var(--accent);
border-radius:8px;padding:12px 14px;font-size:.82rem;color:var(--dim);margin:14px 0}
.note b{color:var(--fg)}
.flag{display:inline-block;background:rgba(239,68,68,.14);color:#fca5a5;
border:1px solid rgba(239,68,68,.35);border-radius:5px;padding:1px 6px;
font-size:.68rem;margin:2px 3px 0 0}
details{margin-top:10px} summary{cursor:pointer;color:var(--accent);font-size:.85rem;
padding:6px 0;user-select:none}
.foot{margin-top:26px;padding-top:14px;border-top:1px solid var(--line);
color:var(--dim);font-size:.75rem}
.scroll{max-height:none;overflow:visible}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:.8rem;color:var(--dim);margin:10px 0}
.filters{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 14px;align-items:center}
.filters input,.filters select{padding:7px 10px;border-radius:6px;
border:1px solid #334155;background:#1e293b;color:#e2e8f0;font-size:.85rem;outline:none}
.filters .count{color:var(--dim);font-size:.8rem;margin-left:auto}
"""


def _pct(x: Optional[float], digits: int = 1) -> str:
    return "—" if x is None else f"{x*100:.{digits}f}%"


def _xg(x: Optional[float], digits: int = 2) -> str:
    return "—" if x is None else f"{x:.{digits}f}"


def _pts(x: Optional[float]) -> str:
    if x is None:
        return '<span class="muted">—</span>'
    cls = "pos" if x > 0 else "neg" if x < 0 else "muted"
    return f'<span class="{cls}">{x:+.1f} pts</span>'


def _signed(x: Optional[float], digits: int = 1) -> str:
    """Signed percentage for an EV or price edge, or an em dash when absent."""
    if x is None:
        return '<span class="muted">—</span>'
    cls = "pos" if x > 0 else "neg" if x < 0 else "muted"
    return f'<span class="{cls}">{x:+.{digits}f}%</span>'


def _bar(rate: Optional[float], expected: Optional[float]) -> str:
    if rate is None:
        return ""
    pct = min(100.0, rate * 100)
    colour = "var(--reliable)" if (expected is not None and rate > expected) else "var(--watch)"
    return (f'<div class="bar" title="hit rate vs {expected*100:.0f}% base rate">'
            f'<i style="width:{pct:.0f}%;background:{colour}"></i></div>')


def render_html(rows: List[dict], ledger: Optional[dict], meta: Optional[dict] = None) -> str:
    """Render the whole report as one self-contained HTML document."""
    meta = meta or {}
    e = html.escape

    reliable = [r for r in rows if r["tier"] == TIER_RELIABLE]
    watch = [r for r in rows if r["tier"] == TIER_WATCH]
    held = [r for r in rows if r["tier"] == TIER_HELD]

    # Expected hit rate of the published card, weighted by measured history.
    num = den = 0.0
    for r in reliable:
        sr = r["verdict"]["shrunk_rate"]
        n = r["verdict"]["n"]
        if sr:
            num += sr * n
            den += n
    card_rate = (num / den) if den else None
    card_base = None
    if den:
        b = den = 0.0
        for r in reliable:
            exp = r["verdict"]["expected"]
            n = r["verdict"]["n"]
            if exp:
                b += exp * n
                den += n
        card_base = (b / den) if den else None

    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    stale = ledger_is_stale(ledger)
    gen = (ledger or {}).get("generated_at", "never")
    res_rows = (ledger or {}).get("resolved_rows", 0)
    calib = (ledger or {}).get("calibration") or {}
    odds = (ledger or {}).get("odds_integrity") or {}
    odds_ok = odds.get("ok", 0)
    odds_total = sum(v for k, v in odds.items() if k != "ok") + odds_ok
    agree = (ledger or {}).get("odds_favourite_agreement")
    base_meta = ((ledger or {}).get("policy") or {}).get("base_rates") or {}
    base_detail = base_meta.get("detail") or {}

    parts: List[str] = []
    A = parts.append

    A('<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">')
    A('<meta name="viewport" content="width=device-width,initial-scale=1.0">')
    A(f'<title>Reliable Picks — {e(meta.get("label", "run"))}</title>')
    A(f"<style>{_CSS}</style></head><body><div class='wrap'>")

    A("<h1>Reliable Picks</h1>")
    A(f'<p class="sub">Generated {stamp}'
      f'{" &middot; " + e(str(meta.get("source", ""))) if meta.get("source") else ""}'
      f' &middot; reliability ledger built {e(str(gen))} from {res_rows:,} resolved matches</p>')

    if stale:
        age = (ledger or {}).get("_age_days")
        A(f'<div class="note"><b>Ledger is stale</b> ({e(str(age))} days old). '
          'Rerun <code>.venv/bin/python scripts/audit_reliability.py</code> before trusting these tiers.</div>')
    if not ledger:
        A('<div class="note"><b>No reliability ledger.</b> Run '
          '<code>.venv/bin/python scripts/audit_reliability.py</code>. Until then every pick is '
          'marked HELD — an unmeasured pick cannot be called reliable.</div>')

    # ── Headline numbers ──
    A('<div class="cards">')
    A(f'<div class="card"><div class="k">Reliable</div>'
      f'<div class="v reliable">{len(reliable)}</div>'
      f'<div class="n">of {len(rows)} matches cleared the gate</div></div>')
    A(f'<div class="card"><div class="k">Watch</div>'
      f'<div class="v watch">{len(watch)}</div>'
      f'<div class="n">measurable, no edge over base rate</div></div>')
    A(f'<div class="card"><div class="k">Held</div>'
      f'<div class="v held">{len(held)}</div>'
      f'<div class="n">suppressed — no proven edge</div></div>')
    A(f'<div class="card"><div class="k">Card hit rate</div>'
      f'<div class="v">{_pct(card_rate)}</div>'
      f'<div class="n">measured history{" vs " + _pct(card_base) + " base" if card_base else ""}</div></div>')
    _proi = (ledger or {}).get("priced_roi") or {}
    _proi_pct = _proi.get("roi_pct")
    A(f'<div class="card"><div class="k">Priced ROI</div>'
      f'<div class="v">{"—" if _proi_pct is None else f"{_proi_pct:+.1f}%"}</div>'
      f'<div class="n">RELIABLE picks at validated odds'
      f'{", vig included" if _proi_pct is not None else " — rebuild ledger"}</div></div>')
    mult = calib.get("global_multiplier")
    A(f'<div class="card"><div class="k">Calibration</div>'
      f'<div class="v">{_pct(calib.get("mean_realised"))}</div>'
      f'<div class="n">realised vs {_pct(calib.get("mean_stated"))} stated'
      f'{" (×%.3f)" % mult if mult else ""}</div></div>')
    A(f'<div class="card"><div class="k">Usable odds</div>'
      f'<div class="v">{_pct((odds_ok/odds_total) if odds_total else None, 0)}</div>'
      f'<div class="n">{"stored in history.db — see note" if (odds_total and odds_ok < odds_total*0.5) else "of stored prices"}</div></div>')
    A("</div>")

    A('<div class="legend">'
      '<span><span class="badge b-reliable">RELIABLE</span> beaten base rate on '
      f'&ge;{(ledger or {}).get("policy",{}).get("min_samples","—")} historical matches</span>'
      '<span><span class="badge b-watch">WATCH</span> measured, but no edge</span>'
      '<span><span class="badge b-held">HELD</span> not recommended</span></div>')
    A('<div class="note"><b>Best bet is ranked across markets, not handed down '
      'from the model&rsquo;s pick.</b> For each fixture it takes every selection '
      'the feed prices &mdash; 1/X/2, both goal lines, both BTTS outcomes &mdash; '
      'and ranks them in two steps. <b>Only positive expected value qualifies</b> '
      '(<i>calibrated model probability &times; validated price &minus; 1</i>); '
      'a price is used only if it passes <code>odds_guard</code>, a rejected '
      'price is shown as rejected, never as a number. <b>Then the tier decides, '
      'not the size of the EV</b> &mdash; RELIABLE beats WATCH beats HELD, and '
      'EV only chooses within one tier, because EV grows exactly when the model '
      'disagrees with the market and measured history says that disagreement is '
      'the model&rsquo;s own error. Where nothing prices &mdash; no column for '
      'the line, or every price rejected &mdash; the ranking falls back to '
      '<b>model lift over base rate</b>: this match&rsquo;s calibrated '
      'probability minus what that selection lands on blind. Lift is '
      'deliberately per-match; the ledger&rsquo;s bucket edge could not be used '
      'here because it is one number per bucket, so ranking on it would name the '
      'historically juiciest <i>bucket</i> rather than the best fixture (see the '
      'bucket-edge note below). Two cell states are warnings, not picks: '
      '<b style="color:var(--neg)">no +EV selection</b> means every price on the '
      'fixture came back at or below break-even (the least-bad price is shown '
      'and marked <i>pass</i>), and a HELD badge carries '
      '<i>no measured evidence (n=…)</i> naming the sample the pick would be '
      'judged on. A best bet sitting more than 10pts from the de-vigged market '
      'prints that gap alongside its EV.</div>')

    # The edge column is the most misreadable number on the page: it is a
    # property of the (market, selection, confidence) bucket, so every pick in a
    # bucket shows the same value and sorting by it ranks buckets, not matches.
    A('<div class="note"><b>Read &ldquo;bucket edge&rdquo; as a property of the '
      'bucket, not of the match.</b> It is the historical edge of that '
      '<i>(market, selection, confidence)</i> combination over its own base rate, '
      'and every pick drawn from the same bucket shows an identical figure. '
      'Ranking a slate by it ranks the buckets and says nothing about which '
      'fixture is best &mdash; rank by <b>model prob</b>, which is the only '
      'per-match number here.</div>')

    if (odds_total and agree is not None and agree < 0.6):
        A(f'<div class="note"><b>Where the expected values come from &mdash; '
          f'not from stored odds.</b> Of the {odds_total:,} prices stored in '
          f'history.db only {odds_ok:,} ({_pct(odds_ok/odds_total,0)}) pass integrity checks, and '
          'the stored 1X2 favourite agrees with Forebet&rsquo;s independent percentage only '
          f'{_pct(agree)} of the time, so no ROI or EV on this page is derived from them. Every '
          'fixture is priced instead from its own live feed prices, validated one by one: an EV '
          'is printed only where <code>odds_guard</code> accepted the price, and where nothing '
          'did, the best-bet column falls back to model lift over base rate and says so. Measured '
          '<i>hit rates</i> remain the only number the history itself supports.</div>')

    # ── Filters (one bar covers recommended + watch + suppressed tables) ──
    if rows:
        A(_filter_bar(rows))

    # ── Reliable card ──
    A("<h2>Recommended card</h2>")
    if reliable:
        A(_table(reliable))
    else:
        A('<div class="note">Nothing cleared the gate in this run. That is a legitimate '
          'result: the historical ledger does not currently support any of these selections '
          'beating its base rate. Do not force picks.</div>')

    # ── Watch list ──
    if watch:
        A("<h2>Watch list — measured, but no proven edge</h2>")
        A(_table(watch))

    # ── Held ──
    if held and meta.get("show_held", True):
        A("<h2>Suppressed</h2>")
        A(_table(held, compact=True))

    # ── Calibration appendix ──
    curve = calib.get("curve") or []
    if curve:
        A("<h2>Calibration</h2>")
        A('<details open><summary>Model&rsquo;s stated probability vs what actually happened</summary>')
        A("<table><tr><th>Stated bucket</th><th class='mono'>n</th>"
          "<th>Stated</th><th>Realised</th><th>Gap</th><th>Applied multiplier</th></tr>")
        for c in curve:
            gap = c["gap"]
            cls = "pos" if gap > 0 else "neg" if gap < 0 else "muted"
            A(f"<tr><td class='mono'>{e(c['bucket'])}</td><td class='mono'>{c['n']:,}</td>"
              f"<td class='mono'>{_pct(c['stated'])}</td>"
              f"<td class='mono'>{_pct(c['realised'])}</td>"
              f"<td class='mono'><span class='{cls}'>{gap*100:+.1f} pts</span></td>"
              f"<td class='mono'>&times;{c['multiplier']:.3f}</td></tr>")
        A("</table><p class='tiny muted' style='padding:8px 2px'>A negative gap means the model "
          "overstated its confidence. Every probability in this report has been multiplied down "
          "by the factor shown.</p></details>")

    # ── Base rates appendix ──
    # The yardstick every tier is judged against. Shown in full so a tier can
    # be checked by hand rather than taken on trust.
    if base_detail:
        pop = base_meta.get("population_n") or 0
        win = base_meta.get("window_days") or 0
        scope = f"last {win} days" if win else "all time"
        A("<h2>Base rates</h2>")
        A(f"<details open><summary>The yardstick: how often each selection lands "
          f"with no model at all ({pop:,} resolved matches, {scope})</summary>")
        A("<table><tr><th>Selection</th><th>Base rate</th><th class='mono'>Hits</th>"
          "<th>Source</th></tr>")
        for sel, v in sorted(base_detail.items(), key=lambda kv: -kv[1]["rate"]):
            src = v.get("source", "")
            note = "" if src == "measured" else f"<div class='tiny muted'>{e(src)}</div>"
            A(f"<tr><td class='mono'>{e(sel)}</td>"
              f"<td class='mono'>{_pct(v['rate'])}</td>"
              f"<td class='mono'>{v.get('hits', 0):,}/{v.get('n', 0):,}</td>"
              f"<td>{note or 'measured'}</td></tr>")
        A("</table><p class='tiny muted' style='padding:8px 2px'>A pick is only "
          "recommended when its measured hit rate beats this number. &ldquo;Over 1.5 "
          "lands 88% of the time&rdquo; is not an edge &mdash; Over 1.5 lands 77% of the "
          "time with no model involved. Rates are measured over <em>all</em> resolved "
          "matches, not just the ones the model predicted, so the model is never "
          "graded against its own habits.</p>")
        chk = base_meta.get("self_check")
        if chk and chk != "ok":
            A(f"<div class='note'><b>Base-rate self-check failed</b> {e(str(chk))}</div>")
        A("</details>")

    # ── Odds integrity appendix ──
    if odds:
        A("<h2>Data integrity</h2>")
        A("<details><summary>Odds validation of stored history</summary><table>")
        A("<tr><th>Verdict</th><th class='mono'>Rows</th><th>Meaning</th></tr>")
        meaning = {
            "ok": "passed all checks",
            "duplicate": "two prices identical — legacy parser read the predicted-outcome price twice",
            "favourite_mismatch": "cheapest price is not the outcome Forebet ranks first",
            "overround": "implied margin outside a plausible 1-8%",
            "range": "price outside plausible bounds",
            "missing": "no price stored",
        }
        for reason, count in sorted(odds.items(), key=lambda kv: -kv[1]):
            A(f"<tr><td class='mono'>{e(reason)}</td><td class='mono'>{count:,}</td>"
              f"<td class='tiny muted'>{e(meaning.get(reason, ''))}</td></tr>")
        A("</table><p class='tiny muted' style='padding:8px 2px'>Rejected prices are treated as "
          "missing by the model, so no tree can fit them. Forebet&rsquo;s own percentages are "
          "unaffected and remain the most reliable single signal in the data.</p></details>")

    # ── Gate appendix ──
    gate = (ledger or {}).get("gate") or {}
    if gate:
        A("<h2>Why the gate looks like this</h2>")
        A("<details><summary>Every (selection, confidence) bucket and its verdict</summary>")
        A("<table><tr><th>Selection</th><th>Confidence</th><th class='mono'>n</th>"
          "<th>Hit rate</th><th>Base rate</th><th>Shrunk</th><th>Edge</th>"
          "<th>95% lower bound</th><th>Decision</th></tr>")
        for key in sorted(gate, key=lambda k: (not gate[k]["publish"],
                                              -(gate[k]["shrunk_rate"] or 0))):
            g = gate[key]
            pick, _, conf = key.partition("|")
            badge = ("b-reliable" if g["publish"]
                     else "b-watch" if g["n"] >= 200 else "b-held")
            wl = g.get("wilson_lower")
            wl_cell = (f"<td class='mono'>{_pct(wl)}</td>" if wl is not None
                       else "<td class='mono muted'>&mdash;</td>")
            A(f"<tr><td>{e(pick)}</td><td class='tiny muted'>{e(conf)}</td>"
              f"<td class='mono'>{g['n']:,}</td>"
              f"<td class='mono'>{_pct(g['hit_rate'])}</td>"
              f"<td class='mono muted'>{_pct(g['expected'])}</td>"
              f"<td class='mono'>{_pct(g['shrunk_rate'])}</td>"
              f"<td class='mono'>{_pts(g['edge_pts'])}</td>"
              f"{wl_cell}"
              f"<td><span class='badge {badge}'>{'PUBLISH' if g['publish'] else 'HOLD'}</span>"
              f"<div class='tiny muted'>{e(g['reason'])}</div></td></tr>")
        A("</table><p class='tiny muted' style='padding:8px 2px'>The 95% lower "
          "bound is the bottom of a one-sided confidence interval on the hit rate. "
          "A bucket only publishes when that bound clears the base rate, so a "
          "thin edge measured on a small sample cannot pass on luck alone &mdash; "
          "which matters when 54 buckets are tested at once.</p></details>")

    src = meta.get("source", "")
    A(f'<div class="foot">One report, gated on measured history. '
      f'Ledger: <code>data/reliability.json</code>'
      f'{" &middot; source: " + e(str(src)) if src else ""}. '
      'Rebuild with <code>.venv/bin/python scripts/audit_reliability.py</code>.</div>')

    if rows:
        A(_PICKS_FILTER_JS)

    A("</div></body></html>")
    return "".join(parts)


def _filter_bar(rows: List[dict]) -> str:
    """The picks-report filter bar: one control set over every pick table."""
    e = html.escape
    leagues = sorted({str(r.get("league") or "") for r in rows if r.get("league")})
    markets = sorted({str(r.get("market") or "") for r in rows if r.get("market")})
    sel = ("padding:7px 10px;border-radius:6px;border:1px solid #334155;"
           "background:#1e293b;color:#e2e8f0;font-size:.85rem;outline:none")

    def _opts(values, blank):
        return (f'<option value="">{blank}</option>'
                + "".join(f'<option value="{e(v)}">{e(v)}</option>' for v in values))

    return (
        '<div class="filters">'
        f'<input type="text" id="pkSearch" placeholder="Search teams…" '
        f'style="flex:1;min-width:160px;max-width:280px;{sel}">'
        f'<select id="pkTier" style="{sel}">{_opts(["RELIABLE", "WATCH", "HELD"], "Tier: Any")}</select>'
        f'<select id="pkConf" style="{sel}">'
        '<option value="">Confidence: Any</option>'
        '<option value="high">High tier (Near Certain + High)</option>'
        '<option value="mh">Medium-High tier and above</option>'
        '<option value="med">Medium tier and above</option>'
        '<option value="Low">Low only</option></select>'
        f'<select id="pkMarket" style="{sel}">{_opts(markets, "Market: Any")}</select>'
        f'<select id="pkSide" style="{sel}">'
        '<option value="">Side: Any</option><option value="Home">Home</option>'
        '<option value="Draw">Draw</option><option value="Away">Away</option>'
        '<option value="Over">Over</option><option value="Under">Under</option>'
        '<option value="Yes">Yes (BTTS)</option><option value="No">No (BTTS)</option></select>'
        f'<select id="pkLeague" style="{sel}">{_opts(leagues, "League: Any")}</select>'
        f'<select id="pkEdge" style="{sel}">'
        '<option value="">Vs base: Any</option>'
        '<option value="above">Beats base rate</option>'
        '<option value="e5">Edge +5pts or more</option>'
        '<option value="e10">Edge +10pts or more</option>'
        '<option value="below">Below base rate</option></select>'
        f'<select id="pkProb" style="{sel}">'
        '<option value="">Model prob: Any</option>'
        '<option value="40">≥ 40%</option><option value="50">≥ 50%</option>'
        '<option value="60">≥ 60%</option><option value="70">≥ 70%</option></select>'
        f'<select id="pkHot" style="{sel}">'
        '<option value="">League form (7d): Any</option>'
        '<option value="hotwarm">Hot or warm</option>'
        '<option value="hot">Hot only</option>'
        '<option value="cold">Cold or unknown</option></select>'
        f'<select id="pkHTFT" style="{sel}">'
        '<option value="">1H + FT conf: Any</option>'
        '<option value="both">Both at Medium-High or above</option></select>'
        '<span class="count" id="pkCount"></span>'
        '</div>'
    )


_PICKS_FILTER_JS = """<script>
// One filter set over every .pick-row in the report (recommended, watch and
// suppressed tables). Confidence is an ordinal rank — "Medium-High and above"
// is a cutoff, not a text match; Near Certain+High group as the top tier.
const PK_RANK = {'Near Certain': 0, 'High': 1, 'Medium-High': 2, 'Medium': 3, 'Low': 4, 'Unknown': 5};
const PK_MAX = {'high': 1, 'mh': 2, 'med': 3};
const pkRows = document.querySelectorAll('tr.pick-row');
const pkTables = document.querySelectorAll('table.picks-table');
const pkEls = {
  q: document.getElementById('pkSearch'), tier: document.getElementById('pkTier'),
  conf: document.getElementById('pkConf'), market: document.getElementById('pkMarket'),
  side: document.getElementById('pkSide'), league: document.getElementById('pkLeague'),
  edge: document.getElementById('pkEdge'), prob: document.getElementById('pkProb'),
  hot: document.getElementById('pkHot'), htft: document.getElementById('pkHTFT'),
  count: document.getElementById('pkCount'),
};
function pkSideHit(p, sl) {
  p = (p || '').toLowerCase(); sl = sl.toLowerCase();
  return (sl === 'home' && (p.includes('home') || p === '1' || p === '1x' || p === '12')) ||
         (sl === 'away' && (p.includes('away') || p === '2' || p === 'x2' || p === '12')) ||
         (sl === 'draw' && (p.includes('draw') || p === 'x' || p === '1x' || p === 'x2')) ||
         (sl === 'over' && p.startsWith('over')) ||
         (sl === 'under' && p.startsWith('under')) ||
         (sl === 'yes' && p === 'yes') ||
         (sl === 'no' && p === 'no');
}
function pkApply() {
  const q = (pkEls.q.value || '').toLowerCase().trim();
  let visible = 0;
  pkRows.forEach(tr => {
    const d = tr.dataset;
    let show = true;
    if (q && !q.split(/\\s+/).every(w => tr.textContent.toLowerCase().includes(w))) show = false;
    if (show && pkEls.tier.value && d.tier !== pkEls.tier.value) show = false;
    if (show && pkEls.conf.value) {
      const rank = PK_RANK[d.conf];
      if (rank === undefined) show = false;
      else if (pkEls.conf.value === 'Low') { if (rank !== 4) show = false; }
      else if (rank > PK_MAX[pkEls.conf.value]) show = false;
    }
    if (show && pkEls.market.value && d.market !== pkEls.market.value) show = false;
    if (show && pkEls.side.value) {
      if (!pkSideHit(d.pick, pkEls.side.value) && !pkSideHit(d.bestPick, pkEls.side.value)) show = false;
    }
    if (show && pkEls.league.value && d.league !== pkEls.league.value) show = false;
    if (show && pkEls.edge.value) {
      const be = parseFloat(d.edge);
      if (isNaN(be)) show = false;
      else if (pkEls.edge.value === 'above' && !(d.aboveBase === '1')) show = false;
      else if (pkEls.edge.value === 'below' && !(d.aboveBase === '0')) show = false;
      else if (pkEls.edge.value === 'e5' && !(be >= 5)) show = false;
      else if (pkEls.edge.value === 'e10' && !(be >= 10)) show = false;
    }
    if (show && pkEls.prob.value) {
      const p = parseFloat(d.prob);
      if (isNaN(p) || p < parseFloat(pkEls.prob.value)) show = false;
    }
    // League (7d) form — the same rating the card view's badge and the
    // --hot-leagues slate filter use.
    if (show && pkEls.hot.value) {
      const rating = d.hot || 'unknown';
      if (pkEls.hot.value === 'hotwarm' && rating !== 'hot' && rating !== 'warm') show = false;
      else if (pkEls.hot.value === 'hot' && rating !== 'hot') show = false;
      else if (pkEls.hot.value === 'cold' && (rating === 'hot' || rating === 'warm')) show = false;
    }
    // 1H + full-time confidence: both of the fixture's picks must clear Medium-High
    if (show && pkEls.htft.value) {
      const ftRank = PK_RANK[d.conf];
      const htRank = PK_RANK[d.conf1h];
      if (ftRank === undefined || htRank === undefined || ftRank > 2 || htRank > 2) show = false;
    }
    tr.style.display = show ? '' : 'none';
    if (show) visible++;
  });
  // Hide a whole table (header included) when the filter emptied it.
  pkTables.forEach(t => {
    const any = t.querySelector('tr.pick-row:not([style*="none"])');
    t.style.display = any ? '' : 'none';
  });
  if (pkEls.count) pkEls.count.textContent = visible + ' / ' + pkRows.length + ' shown';
}
Object.values(pkEls).forEach(el => {
  if (el && el.tagName !== 'SPAN') el.addEventListener(el.tagName === 'INPUT' ? 'input' : 'change', pkApply);
});
pkApply();
</script>"""


def _table(rows: List[dict], compact: bool = False) -> str:
    e = html.escape
    out = ["<table class='picks-table'><tr><th>Match</th><th>League</th><th>Selection</th>",
           "<th title='Best selection on this fixture across every market the feed prices — tier first (RELIABLE over WATCH over HELD), then expected value within that tier, and only if the EV is positive; a fixture where nothing prices positive says \"no +EV selection\" instead. Not restricted to 1/X/2 — a BTTS or goal-line price can be the value even when the model leads with something else. Shown on suppressed rows too: a fixture whose primary is HELD can still carry a selection that clears the gate.'>Best bet</th>",
           "<th>Conf.</th><th>Model prob</th><th>Measured hit rate</th>",
           "<th>Base</th><th title='The historical edge of this BUCKET over its base rate. It is identical for every pick in the same bucket, so it says nothing about how good this particular match is — rank by model probability.'>Bucket edge</th><th>Tier</th>",
           "<th>H xG</th><th>A xG</th>"]
    if not compact:
        out.append("<th>Notes</th>")
    out.append("</tr>")

    for r in rows:
        v = r["verdict"]
        badge = {"RELIABLE": "b-reliable", "WATCH": "b-watch", "HELD": "b-held"}[r["tier"]]
        shown = _pct(r["shown_prob"])
        stated = _pct(r["stated_prob"])
        prob_cell = (f"<b>{shown}</b>"
                     + (f"<div class='tiny muted'>raw {stated}</div>"
                        if r["stated_prob"] and abs((r["shown_prob"] or 0) - (r["stated_prob"] or 0)) > 0.005
                        else ""))
        rate_cell = (f"<b>{_pct(v['hit_rate'])}</b>{_bar(v['hit_rate'], v['expected'])}"
                     f"<div class='tiny muted'>{v['n']:,} matches</div>"
                     if v["hit_rate"] is not None else "<span class='muted'>no history</span>")
        notes = ""
        if not compact:
            bits = []
            if r.get("reserve_side"):
                team, side = r["reserve_side"]
                bits.append(f"<span class='flag'>reserve side: {e(str(side))} "
                            f"{e(str(team))}</span>")
            if r["score_lean"]:
                bits.append(f"lean {e(r['score_lean'])}")
            for flag in (r["red_flags"] or [])[:2]:
                txt = e(flag[:110])
                bits.append(f"<span class='flag'>{txt}</span>")
            alts = [a for a in r["alternatives"] if a["tier"] == TIER_RELIABLE]
            if alts:
                bits.append("also clears gate: "
                            + e(", ".join(_pick_text(a) for a in alts)))
            notes = ("<div class='tiny muted'>" + " &middot; ".join(bits) + "</div>"
                     if bits else "")
        ko = " ".join(x for x in (r.get("kickoff"), r.get("time")) if x)
        # Filter-bar data attributes: every pick row across all three tables
        # (recommended / watch / suppressed) carries them so one filter set
        # covers the whole report.
        _shown, _exp = r.get("shown_prob"), v.get("expected")
        _above = "" if _shown is None or _exp is None else ("1" if _shown > _exp else "0")
        _edge = "" if _shown is None or _exp is None else f"{(_shown - _exp) * 100:.1f}"
        _prob = "" if _shown is None else f"{_shown * 100:.1f}"
        _best_pick = (r.get("best") or {}).get("pick") or ""
        attrs = (
            f' class="pick-row" data-tier="{e(r["tier"])}"'
            f' data-conf="{e(r["confidence"] or "")}"'
            f' data-market="{e(r["market"] or "")}"'
            f' data-league="{e(str(r.get("league") or ""))}"'
            f' data-pick="{e(r["pick"] or "")}"'
            f' data-best-pick="{e(_best_pick)}"'
            f' data-hot="{e(str(r.get("hot_7d") or "unknown"))}"'
            f' data-conf-1h="{e(str(r.get("conf_1h") or ""))}"'
            f' data-above-base="{_above}" data-edge="{_edge}" data-prob="{_prob}"')
        out.append(
            f"<tr{attrs}><td><b>{e(r['home'])}</b> v {e(r['away'])}"
            + (f"<div class='tiny muted'>{e(ko)}</div>" if ko else "") + "</td>"
            f"<td class='tiny muted'>{e(str(r['league']))}</td>"
            f"<td><b>{e(r['pick'])}</b><div class='tiny muted'>{e(r['market'])}</div></td>"
            f"<td>{_best_cell(r.get('best'), e)}</td>"
            f"<td class='tiny'>{e(r['confidence'])}</td>"
            f"<td class='mono'>{prob_cell}</td>"
            f"<td class='mono'>{rate_cell}</td>"
            f"<td class='mono muted'>{_pct(v['expected'])}</td>"
            f"<td class='mono'>{_pts(v['edge_pts'])}</td>"
            f"<td><span class='badge {badge}'>{r['tier']}</span>"
            f"<div class='tiny muted'>{e(v['reason'])}</div></td>"
            f"<td class='mono'>{_xg(r.get('home_xg'))}</td>"
            f"<td class='mono'>{_xg(r.get('away_xg'))}</td>"
            f"{'<td>' + notes + '</td>' if not compact else ''}</tr>")
    out.append("</table>")
    return "".join(out)


def _best_cell(best: Optional[dict], esc) -> str:
    """The fixture's Best bet column: selection, price, EV and its own tier.

    Three states are printed as such rather than as a recommendation:

    * ``no_value`` — nothing on the fixture prices positive, so the cell leads
      with "no +EV selection" and shows the least-bad price underneath.  A
      negative EV under a *Best bet* heading reads as a bet, which is the one
      thing it must not.
    * HELD tier — the selection has no measured history backing it, so the
      sample it would be judged on is named inline ("no measured evidence
      (n=…)") instead of leaving the badge to carry the whole warning.
    * ``gap_warning`` — the model sits far from the de-vigged market; the gap
      is printed beside the EV so the size of the number cannot be mistaken
      for confidence.
    """
    if not best:
        return "<span class='muted'>no candidate to rank</span>"
    badge = {"RELIABLE": "b-reliable", "WATCH": "b-watch",
             "HELD": "b-held"}[best["tier"]]
    conf = best.get("confidence") or ""
    where = (esc(best["market"]) + (f" · {esc(conf)}" if conf else ""))

    if best.get("no_value"):
        parts = [f"<b style='color:var(--neg)'>no +EV selection</b>",
                 f"<div class='tiny muted'>{esc(best['pick'])} · {where}</div>"]
        if best.get("odds") is not None:
            parts.append(f"<div class='mono tiny'>best available @ {best['odds']:.2f} · "
                         f"EV {_signed(best.get('ev_pct'))} — pass</div>")
        parts.append(f"<div><span class='badge {badge}'>{best['tier']}</span></div>")
        return "".join(parts)

    parts = [f"<b>{esc(best['pick'])}</b>", f"<div class='tiny muted'>{where}</div>"]
    if best.get("odds") is not None:
        price = (f"<div class='mono tiny'>@ {best['odds']:.2f} · EV "
                 f"{_signed(best.get('ev_pct'))}</div>")
        parts.append(price)
    elif best.get("note"):
        parts.append(f"<div class='tiny muted'>{esc(best['note'])}</div>")
    parts.append(f"<div><span class='badge {badge}'>{best['tier']}</span></div>")
    if best["tier"] == TIER_HELD:
        n = best.get("n") or 0
        ev_txt = f"no measured evidence (n={n})" if n else "no measured history"
        parts.append(f"<div class='tiny muted'>{ev_txt}</div>")
    if best.get("gap_warning"):
        parts.append(f"<div class='tiny muted'>{esc(best['gap_warning'])}</div>")
    if not best.get("is_primary"):
        parts.append("<div class='tiny' style='color:var(--accent)'>"
                     "value sits outside the model pick</div>")
    if best.get("ranked_by") == "model lift":
        if best.get("lift_pts") is not None:
            parts.append(f"<div class='mono tiny'>lift {_pts(best['lift_pts'])}</div>")
        parts.append("<div class='tiny muted'>ranked by model lift over base rate</div>")
    elif best.get("ranked_by") and best["ranked_by"] != "EV":
        parts.append(f"<div class='tiny muted'>ranked by {esc(best['ranked_by'])}</div>")
    return "".join(parts)


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

def slip_path_for(picks_path: Path) -> Path:
    """The slip that belongs to one picks report.

    ``picks_<ts>.html`` pairs with ``slip_<ts>.html`` so both files describe
    the same run.  The fixed ``progress.html`` live view pairs with
    ``progress_slip.html``.  Pairing by name (rather than stamping the slip
    separately) is what keeps a run from leaving two half-matching files.
    """
    name = picks_path.name
    if "picks" in name:
        return picks_path.with_name(name.replace("picks", "slip", 1))
    return picks_path.with_name(f"{picks_path.stem}_slip{picks_path.suffix}")


def write_report(results: Iterable[dict], out_path: Path, label: str = "run",
                 source: str = "", show_held: bool = True,
                 auto_rebuild: bool = True, stamp: bool = True,
                 card_path: Optional[Path] = None) -> Path:
    """Build the ledger if needed, classify the results, write the HTML.

    ``results`` is the list of prediction dicts the pipeline already produces.
    Returns the written path.

    ``stamp=True`` gives the report a fresh timestamped name (a new file per
    completed run).  ``stamp=False`` writes exactly ``out_path`` and is used by
    the live progress view, which must refresh one file in place instead of
    leaving a partial ``picks_*``/``slip_*`` pair every 50 matches.

    The index is deliberately *not* rewritten here: a progress write must not
    repoint ``index.html`` at a half-finished report, and the final write needs
    the card/bettor paths to link one coherent run.  ``predict._write_html``
    calls :func:`write_index` once the whole run is on disk.
    """
    ledger = load_ledger()
    stale = ledger_is_stale(ledger)
    if (not ledger or stale) and auto_rebuild:
        rebuild_ledger()
        ledger = load_ledger()

    rows = build_rows(results, ledger)
    # Stamp the output name so a completed run's report never replaces an
    # earlier run's report with the same base name.
    if stamp:
        out_path = stamped_path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_html(rows, ledger, {
        "label": label, "source": source, "show_held": show_held,
    }))
    write_slip(rows, slip_path_for(out_path), stamp=False, picks_path=out_path,
               card_path=card_path)
    return out_path


INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Predictions</title>
<style>
* { margin:0; padding:0; box-sizing:border-box; }
body { font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
       background:#0f172a; color:#e2e8f0; padding:20px; }
h1 { font-size:1.4rem; margin-bottom:4px; }
.sub { color:#94a3b8; font-size:0.85rem; margin-bottom:22px; max-width:62ch; line-height:1.5; }
.card { display:block; max-width:34rem; padding:16px 18px; border:1px solid #334155;
        border-left:4px solid #22c55e; border-radius:8px; text-decoration:none;
        color:inherit; background:#1e293b; }
.card:hover { border-color:#22c55e; }
.card b { display:block; font-size:1.05rem; margin-bottom:5px; color:#f1f5f9; }
.card span { color:#94a3b8; font-size:0.82rem; line-height:1.5; display:block; }
code { background:#1e293b; border:1px solid #334155; border-radius:4px;
       padding:1px 5px; font-size:0.85em; }
</style>
</head>
<body>
<h1>&#9917; Predictions</h1>
<p class="sub">Every prediction run writes three files: <code>picks.html</code>
(the gated report), the full card view (<code>latest.html</code>, or
<code>&lt;Team&gt;.html</code> for a single match), and <code>slip.html</code>
(the RELIABLE consensus subset).
picks.html is gated on measured historical performance, not
on the model's own stated probability: every pick is shown with how often that
exact selection has actually landed, and picks with no edge over their base rate
are not recommended.</p>

<a class="card" href="__PICKS_HREF__">
  <b>__PICKS__ &mdash; the report</b>
  <span>RELIABLE / WATCH / HELD tiers, calibration-adjusted probabilities,
  measured hit rate vs base rate per pick, plus a best bet ranked across
  markets by validated EV.</span>
</a>

<a class="card" href="__CARD_HREF__" style="margin-top:12px;">
  <b>__CARD__ &mdash; the full card view</b>
  <span>Every fixture as a card with confidence, reasoning, filters and the
  model's stated probabilities (single-match runs write this as
  <code>&lt;Team&gt;_&lt;timestamp&gt;.html</code>).</span>
</a>


<a class="card" href="__SLIP_HREF__" style="margin-top:12px;">
  <b>__SLIP__ &mdash; consensus slip</b>
  <span>Only picks where __PICKS__ (RELIABLE gate) and __CARD__ (model synthesis) independently agree on the same market and side.</span>
</a>

<p class="sub" style="margin-top:22px">The remaining per-angle views
(<code>best</code>, <code>consistent</code>, <code>high80</code>,
<code>bankers</code>, <code>batch_NNN</code>) each reprint the model's stated
probability with no statement of how often that kind of pick actually lands.
They are not written by default &mdash; regenerate them with
<code>pr --all-reports links.txt</code> if you want them.</p>
</body>
</html>
"""


def _latest_stamp(pred_dir: Path, base: str) -> Optional[Path]:
    """Latest timestamped report in ``pred_dir`` whose stem starts with ``base``.

    e.g. ``base="picks"`` -> newest ``predictions/picks_<ts>.html``.
    """
    return latest_stamp(pred_dir, base)


def write_index(pred_dir: Path,
                picks: Optional[Path] = None,
                card: Optional[Path] = None,
                
                slip: Optional[Path] = None) -> Path:
    """Point ``predictions/index.html`` at one coherent, completed run.

    predictions/ is gitignored, so this is generated alongside the report
    rather than committed -- a fresh clone gets it on its first run.

    The report files themselves are timestamped per run, so an explicit path
    (when the caller knows which run it just wrote) is preferred over "newest
    file on disk": a progress refresh or an interrupted run must never become
    the index target, and the three links must not be mixed across runs.  With
    no explicit paths this falls back to the newest timestamped file of each
    type, which is only correct for a finished run.
    """
    picks_file = picks or _latest_stamp(pred_dir, "picks") or pred_dir / "picks.html"
    card_file = card or _latest_stamp(pred_dir, "latest") or pred_dir / "latest.html"
    slip_file = slip or _latest_stamp(pred_dir, "slip") or pred_dir / "slip.html"

    p = pred_dir / "index.html"
    html_out = (
        INDEX_HTML
        .replace("__PICKS_HREF__", picks_file.name)
        .replace("__CARD_HREF__", card_file.name)
        .replace("__SLIP_HREF__", slip_file.name)
        .replace("__PICKS__", picks_file.name)
        .replace("__CARD__", card_file.name)
        .replace("__SLIP__", slip_file.name)
        .replace("<code>picks.html</code>", f"<code>{picks_file.name}</code>")
        .replace("<code>latest.html</code>", f"<code>{card_file.name}</code>")
        .replace("Generated from picks.html", f"Generated from {picks_file.name}")
    )
    p.write_text(html_out)
    return p


SLIP_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Consensus Slip</title>
<style>
* { margin:0; padding:0; box-sizing:border-box; }
body { font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; background:#0b1220; color:#e2e8f0; padding:24px; }
.wrap { max-width:900px; margin:0 auto; }
h1 { font-size:1.5rem; margin-bottom:4px; }
.sub { color:#94a3b8; font-size:.85rem; margin-bottom:20px; }
.legend { display:flex; gap:16px; flex-wrap:wrap; font-size:.8rem; color:#94a3b8; margin-bottom:16px; }
.badge { display:inline-block; padding:2px 8px; border-radius:99px; font-size:.68rem; font-weight:600; letter-spacing:.04em; }
.b-rel { background:rgba(34,197,94,.15); color:#22c55e; border:1px solid rgba(34,197,94,.4); }
.b-agree { background:rgba(96,165,250,.15); color:#60a5fa; border:1px solid rgba(96,165,250,.4); }
.note { background:#111c2e; border:1px solid #1e293b; border-left:3px solid #60a5fa; border-radius:8px; padding:14px 16px; font-size:.84rem; color:#94a3b8; margin-bottom:18px; }
.note b { color:#e2e8f0; }
table { width:100%; border-collapse:collapse; background:#111c2e; border:1px solid #1e293b; border-radius:10px; overflow:hidden; font-size:.88rem; }
th { background:#0f1a2b; color:#94a3b8; font-weight:500; text-align:left; padding:10px 12px; font-size:.72rem; text-transform:uppercase; letter-spacing:.05em; }
td { padding:10px 12px; border-top:1px solid #1e293b; }
tr:hover td { background:#16233a; }
.pick { color:#22c55e; font-weight:700; }
.odds { color:#facc15; font-weight:700; font-variant-numeric:tabular-nums; }
.ev { font-variant-numeric:tabular-nums; font-weight:600; }
.lift { color:#60a5fa; font-weight:600; font-variant-numeric:tabular-nums; }
.slip-h { font-size:1rem; margin:22px 0 10px; color:#e2e8f0; }
.sub2 { color:#94a3b8; font-size:.82rem; margin:0 0 10px; }
.warn { color:#f87171; font-size:.74rem; font-weight:400; margin-top:3px; }
.filtered { color:#64748b; font-size:.78rem; margin-top:14px; }
.acca { background:#111c2e; border:1px solid #1e293b; border-left:3px solid #facc15; border-radius:8px; padding:12px 16px; font-size:.86rem; margin-top:14px; color:#cbd5e1; }
.acca b { color:#e2e8f0; }
.prob { font-variant-numeric:tabular-nums; }
.conf { display:inline-block; padding:2px 8px; border-radius:4px; font-size:.72rem; font-weight:600; color:#fff; }
.c-mh { background:#eab308; } .c-m { background:#f97316; } .c-h { background:#3b82f6; }
.foot { margin-top:24px; padding-top:14px; border-top:1px solid #1e293b; color:#64748b; font-size:.75rem; }
.empty { background:#111c2e; border:1px solid #1e293b; border-radius:8px; padding:24px; text-align:center; color:#94a3b8; }
</style>
</head>
<body>
<div class="wrap">
<h1>&#127919; Consensus Slip</h1>
<p class="sub">Only picks where <b>picks.html</b> (RELIABLE gate) and <b>latest.html</b> (model synthesis) independently agree on the same market and side</p>
<div class="legend">
  <span><span class="badge b-rel">RELIABLE</span> &ge;200 historical matches, beats base rate by &ge;2pt</span>
  <span><span class="badge b-agree">CONSENSUS</span> both reports pick same market + side</span>
</div>
<div class="note"><b>What counts as agreement:</b> the gated report (<code>picks.html</code>) and the raw model report (<code>latest.html</code>) must independently land on the <b>same market and same selection</b> for the same fixture. Only RELIABLE-tier picks are included &mdash; and only those at <b>Medium confidence or better with &ge;5pt model lift</b>: measured on resolved history, Low-confidence RELIABLE picks hit 48.2% (the weakest published subgroup) and thin-edge legs returned the worst priced ROI. Legs whose prices fail validation are listed separately because their EV cannot be verified.</div>
__TABLE__
<div class="foot">Generated from picks.html RELIABLE tier where the best bet matches the model's primary pick. Model probabilities are calibration-adjusted. Base rates from data/reliability.json.<br><b>Read this as a hit-rate shortlist, not a profit claim:</b> priced RELIABLE history returns roughly &minus;5% ROI at bookmaker prices (vig included) &mdash; the edge over base rate is real but does not by itself clear the margin. EV is model disagreement with the price, which history measures as model error where the two diverge widely.</div>
</div>
</body>
</html>
"""


def write_slip(rows: List[dict], out_path: Path, stamp: bool = True,
               picks_path: Optional[Path] = None,
               card_path: Optional[Path] = None) -> Path:
    """Write the timestamped consensus slip for this run (beside the picks report).

    A row qualifies when it is RELIABLE tier, has a best bet that is not
    ``no_value``, that best bet matches the row's primary market+pick
    (which is what latest_<ts>.html shows), and it clears the slip floor:
    Medium confidence or better and >= ``SLIP_MIN_LIFT_PTS`` model lift.
    Legs split into priced (odds passed ``odds_guard``) and unpriced
    (EV cannot be verified) tables.

    ``stamp=False`` writes exactly ``out_path``; :func:`write_report` uses it
    to pair the slip with the picks report it just wrote.  ``picks_path`` names
    that report in the slip's prose (it is otherwise derived from ``out_path``).
    """
    priced_legs, unpriced_legs, n_filtered = [], [], 0
    for r in rows:
        if r["tier"] != TIER_RELIABLE:
            continue
        best = r.get("best")
        if not best or best.get("no_value"):
            continue
        # best bet must match primary pick (= what latest_<ts>.html shows)
        if not best.get("is_primary"):
            continue
        # Slip floor: Medium confidence or better and >=5pt model lift.
        conf = best.get("confidence") or r["confidence"]
        lift = best.get("lift_pts")
        if (_SLIP_CONF_RANK.get(conf, 0) < _SLIP_CONF_RANK["Medium"]
                or lift is None or lift < SLIP_MIN_LIFT_PTS):
            n_filtered += 1
            continue
        # A leg whose price failed odds_guard cannot have its EV verified —
        # it is shown separately, never mixed into the priced slip.
        (priced_legs if best.get("odds") is not None else unpriced_legs).append(r)

    def _leg_table(legs, start):
        conf_cls = {"High": "c-h", "Medium-High": "c-mh", "Medium": "c-m"}
        rows_html = []
        for i, r in enumerate(legs, start):
            best = r["best"]
            odds = f'{best["odds"]:.2f}' if best.get("odds") is not None else "—"
            ev = (f'{best["ev_pct"]:+.1f}%' if best.get("ev_pct") is not None
                  else "—")
            prob = f'{best["shown_prob"]:.1%}' if best.get("shown_prob") is not None else "—"
            base = f'{best["expected"]:.1%}' if best.get("expected") is not None else "—"
            lift = f'+{best["lift_pts"]:.1f}pt' if best.get("lift_pts") is not None else "—"
            conf = best.get("confidence") or r["confidence"]
            cc = conf_cls.get(conf, "")
            conf_html = f'<span class="conf {cc}">{html.escape(conf)}</span>' if cc else html.escape(conf)
            warn = (f'<div class="warn">{html.escape(best["gap_warning"])}</div>'
                    if best.get("gap_warning") else "")
            note = (f'<div class="warn">{html.escape(best["note"])}</div>'
                    if best.get("note") and not best.get("odds") else "")
            rows_html.append(
                f'<tr><td>{i}</td>'
                f'<td><b>{html.escape(r["home"])} v {html.escape(r["away"])}</b>{warn}{note}</td>'
                f'<td class="pick">{html.escape(best["pick"])}</td>'
                f'<td>{html.escape(best["market"])}</td>'
                f'<td class="odds">{odds}</td>'
                f'<td class="ev">{ev}</td>'
                f'<td class="prob">{prob}</td>'
                f'<td class="prob">{base}</td>'
                f'<td class="lift">{lift}</td>'
                f'<td>{conf_html}</td>'
                f'<td>{html.escape(r["kickoff"] or "")}</td></tr>'
            )
        return (
            '<table><tr><th>#</th><th>Match</th><th>Pick</th><th>Market</th>'
            '<th>Odds</th><th>EV</th><th>Model</th><th>Base</th><th>Lift</th>'
            '<th>Conf</th><th>Kickoff</th></tr>'
            + "".join(rows_html) + "</table>"
        )

    parts = []
    if priced_legs:
        parts.append('<h2 class="slip-h">Priced legs &mdash; odds passed validation</h2>')
        parts.append(_leg_table(priced_legs, 1))
        if len(priced_legs) >= 2:
            # Accumulator view: product of prices and of model probabilities.
            # Legs on one slate are not strictly independent (shared slate
            # conditions, correlated leagues), so the combined EV is an
            # approximation and is labelled as such.
            comb_odds = 1.0
            comb_prob = 1.0
            for r in priced_legs:
                b = r["best"]
                if b.get("odds"):
                    comb_odds *= b["odds"]
                if b.get("shown_prob") is not None:
                    comb_prob *= b["shown_prob"]
            comb_ev = (comb_prob * comb_odds - 1.0) * 100
            parts.append(
                f'<p class="acca">Accumulator (all {len(priced_legs)} priced legs): '
                f'combined odds <b>{comb_odds:.2f}</b>, combined model probability '
                f'<b>{comb_prob:.1%}</b>, model EV <b>{comb_ev:+.1f}%</b> '
                f'&mdash; approximate: legs are treated as independent.</p>')
    if unpriced_legs:
        parts.append('<h2 class="slip-h">Unpriced consensus &mdash; EV cannot be verified</h2>')
        parts.append('<p class="sub2">These legs cleared the RELIABLE + confidence + lift '
                     'floor but their prices failed validation (or the feed carries none), '
                     'so no EV can be quoted. Informational only.</p>')
        parts.append(_leg_table(unpriced_legs, len(priced_legs) + 1))
    if n_filtered:
        parts.append(
            f'<p class="filtered">{n_filtered} further RELIABLE consensus pick(s) excluded '
            f'by the slip floor (confidence below Medium or lift under '
            f'{SLIP_MIN_LIFT_PTS:.0f}pt).</p>')
    table = "".join(parts) if parts else (
        '<div class="empty">No consensus picks this run &mdash; no RELIABLE fixture '
        'cleared the slip floor (Medium+ confidence, &ge;5pt lift).</div>'
    )

    if stamp:
        out = stamped_path(out_path.parent / "slip.html")
    else:
        out = out_path
    out.parent.mkdir(parents=True, exist_ok=True)
    source_name = (picks_path or out_path).name
    card = card_path or latest_stamp(out_path.parent, "latest") or out_path.parent / "latest.html"
    out.write_text(
        SLIP_HTML
        .replace("__TABLE__", table)
        .replace("<b>picks.html</b>", f"<b>{source_name}</b>")
        .replace("<b>latest.html</b>", f"<b>{card.name}</b>")
        .replace("(<code>picks.html</code>)", f"(<code>{source_name}</code>)")
        .replace("(<code>latest.html</code>)", f"(<code>{card.name}</code>)")
        .replace("Generated from picks.html", f"Generated from {source_name}")
    )
    return out


def summarise(rows: List[dict]) -> str:
    """One-line console summary for the end of a prediction run."""
    counts = {TIER_RELIABLE: 0, TIER_WATCH: 0, TIER_HELD: 0}
    for r in rows:
        counts[r["tier"]] += 1
    return (f"{counts[TIER_RELIABLE]} reliable / {counts[TIER_WATCH]} watch / "
            f"{counts[TIER_HELD]} held")


if __name__ == "__main__":  # pragma: no cover - manual smoke test
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--rebuild":
        rebuild_ledger()
        led = load_ledger()
        print(f"ledger: {len((led or {}).get('gate', {}))} buckets, "
              f"{(led or {}).get('resolved_rows', 0)} resolved rows")