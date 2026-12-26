#!/usr/bin/env python3
"""
Red-flag detection — data-quality and model/market sanity checks.

Born from the 21/08/2026 slate where all 3 losing picks showed pre-kickoff
warning signs that were silently ignored:

  1. Implausible scraped stat (Corinthians U20 avg GA 0.1 vs venue GA 1.0)
     -> Poisson built its 68% home probability on a broken number.
  2. Anomalous odds (Qadisiya 4.50 / 1.40 / 4.50 — draw shortest price while
     both sides 4.5x) -> market priced a tight low-scoring game, contradicting
     the BTTS Yes pick.
  3. Model-market divergence (Rudes 1.48 vs our Poisson 76% away) -> when the
     model and the bookies point opposite ways that hard, the market usually
     knows something form stats don't.

Two entry points:
  sanitize_scraped_stats(data)          Fix glitches in-place at scrape time.
  detect_red_flags(data, ...)           Surface remaining anomalies as flags.
"""

from datetime import datetime
from typing import Dict, List, Optional

# Plausibility bounds for per-game averages over a meaningful sample.
_GF_MIN, _GF_MAX = 0.15, 5.5
_GA_MIN, _GA_MAX = 0.30, 5.0
_MIN_GAMES_FOR_BOUNDS = 2

# Overall-vs-venue divergence above this means one of the two is unreliable.
_VENUE_DIVERGENCE = 1.00

# Minimum venue-block sample before a venue average is meaningful.  Forebet
# serves the venue lists JS-collapsed (raw fetch = the single most recent row,
# often 0-0 or one lopsided score), so a 1-5 row "venue average" is a tiny
# recent window — whole-number false averages (0.0, 4.0, 6.0, ...) come from
# exactly that — not a season figure.  Compare it against the full-season
# overall only when the block actually carried a real window.
_MIN_VENUE_SAMPLE = 6

# Early-season noise threshold: standings samples this small are unreliable.
_SMALL_SAMPLE_GP = 3

# |model_prob - implied_prob| beyond this on the picked outcome = fading market.
_DIVERGENCE = 0.25


def _plausible(val, lo, hi) -> bool:
    return val is not None and lo <= val <= hi


def sanitize_scraped_stats(data: Dict) -> List[str]:
    """Fix implausible goal-average values in-place using venue-specific data.

    Forebet standings parsing can grab the wrong column for a team (seen live:
    Corinthians U20 overall GA parsed as 0.1/game while their home-venue GA was
    1.0).  When an overall average is outside plausible bounds and the
    venue-specific equivalent looks sane, replace it and record the fix.

    Returns a list of human-readable fix descriptions (also stored in
    data["stat_fixes"] so downstream code/logs can show what was corrected).
    """
    fixes: List[str] = []
    sides = (
        ("home",
         "home_avg_goals_for", "home_avg_goals_against", "home_games_played",
         "home_home_avg_goals_for", "home_home_avg_goals_against",
         "home_home_matches"),
        ("away",
         "away_avg_goals_for", "away_avg_goals_against", "away_games_played",
         "away_away_avg_goals_for", "away_away_avg_goals_against",
         "away_away_matches"),
    )

    for name, gf_key, ga_key, gp_key, v_gf_key, v_ga_key, vcount_key in sides:
        team_label = f"{name} team"
        vcount = data.get(vcount_key)
        # Venue lists are served JS-collapsed by Forebet (raw scrape = 1 row),
        # and even a 3-5 row block is only a recent window, so a venue-specific
        # "fix" built on a tiny sample is itself noise.
        # Only trust it when the venue block carried a real sample.
        venue_usable = vcount is not None and vcount >= _MIN_VENUE_SAMPLE

        # ── Goals against ──
        ga = data.get(ga_key)
        gp = data.get(gp_key)
        if (ga is not None and (ga < _GA_MIN or ga > _GA_MAX)
                and (gp is None or gp >= _MIN_GAMES_FOR_BOUNDS)):
            venue = data.get(v_ga_key)
            if venue_usable and _plausible(venue, _GA_MIN, _GA_MAX):
                fixes.append(
                    f"{team_label}: implausible avg GA {ga} replaced "
                    f"with venue-specific {venue}")
                data[ga_key] = venue
            else:
                fixes.append(f"{team_label}: implausible avg GA {ga} nulled")
                data[ga_key] = None

        # ── Goals for ──
        gf = data.get(gf_key)
        if (gf is not None and (gf < _GF_MIN or gf > _GF_MAX)
                and (gp is None or gp >= _MIN_GAMES_FOR_BOUNDS)):
            venue = data.get(v_gf_key)
            if venue_usable and _plausible(venue, _GF_MIN, _GF_MAX):
                fixes.append(
                    f"{team_label}: implausible avg GF {gf} replaced "
                    f"with venue-specific {venue}")
                data[gf_key] = venue
            else:
                fixes.append(f"{team_label}: implausible avg GF {gf} nulled")
                data[gf_key] = None

    if fixes:
        existing = data.get("stat_fixes") or []
        data["stat_fixes"] = existing + fixes

    return fixes


def _odds_stamp(data: Dict) -> str:
    """When these prices were read off Forebet's page.

    The flag survives into the DB and later reports, so it must say *when* the
    odds were seen: Forebet's feed updates prices after a run, and a reader who
    checks the live page hours later will find different numbers than the ones
    quoted here.  A scraper-supplied ``scraped_at`` wins; otherwise the flag is
    stamped at detection time, which is scrape time in the predict loop.
    """
    scraped = data.get("scraped_at")
    if isinstance(scraped, str) and scraped.strip():
        return scraped.strip()
    return datetime.now().strftime("%d/%m %H:%M")


def detect_red_flags(
    data: Dict,
    market: Optional[str] = None,
    pick: Optional[str] = None,
    model_prob: Optional[float] = None,
    pick_odds: Optional[float] = None,
) -> List[Dict[str, str]]:
    """Detect remaining data anomalies and model/market conflicts.

    Call AFTER sanitize_scraped_stats has run.  Returns a list of
    {"severity": "critical"|"high", "msg": str}.  Critical = probable data
    glitch (should gate confidence); high = genuine warning sign (should be
    prominent and shrink stake).
    """
    flags: List[Dict[str, str]] = []

    # ── 1. Stat sanity ────────────────────────────────────────────────────
    for side in ("home", "away"):
        gp = data.get(f"{side}_games_played")
        label = "Home" if side == "home" else "Away"
        if gp is not None and gp <= _SMALL_SAMPLE_GP:
            flags.append({
                "severity": "high",
                "msg": (f"{label} standings sample tiny ({gp} games) — "
                        f"form/goal stats are early-season noise"),
            })
        ogf, oga = data.get(f"{side}_avg_goals_for"), data.get(f"{side}_avg_goals_against")
        vgf = data.get(f"{'home_home' if side == 'home' else 'away_away'}_avg_goals_for")
        vga = data.get(f"{'home_home' if side == 'home' else 'away_away'}_avg_goals_against")
        vcount = data.get(f"{'home_home' if side == 'home' else 'away_away'}_matches")
        for overall, venue, kind in ((ogf, vgf, "GF"), (oga, vga, "GA")):
            # Only compare overall vs venue-specific when the venue block
            # carried a real recent window.  Forebet serves the venue lists
            # JS-collapsed (raw fetch = 1 row) and even 3-5 rows are just the
            # latest venue games, so a small "venue average" (0.0, 4.0, ...)
            # is a window artifact, not evidence that one source is unreliable.
            # The full-season overall is the reliable figure.
            if overall is not None and venue is not None and gp and gp >= _SMALL_SAMPLE_GP \
                    and vcount is not None and vcount >= _MIN_VENUE_SAMPLE \
                    and abs(overall - venue) > _VENUE_DIVERGENCE:
                flags.append({
                    "severity": "high",
                    "msg": (f"{label} overall avg {kind} {overall} vs recent venue "
                            f"avg {venue} ({vcount} venue games vs {gp} overall) — "
                            f"window mismatch; full-season avg is the reliable figure"),
                })
        # Venue blocks are JS-collapsed by Forebet (often 1 rendered row), so
        # venue-specific goal stats are routinely unavailable and the code
        # falls back to full-season stats. No flag: it's a constant rendering
        # quirk, not a per-match warning.


    # ── 2. Odds anomalies ─────────────────────────────────────────────────
    oh, od, oa = data.get("odds_home"), data.get("odds_draw"), data.get("odds_away")
    if all(v is not None for v in (oh, od, oa)):
        if min(oh, od, oa) <= 1.01:
            flags.append({
                "severity": "critical",
                "msg": f"Impossible odds ({oh}/{od}/{oa}) — scrape artifact",
            })
        elif oh == od == oa:
            flags.append({
                "severity": "critical",
                "msg": (f"Identical odds for all three outcomes ({oh}/{od}/{oa}) "
                        f"— verify scrape"),
            })
        elif abs(oh - od) < 1e-9 or abs(od - oa) < 1e-9:
            # The structured .prmod parse yields genuine market prices, and
            # Forebet really does publish an equal pair: the raw HTML carries it
            # (verified in a real browser as well as over curl), and other odds
            # aggregators show the same duplicated triple. It is the feed that
            # repeats one outcome's price, not our parser — but the price is a
            # snapshot, and Forebet corrects it before kickoff (4 of 13 flagged
            # fixtures resolved to distinct prices hours later). Say whose price
            # it is and when it was read, so a reader who finds different
            # numbers on the live page knows this is a scrape-time snapshot.
            dup = "home/draw" if abs(oh - od) < 1e-9 else "draw/away"
            flags.append({
                "severity": "high",
                "msg": (f"Identical odds on {dup} ({oh}/{od}/{oa}) — Forebet's "
                        f"own published price at {_odds_stamp(data)} (feed "
                        f"duplicated one outcome; snapshot, not a parse error) "
                        f"— re-check live odds before betting"),
            })
        else:
            overround = 1.0 / oh + 1.0 / od + 1.0 / oa
            if overround > 1.25 or overround < 1.02:
                flags.append({
                    "severity": "high",
                    "msg": (f"Abnormal book margin (implied sum {overround:.0%}) — "
                            f"odds unreliable"),
                })
            # Draw priced far shorter than both sides = market expects a tight,
            # low-scoring contest — an anti-BTTS / anti-goals signal.
            if od < min(oh, oa) and min(oh, oa) / od >= 3.0:
                flags.append({
                    "severity": "high",
                    "msg": (f"Draw heavily favoured ({od} vs {oh}/{oa}) — market "
                            f"prices a tight low-scoring game"),
                })
    elif oh is None and od is None and oa is None:
        pass  # missing odds handled elsewhere ("No attack/defense data" etc.)

    # ── 3. Model-vs-market divergence on the picked outcome ───────────────
    if market and pick and model_prob and pick_odds and pick_odds > 1.0:
        implied = 1.0 / pick_odds
        gap = model_prob - implied
        if abs(gap) >= _DIVERGENCE:
            direction = "AGAINST the market" if gap < 0 else "vs market consensus"
            flags.append({
                "severity": "high",
                "msg": (f"Model-market divergence on {market} {pick}: model "
                        f"{model_prob:.0%} vs market {implied:.0%} — betting "
                        f"{direction}"),
            })
        elif abs(gap) >= 0.35:
            flags.append({
                "severity": "high",
                "msg": (f"Huge model-market gap on {market} {pick}: "
                        f"{model_prob:.0%} vs {implied:.0%} — verify odds freshness"),
            })
        else:
            # De-vig the 1X2 triplet when possible so "priced at market" is
            # measured against the fair price, not the vig-inflated implied.
            fair = None
            if market == "1X2":
                try:
                    import odds_guard as _og
                    _ov, _dev = _og.devig(
                        [data.get("odds_home"), data.get("odds_draw"),
                         data.get("odds_away")])
                    if _dev:
                        fair = {"Home win": _dev[0], "Draw": _dev[1],
                                "Away win": _dev[2]}.get(pick)
                except Exception:
                    fair = None
            bench = fair if fair is not None else implied
            gap_fair = model_prob - bench
            if model_prob < 0.60 and abs(gap_fair) < 0.05:
                # The other failure shape: the model sits exactly on the
                # price. There is no informational disagreement to exploit,
                # so the pick is only as good as the market's base rate — a
                # variance pick, not signal.
                flags.append({
                    "severity": "high",
                    "msg": (f"No edge vs market on {market} {pick}: model "
                            f"{model_prob:.0%} ≈ fair price {bench:.0%} — "
                            f"pick is variance, not signal"),
                })

    return flags
