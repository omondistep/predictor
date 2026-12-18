#!/usr/bin/env python3
"""Filter predictions/latest.html into predictions/output.html.

Keeps cards that clear both house tests, read from machine-readable card
attributes rather than display text:

  - **Above base rate** — the exact competition is measured above its own
    base rate (``data-above-base="1"``, the same verdict behind the
    "✓ Above base rate" badge).  An unmeasured or at-base league is dropped.
  - **Consensus** — Poisson, ML and Forebet all pick the same 1X2 outcome
    (``data-1x2-agreement="all3"``).  The weaker tier where only Poisson and
    ML agree and Forebet differs (``models``) is *not* kept.
  - House-blocked fixtures (reserve/youth and draw-risk-capped picks) are
    always removed.

Usage:
    python scripts/filter_output.py [latest.html] [output.html]
Defaults to predictions/latest_<latest timestamp>.html -> predictions/output.html.
"""
import re
import sys
from html import unescape
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from report_paths import stamped_path
from reserve_filter import is_reserve_fixture

PRED_DIR = Path(__file__).resolve().parent.parent / "predictions"


def _attr(block, name):
    m = re.search(rf'data-{name}="([^"]*)"', block)
    return m.group(1) if m else None


def _script_or_end(html, start):
    """Index of the first ``<script>`` at/after *start*, else ``len(html)``.

    ``str.find`` returns -1 when a card report has no trailing script; slicing
    with that would silently drop the last character and fold the page tail
    into the card block.
    """
    idx = html.find("<script>", start)
    return idx if idx != -1 else len(html)


def _league7d_pct(block):
    m = re.search(r'League \(7d\):.*?<strong>(\d+)%</strong>', block, re.S)
    return int(m.group(1)) if m else None


def _primary_odds(block):
    market = _attr(block, "market")
    pick = _attr(block, "pick") or ""
    tables = re.findall(r'<table[^>]*>(.*?)</table>', block, re.S)
    if not tables:
        return None
    # 1X2 form table: Home/Draw/Away rows, odds in last numeric <td>
    first = tables[0]
    odds = {}
    for row in re.finditer(r'<tr>\s*<th>(Home|Draw|Away)</th>(.*?)</tr>', first, re.S):
        side = row.group(1)
        tds = re.findall(r'<td>([^<]*)</td>', row.group(2))
        val = None
        for td in reversed(tds):
            td = td.strip()
            if re.fullmatch(r'\d+\.\d+', td):
                val = float(td)
                break
        odds[side] = val
    if market == "1X2":
        if "Home" in pick:
            return odds.get("Home")
        if "Away" in pick:
            return odds.get("Away")
        if "Draw" in pick:
            return odds.get("Draw")
    if market == "O/U" and len(tables) >= 2:
        m = re.search(r'O/U\s*2\.5</th>\s*<td>([\d.]+)/([\d.]+)</td>', tables[1])
        if m:
            if "Over" in pick:
                return float(m.group(1))
            if "Under" in pick:
                return float(m.group(2))
    return None


def _o15(block):
    # Forebet O15 from venue-stats line: "O15: 44% (Forebet)"
    m = re.search(r'O15:\s*(\d+)%\s*\(Forebet\)', block)
    return int(m.group(1)) if m else None


def _teams(block):
    m = re.search(r'<span class="teams">(.*?)\s+vs\s+(.*?)</span>', block, re.S)
    if not m:
        return None, None
    clean = lambda s: unescape(re.sub(r"<[^>]+>", "", s)).strip()
    return clean(m.group(1)), clean(m.group(2))


def _house_blocked(block):
    """Drop cards the house rules forbid: reserves and draw-capped picks."""
    if 'data-draw-risk="1"' in block or "Draw risk:" in block:
        return True
    home, away = _teams(block)
    return bool(home and away and is_reserve_fixture(home, away))


def _agreement_state(block):
    """Read the 1X2 consensus tier from the summary banner.

    The banner carries an explicit ``data-1x2-agreement`` state.  Older runs
    made before that attribute existed still have the unambiguous wording, so
    recognise the two text forms as a fallback.  A card that only says
    ``Forebet agrees: ...`` is *not* assumed to be all-three — that is the
    ambiguous badge this state exists to replace.
    """
    state = _attr(block, "1x2-agreement")
    if state:
        return state
    plain = re.sub(r"<[^>]+>", " ", block).replace("&middot;", "·")
    if "Forebet agrees:" in plain and "Models agree:" in plain:
        return "all3"
    if "Models agree:" in plain and "Forebet differs:" in plain:
        return "models"
    return None


def _above_base(block):
    """True when the competition is measured above its own base rate.

    Prefers the explicit ``data-above-base`` attribute; falls back to the
    badge text for reports written before it existed.
    """
    state = _attr(block, "above-base")
    if state is not None:
        return state == "1"
    return "Above base rate:" in block


def _keep(block):
    if _house_blocked(block):
        return False
    if not _above_base(block):
        return False
    return _agreement_state(block) == "all3"


def main(src=None, dst=None):
    if src is None:
        src = Path(sys.argv[1]) if len(sys.argv) > 1 else PRED_DIR / "latest.html"
    else:
        src = Path(src)
    if dst is None:
        dst = Path(sys.argv[2]) if len(sys.argv) > 2 else PRED_DIR / "output.html"
    else:
        dst = Path(dst)
    if not src.exists():
        print(f"Source not found: {src}")
        sys.exit(1)

    html = src.read_text()
    card_starts = [(m.start(), m.group(1))
                   for m in re.finditer(r'<div class="card" data-match-id="([^"]*)"', html)]

    blocks = []
    for i, (start, fid) in enumerate(card_starts):
        end = (card_starts[i + 1][0] if i + 1 < len(card_starts)
               else _script_or_end(html, start))
        blocks.append(html[start:end])

    kept = [b for b in blocks if _keep(b)]
    print(f"Filtered {len(kept)}/{len(blocks)} cards")

    first_start = card_starts[0][0] if card_starts else 0
    head = html[:first_start]
    script_idx = _script_or_end(html, card_starts[-1][0]) if card_starts else len(html)
    tail = html[script_idx:]

    import datetime
    title = (f"Predictions (Filtered: above base rate + Poisson/ML/Forebet agree, "
             f"no draw-risk/reserve) — {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}")
    head = re.sub(r"<title>.*?</title>", f"<title>{title}</title>", head, count=1)

    banner = (
        f'<h1>Predictions Report (Filtered)</h1>\n'
        f'<p class="sub">Filtered output — {len(kept)} picks where the exact '
        f'competition is measured above its own base rate and Poisson, ML and '
        f'Forebet all agree on the 1X2 outcome, with draw-risk-capped and '
        f'reserve/youth fixtures removed. Generated from {src.name}.</p>\n'
        f'<div class="stats"><div class="stat">Picks <span>{len(kept)}</span></div></div>\n'
    )

    out = head + banner + "".join(kept) + "\n" + tail
    dst = stamped_path(dst)
    dst.write_text(out)
    print(f"Wrote {dst} ({len(out)} bytes)")
    return dst


if __name__ == "__main__":
    main()
