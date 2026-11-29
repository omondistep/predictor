#!/usr/bin/env python3
"""Filter predictions/latest_<ts>.html into predictions/agreement_<ts>.html.

Keeps cards with a 1X2 consensus, in the two tiers requested:

  - ALL3:   Poisson, ML and Forebet all pick the same 1X2 outcome
  - MODELS: Poisson and ML agree, but Forebet differs

The states come from `data-1x2-agreement` on the combined summary banner, not
from matching display text, so wording/colour changes cannot silently break the
filter. House-blocked fixtures (reserve/youth and draw-risk-capped picks) are
removed.

Usage:
    python scripts/filter_agreement.py [latest.html] [agreement.html]
Defaults to predictions/latest_<latest timestamp>.html -> predictions/agreement.html.
"""
import datetime
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from report_paths import stamped_path
from scripts.filter_output import _house_blocked

PRED_DIR = Path(__file__).resolve().parent.parent / "predictions"


def _latest_card_file():
    cards = sorted(PRED_DIR.glob("latest_*.html"))
    return cards[-1] if cards else PRED_DIR / "latest.html"


def _agreement_state(block):
    """Read the consensus tier from the banner, with a text fallback.

    The banner now carries an explicit `data-1x2-agreement` state. Older runs
    made before that attribute existed still have the new wording, so recognise
    the two unambiguous text forms as well. A card that only says
    ``Forebet agrees: ...`` is *not* assumed to be all-three — that was the old,
    ambiguous badge this filter exists to replace.
    """
    m = re.search(r'data-1x2-agreement="([^"]+)"', block)
    if m:
        return m.group(1)
    plain = re.sub(r"<[^>]+>", " ", block)
    plain = plain.replace("&middot;", "·")
    if "Forebet agrees:" in plain and "Models agree:" in plain:
        return "all3"
    if "Models agree:" in plain and "Forebet differs:" in plain:
        return "models"
    return None


def main(src=None, dst=None, allowed=None):
    if src is None:
        src = Path(sys.argv[1]) if len(sys.argv) > 1 else _latest_card_file()
    else:
        src = Path(src)
    if dst is None:
        dst = Path(sys.argv[2]) if len(sys.argv) > 2 else PRED_DIR / "agreement.html"
    else:
        dst = Path(dst)
    allowed = set(allowed or ("all3", "models"))
    if not src.exists():
        print(f"Source not found: {src}")
        sys.exit(1)

    html = src.read_text()
    card_starts = [(m.start(), m.group(1))
                   for m in re.finditer(r'<div class="card" data-match-id="([^"]*)"', html)]

    blocks = []
    for i, (start, fid) in enumerate(card_starts):
        end = card_starts[i + 1][0] if i + 1 < len(card_starts) else html.find("<script>", start)
        blocks.append(html[start:end])

    kept = []
    counts = {"all3": 0, "models": 0, "blocked": 0}
    for b in blocks:
        state = _agreement_state(b)
        if state not in allowed or _house_blocked(b):
            if state in counts and _house_blocked(b):
                counts["blocked"] += 1
            continue
        counts[state] += 1
        kept.append(b)
    print(f"Filtered {len(kept)}/{len(blocks)} cards "
          f"(all3={counts['all3']}, models={counts['models']}, "
          f"house-blocked={counts['blocked']})")

    first_start = card_starts[0][0] if card_starts else 0
    head = html[:first_start]
    script_idx = html.find("<script>", card_starts[-1][0]) if card_starts else len(html)
    tail = html[script_idx:]

    title = (f"Predictions (Consensus: all three agree or Poisson + ML agree) — "
             f"{datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}")
    head = re.sub(r"<title>.*?</title>", f"<title>{title}</title>", head, count=1)

    banner = (
        '<h1>Predictions Report (Consensus filter)</h1>\n'
        f'<p class="sub">Consensus picks — {len(kept)} cards: '
        f'{counts["all3"]} with all three sources agreeing, '
        f'{counts["models"]} where Poisson + ML agree and Forebet differs. '
        'Reserve/youth and draw-risk-capped fixtures removed. '
        f'Generated from {src.name}.</p>\n'
        f'<div class="stats"><div class="stat">Picks <span>{len(kept)}</span></div></div>\n'
    )

    out = head + banner + "".join(kept) + "\n" + tail
    dst = stamped_path(dst)
    dst.write_text(out)
    print(f"Wrote {dst} ({len(out)} bytes)")
    return dst


if __name__ == "__main__":
    main()
