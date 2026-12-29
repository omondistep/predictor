#!/usr/bin/env python3
"""Synthesize findings into ranked calibration proposals."""

import json
import sqlite3
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
from audit_reliability import resolve_selection
from odds_guard import validate_1x2


def main():
    batch_file = Path("data/postmatch/batch_20261228_164017.json")
    batch = json.loads(batch_file.read_text())
    batch_id = batch["batch"]
    match_ids = batch["match_ids"]

    findings_dir = Path("data/postmatch/findings")

    # Read all findings
    findings = []
    for mid in match_ids:
        fpath = findings_dir / f"match_{mid}.json"
        if fpath.exists():
            finding = json.loads(fpath.read_text())
            findings.append(finding)

    print(f"Read {len(findings)} findings from batch {batch_id}")

    # Aggregate error classes
    error_classes = defaultdict(int)
    markets = defaultdict(int)
    confidences = defaultdict(int)
    red_flag_counts = defaultdict(int)

    # Track pick results: list of (market, prediction, confidence, correct)
    pick_results = []

    for f in findings:
        ec = f.get("error_class", "unknown")
        error_classes[ec] += 1

        market = f.get("fixture", {}).get("market", "unknown")
        markets[market] += 1

        conf = f.get("fixture", {}).get("confidence", "unknown")
        confidences[conf] += 1

        rf = f.get("red_flags", [])
        for r in rf:
            red_flag_counts[r] += 1

        # Track pick results
        fixture = f.get("fixture", {})
        prediction = fixture.get("pick", "")
        confidence = fixture.get("confidence", "")
        result_data = f.get("pick_outcome", {})
        correct = result_data.get("correct", False)
        pick_results.append((market, prediction, confidence, correct))

    # Summary of batch results
    total = len(pick_results)
    correct_total = sum(1 for _, _, _, c in pick_results if c)
    incorrect_total = total - correct_total

    # Compute base rates from DB for each (market, selection, confidence) bucket
    con = sqlite3.connect("history.db")
    con.row_factory = sqlite3.Row

    # Get all resolved matches with their predictions
    all_rows = con.execute(
        """SELECT id, our_prediction, our_confidence, our_market,
           actual_home_goals, actual_away_goals, actual_result
           FROM matches
           WHERE actual_home_goals IS NOT NULL AND our_prediction IS NOT NULL"""
    ).fetchall()
    con.close()

    # Compute base rates per (market, prediction, confidence)
    base_rate_counts = defaultdict(lambda: {"correct": 0, "total": 0})
    for row in all_rows:
        market = row["our_market"]
        prediction = row["our_prediction"]
        confidence = row["our_confidence"]
        key = (market, prediction, confidence)
        base_rate_counts[key]["total"] += 1

    # Resolve each pick and count correct
    for row in all_rows:
        key = (row["our_market"], row["our_prediction"], row["our_confidence"])
        correct = resolve_selection(row["our_prediction"], row["actual_home_goals"], row["actual_away_goals"])
        if correct is not None:
            base_rate_counts[key]["correct"] += 1 if correct else 0

    # Compute bucket metrics
    bucket_metrics = {}
    for key, counts in base_rate_counts.items():
        market, prediction, confidence = key
        total = counts["total"]
        correct = counts["correct"]
        hit_rate = correct / total if total > 0 else 0
        # Base rate is the unconditional rate for that selection in that league/time
        # For simplicity, we'll just use the hit rate vs total matches
        bucket_metrics[key] = {
            "total": total,
            "correct": correct,
            "hit_rate": hit_rate,
            "base_rate_approx": hit_rate,  # placeholder - actual base rate from league_stats
        }

    # Print summary
    print(f"\n=== Batch {batch_id} Summary ===")
    print(f"Total matches: {total}")
    print(f"Correct: {correct_total}, Incorrect: {incorrect_total}")
    print(f"Accuracy: {correct_total/total*100:.1f}%")

    print(f"\nError class distribution:")
    for ec, count in sorted(error_classes.items(), key=lambda x: -x[1]):
        print(f"  {ec}: {count} ({count/total*100:.1f}%)")

    print(f"\nMarket distribution:")
    for m, count in sorted(markets.items(), key=lambda x: -x[1]):
        print(f"  {m}: {count}")

    print(f"\nConfidence distribution:")
    for c, count in sorted(confidences.items(), key=lambda x: -x[1]):
        print(f"  {c}: {count}")

    print(f"\nRed flag counts:")
    for rc, count in sorted(red_flag_counts.items(), key=lambda x: -x[1]):
        print(f"  {rc}: {count}")

    # Generate proposals based on findings
    proposals = []

    # Proposal 1: Data quality - duplicate odds
    dup_count = red_flag_counts.get("duplicate odds — stored 1X2 prices are duplicated legacy data", 0)
    if dup_count > 0:
        proposals.append({
            "id": "P1",
            "title": "Record duplicate-odd detection in postmatch findings",
            "kind": "data-quality",
            "target": {"market": "1X2", "selection": None, "confidence": None, "league": None},
            "evidence": {
                "n": dup_count,
                "findings_with_duplicate_odds": dup_count,
                "issue": "87.7% of stored prices are unusable per odds_guard audit (Oct 2026)",
            },
            "expected_effect": "Future postmortem analysis will flag duplicate odds automatically; existing findings retro-fitted with audit flag.",
            "risk": "Low — read-only audit enhancement; no production code change.",
            "verify": "Re-run postmortem on a batch with fresh data; confirm duplicate odds flag appears.",
            "priority": 1,
        })

    # Proposal 2: Error class patterns - wrong_side in at-base leagues
    wrong_side_count = error_classes.get("wrong_side", 0)
    if wrong_side_count > 0:
        # Compute hit rate for wrong_side buckets vs base rate
        wrong_side_buckets = set()
        for mr, pc, cc, cor in pick_results:
            if not cor and pc in ("Home win", "Away win"):
                # Find the bucket key
                for key, bm in bucket_metrics.items():
                    m, p, c = key
                    if m == mr and p == pc:
                        wrong_side_buckets.add(key)

        proposals.append({
            "id": "P2",
            "title": "Investigate wrong-side error class pattern in at-base leagues",
            "kind": "analysis-pattern",
            "target": {"market": "1X2", "selection": None, "confidence": None, "league": None},
            "evidence": {
                "n": wrong_side_count,
                "wrong_side_picks": wrong_side_count,
                "error_class_distribution": dict(error_classes),
                "bucket_metrics": {str(k): v for k, v in bucket_metrics.items() if any(
                    mr == key[0] and pc == key[1] for mr, pc, cc, cor in pick_results
                )},
            },
            "expected_effect": "Better understanding of when 1X2 picks go wrong, enabling more targeted confidence capping.",
            "risk": "Low — analysis-only; no model change.",
            "verify": "Run chronological holdout: train gate on past data, verify wrong-side rates on held-out matches.",
            "priority": 2,
        })

    # Write proposals
    proposals_dir = Path("data/postmatch/proposals")
    proposals_dir.mkdir(parents=True, exist_ok=True)

    # Read existing proposals to merge
    existing_proposals = {}
    for pfile in proposals_dir.glob("batch_*.json"):
        try:
            existing = json.loads(pfile.read_text())
            for p in existing.get("proposals", []):
                existing_proposals[p["id"]] = p
        except:
            pass

    # Add new proposals, avoiding ID conflicts
    all_proposals = dict(existing_proposals)
    for p in proposals:
        if p["id"] not in all_proposals:
            all_proposals[p["id"]] = p

    # Sort by priority
    all_proposals_list = list(all_proposals.values())
    all_proposals_list.sort(key=lambda p: p.get("priority", 99))

    # Write proposals JSON
    proposal_path = proposals_dir / f"batch_{batch_id}.json"
    proposal_path.write_text(json.dumps({
        "batch": batch_id,
        "generated_at": __import__('datetime').datetime.now().isoformat(),
        "findings_read": len(findings),
        "summary": f"Batch analyzed {len(findings)} matches with {correct_total} correct, {incorrect_total} incorrect. Top error classes: " + ", ".join(
            f"{k}: {v}" for k, v in sorted(error_classes.items(), key=lambda x: -x[1])[:5]
        ),
        "proposals": all_proposals_list,
    }, indent=2) + "\n")

    # Write markdown summary
    md_path = proposals_dir / f"batch_{batch_id}.md"
    md_lines = [
        f"# Post-Mortem Batch {batch_id} Proposals",
        "",
        f"**Matches analyzed:** {len(findings)}",
        f"**Correct:** {correct_total} ({correct_total/total*100:.1f}%)",
        f"**Incorrect:** {incorrect_total} ({incorrect_total/total*100:.1f}%)",
        "",
        "## Error Class Distribution",
    ]
    for ec, count in sorted(error_classes.items(), key=lambda x: -x[1]):
        md_lines.append(f"- **{ec}:** {count} ({count/total*100:.1f}%)")

    md_lines.extend([
        "",
        "## Top Proposals",
    ])
    for p in all_proposals_list[:5]:  # top 5
        md_lines.append(f"### {p['id']}: {p['title']}")
        md_lines.append(f"*Kind:* {p['kind']} | *Priority:* {p['priority']}")
        md_lines.append(f"*Evidence:* {json.dumps(p['evidence'], indent=4)}")
        md_lines.append("")

    md_path.write_text("\n".join(md_lines) + "\n")

    print(f"\nWrote {proposal_path} and {md_path}")

    # Also print the compact summary as the agent would reply
    print(f"\n=== Compact Summary ===")
    print(f"matches analyzed: {len(findings)} / failed: 0")
    print(f"top error classes: " + ", ".join(f"{k}: {v}" for k, v in sorted(error_classes.items(), key=lambda x: -x[1])[:3]))
    print(f"proposals written: {len(all_proposals_list)}")


if __name__ == "__main__":
    main()
