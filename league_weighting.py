"""Per-league sample weighting for ML retraining.

``load_training_data()`` already gives recent matches a larger sample weight
(time decay; history.db rows get a 2.5x base because they carry richer
features).  This module adds a league-performance adjustment on top: every
training row carries the league it belongs to, and that league's measured
grade — reliable / at_base / weak / unknown, via
``league_stats.reliability_factor`` — sets a multiplicative factor:

* reliable / at_base -> 1.0 (league proven at its own base rate)
* weak / unknown     -> 0.7 (house damping rule: unknown is not proven)

So rows from weak or unmeasured leagues are down-weighted relative to
strong ones.  Unlabelled rows keep weight 1.0.
"""

from __future__ import annotations

import numpy as np

from league_stats import reliability_factor

_UNKNOWN_FACTOR = 0.7

# label -> (factor, grade); populated lazily via league_performance().
_perf_cache: dict = {}


def row_league_label(row) -> str | None:
    """Extract a league label from a training row.

    DB rows carry the match's ``league``; game records may carry
    ``league`` / ``competition`` / ``league_name``.
    """
    if not isinstance(row, dict):
        return None
    for key in ("league", "competition", "league_name"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def league_performance(label: str | None) -> tuple[float, str]:
    """Return (factor, grade) for a league label.

    (1.0, "none") for no label; unmeasured leagues are cautious at 0.7
    (an unknown league is not proven).
    """
    if not label:
        return (1.0, "none")
    if label not in _perf_cache:
        try:
            factor, grade = reliability_factor(label)
            _perf_cache[label] = (float(factor), grade)
        except Exception:
            _perf_cache[label] = (_UNKNOWN_FACTOR, "unknown")
    return _perf_cache[label]


def league_factor(label: str | None) -> float:
    """Allocation factor for a league from its measured performance."""
    return league_performance(label)[0]


def apply_league_weights(weights, labels) -> np.ndarray:
    """Multiply each sample weight by its row's league factor.

    ``weights`` and ``labels`` are parallel sequences (one entry per
    training row). Rows without a league label keep their weight.
    """
    w = np.array(weights, dtype=np.float64)
    for i, label in enumerate(labels):
        if label:
            w[i] *= league_factor(label)
    return w


def league_weight_report(labels, weights) -> dict:
    """Per-league allocation summary.

    ``labels`` and ``weights`` are parallel (weights are the final,
    league-adjusted sample weights). Returns {label-or-None: summary} in
    first-seen order, where each summary has n, factor, grade,
    adjusted_weight (sum of the final weights) and base_weight
    (adjusted / factor, i.e. the pre-league-adjustment weights).
    """
    groups: dict = {}
    order: list = []
    for label, w in zip(labels, weights):
        key = label if label else None
        if key not in groups:
            groups[key] = {"n": 0, "adjusted_weight": 0.0}
            order.append(key)
        groups[key]["n"] += 1
        groups[key]["adjusted_weight"] += float(w)
    out: dict = {}
    for key in order:
        n = groups[key]["n"]
        adjusted = groups[key]["adjusted_weight"]
        if key:
            factor, grade = league_performance(key)
        else:
            factor, grade = 1.0, "none"
        base = adjusted / factor if factor else 0.0
        out[key] = {
            "n": n,
            "factor": round(factor, 3),
            "grade": grade,
            "adjusted_weight": round(adjusted, 4),
            "base_weight": round(base, 4),
        }
    return out


def print_league_weight_report(labels, weights,
                               title="League sample weighting (retraining)") -> None:
    """Print the per-league weight allocation as a table.

    Measured leagues (grade != unknown) are listed individually; all
    unmeasured leagues are lumped into one summary row.
    """
    rep = league_weight_report(labels, weights)
    print(title)
    if not rep:
        print("  no training rows")
        return
    measured = {k: v for k, v in rep.items() if v["grade"] != "unknown"}
    unmeasured = {k: v for k, v in rep.items() if v["grade"] == "unknown"}
    header = f"{'league':<45} {'n':>6} {'grade':<12} {'factor':>6} {'base_w':>10} {'adj_w':>10}"
    print(header)
    print("-" * len(header))
    for key in measured:
        r = measured[key]
        k = key if key is not None else "none"
        print(f"{k:<45} {r['n']:>6} {r['grade']:<12} {r['factor']:>6} "
              f"{r['base_weight']:>10.4f} {r['adjusted_weight']:>10.4f}")
    if unmeasured:
        n = sum(v["n"] for v in unmeasured.values())
        base = sum(v["base_weight"] for v in unmeasured.values())
        adj = sum(v["adjusted_weight"] for v in unmeasured.values())
        print(f"{'(unmeasured leagues)':<45} {n:>6} {'unknown':<12} {0.7:>6} "
              f"{base:>10.4f} {adj:>10.4f}")


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(
        description="Report per-league sample weights for ML retraining")
    parser.add_argument("--report", action="store_true",
                        help="print the per-league weight allocation "
                             "for the current training set")
    args = parser.parse_args(argv)
    if not args.report:
        parser.print_help()
        return

    # Import here: ml_model imports this module, so a top-level import
    # would be circular.
    import ml_model

    result = ml_model.load_training_data(
        with_weights=True, with_league_labels=True)
    _X, _y1, _y2, _yb, _y15, _y35, sw, _dates, labels = result
    if sw is None:
        if not labels:
            print("no training rows")
            return
        import numpy as np
        sw = np.ones(len(labels))
    if len(labels) != len(sw):
        raise ValueError("sample weights and labels are misaligned")
    print_league_weight_report(labels, sw)


if __name__ == "__main__":
    main()
