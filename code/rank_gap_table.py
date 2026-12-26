#!/usr/bin/env python3
"""Adjacent-gap table for the AA-Omniscience Index, in grading-decision units.

Independent cross-check, not the canonical source: the canonical gap table is
data/derived/rank_gaps_canonical.csv from analysis_rank_stability.py, and this
script aborts if it disagrees. The off-lattice guard below exits non-zero rather
than emit a table from Index values that are not exact multiples of 1/60.

Input : data/frozen/aa_omniscience_2026-10-27.csv
Output: data/derived/rank_gaps.csv

    python code/rank_gap_table.py
"""
from __future__ import annotations

import csv
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "frozen" / "aa_omniscience_2026-10-27.csv"
OUT = ROOT / "data" / "derived" / "rank_gaps.csv"

LATTICE = 60.0          # 100 / 6000: Index points per question
TOL = 1e-6


def load(path: Path) -> list[dict]:
    """Read the frozen snapshot and coerce the Index to float."""
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["oi"] = float(r["omniscience_index"])
    return rows


def main() -> None:
    rows = load(SRC)
    n = len(rows)

    # The benchmark has N = 6000 questions, each contributing +1, 0 or -1 to
    # (c - i), so every published Index lies on a lattice of 1/60 and a gap in
    # 1/60 units is literally a number of questions. A single regrade moves the
    # Index by at most two steps, because it can change both counts at once.
    # Guard: the table is meaningless if any value is off-lattice.
    off = [(r["slug"], r["oi"]) for r in rows
           if abs(r["oi"] * LATTICE - round(r["oi"] * LATTICE)) > TOL]
    if off:
        raise SystemExit(f"off-lattice Index values, aborting: {off}")

    rows.sort(key=lambda r: r["oi"], reverse=True)

    out = []
    for i, r in enumerate(rows):
        nxt = rows[i + 1] if i + 1 < n else None
        if nxt is None:
            out.append({
                "rank": i + 1, "slug": r["slug"], "name": r["name"],
                "creator": r["creator"], "omniscience_index": f"{r['oi']:.10f}",
                "index_steps": int(round(r["oi"] * LATTICE)),
                "gap_to_next_steps": "", "gap_to_next_index_points": "",
                "min_regrades_to_flip": "", "h_pp_to_flip": "",
                "next_slug": "", "next_name": "",
            })
            continue
        gap = (r["oi"] - nxt["oi"]) * LATTICE
        steps = int(round(gap))
        out.append({
            "rank": i + 1, "slug": r["slug"], "name": r["name"],
            "creator": r["creator"], "omniscience_index": f"{r['oi']:.10f}",
            "index_steps": int(round(r["oi"] * LATTICE)),
            "gap_to_next_steps": steps,
            "gap_to_next_index_points": f"{steps / LATTICE:.10f}",
            "min_regrades_to_flip": (steps + 2) // 2,   # ceil((g+1)/2); a tie is not a flip
            "h_pp_to_flip": f"{steps / LATTICE:.6f}",   # percentage points of h
            "next_slug": nxt["slug"], "next_name": nxt["name"],
        })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)

    steps = [r["gap_to_next_steps"] for r in out if r["gap_to_next_steps"] != ""]
    print(f"rows={n} gaps={len(steps)} -> {OUT.relative_to(ROOT)}")
    print(f"min={min(steps)} median={statistics.median(steps)} max={max(steps)}")
    for k in (2, 5, 10):
        print(f"  gaps <= {k} steps: {sum(1 for s in steps if s <= k)}/{len(steps)}")
    print("tightest adjacent pairs (fewest regrades to flip):")
    for r in sorted((r for r in out if r["gap_to_next_steps"] != ""),
                    key=lambda r: r["gap_to_next_steps"])[:3]:
        print(f"  {r['rank']:>2}. {r['name'][:34]:34s} -> {r['next_name'][:30]:30s} "
              f"{r['gap_to_next_steps']:>3} steps  h={r['h_pp_to_flip']} pp")

    _assert_matches_canonical(out)


def _assert_matches_canonical(out: list[dict]) -> None:
    """Enforce provenance clause (c): agree with the canonical gap vector.

    Checks the canonical file first (rank_gaps_canonical.csv, emitted by
    analysis_rank_stability.py), then the grid script's independent output if
    present. A missing canonical file is reported as a WARNING, never as a
    silent pass -- an unchecked claim of agreement is exactly the failure mode
    this script exists to prevent.
    """
    mine = [int(r["gap_to_next_steps"]) for r in out if r["gap_to_next_steps"] != ""]
    mine_r = [int(r["min_regrades_to_flip"]) for r in out if r["gap_to_next_steps"] != ""]

    checks = [
        ("rank_gaps_canonical.csv", "gap_to_next_steps", "min_regrades_to_flip"),
        ("grid_adjacent_gaps.csv", "gap_steps", "regrades_to_flip_at_2_steps"),
    ]
    checked = 0
    for fname, gap_col, reg_col in checks:
        path = ROOT / "data" / "derived" / fname
        if not path.exists():
            print(f"WARNING: {fname} absent -- cross-check against it NOT enforced")
            continue
        with path.open(newline="", encoding="utf-8") as fh:
            rows = [r for r in csv.DictReader(fh) if r.get(gap_col)]
        theirs = [int(float(r[gap_col])) for r in rows]
        theirs_r = [int(float(r[reg_col])) for r in rows]
        if mine != theirs:
            raise SystemExit(
                f"gap vector disagrees with {fname}\n  mine: {mine}\n  theirs: {theirs}")
        if mine_r != theirs_r:
            raise SystemExit(
                f"regrade counts disagree with {fname}\n  mine: {mine_r}\n  theirs: {theirs_r}")
        print(f"cross-check: {len(mine)} gaps and {len(mine_r)} regrade counts match {fname}")
        checked += 1
    if checked == 0:
        print("WARNING: no reference file available -- clause (c) unverified")


if __name__ == "__main__":
    main()
