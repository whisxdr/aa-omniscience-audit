"""Open-weight subset of the frozen AA-Omniscience snapshot.

Descriptive only: 10 open-weight and 17 closed-weight models, no inference beyond
the census. Reads the frozen CSV; writes two tables to data/derived/.

    python code/analysis_openweight_subset.py

Outputs: data/derived/openweight_subset.csv, openweight_inversions.csv
"""
import csv
import itertools
import os
from statistics import median

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(ROOT, "data", "frozen", "aa_omniscience_2026-10-27.csv")
OUT = os.path.join(ROOT, "data", "derived")


def load():
    """Read the frozen CSV and derive the four outcome shares per model."""
    with open(CSV_PATH, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        c = float(r["accuracy"])
        oi = float(r["omniscience_index"])
        r["c"] = c
        r["i"] = c - oi / 100.0          # incorrect share
        r["a"] = 1.0 - float(r["attempt_rate"])
        r["p"] = 1.0 - r["c"] - r["i"] - r["a"]
        r["oi"] = oi
        r["hr"] = float(r["hallucination_rate"])
        r["open"] = r["is_open_weights"] == "True"
    return rows


def inversions(rows):
    """Pairs where A is more accurate, no higher absolute error, yet higher HR."""
    out = []
    for a, b in itertools.combinations(rows, 2):
        hi, lo = (a, b) if a["c"] >= b["c"] else (b, a)
        if hi["c"] == lo["c"]:
            continue
        if hi["i"] <= lo["i"] and hi["hr"] > lo["hr"]:
            out.append((hi["slug"], lo["slug"],
                        (hi["c"] - lo["c"]) * 100,
                        (hi["i"] - lo["i"]) * 100,
                        (hi["hr"] - lo["hr"]) * 100))
    return out


def spearman(xs, ys):
    """Spearman rho with average ranks for ties; nan when either side is constant."""
    def rank(v):
        s = sorted(range(len(v)), key=lambda k: v[k])
        r = [0.0] * len(v)
        i = 0
        while i < len(s):
            j = i
            while j + 1 < len(s) and v[s[j + 1]] == v[s[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1
            for k in range(i, j + 1):
                r[s[k]] = avg
            i = j + 1
        return r
    rx, ry = rank(xs), rank(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((rx[k] - mx) * (ry[k] - my) for k in range(n))
    dx = sum((rx[k] - mx) ** 2 for k in range(n)) ** 0.5
    dy = sum((ry[k] - my) ** 2 for k in range(n)) ** 0.5
    return num / (dx * dy) if dx and dy else float("nan")


def main():
    """Write the two open-weight tables and print the descriptive comparison."""
    rows = load()
    ow = [r for r in rows if r["open"]]
    cl = [r for r in rows if not r["open"]]

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "openweight_subset.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["slug", "creator", "is_open_weights", "parameters", "active_params",
                    "oi", "accuracy", "incorrect_i", "abstain_a", "partial_p", "hr"])
        for r in sorted(rows, key=lambda r: -r["oi"]):
            w.writerow([r["slug"], r["creator"], r["open"], r["parameters"],
                        r["active_params"], f"{r['oi']:.4f}", f"{r['c']:.6f}",
                        f"{r['i']:.6f}", f"{r['a']:.6f}", f"{r['p']:.6f}", f"{r['hr']:.6f}"])

    print(f"open-weight n = {len(ow)}   closed-weight n = {len(cl)}   total {len(rows)}\n")

    print("open-weight models, by Index")
    print(f"{'slug':30} {'OI':>7} {'acc':>6} "
          f"{'i':>6} {'HR':>6}")
    for r in sorted(ow, key=lambda r: -r["oi"]):
        print(f"{r['slug'][:30]:30} {r['oi']:7.2f} {r['c']*100:6.1f} "
              f"{r['i']*100:6.1f} {r['hr']*100:6.1f}")

    neg_ow = [r for r in ow if r["oi"] < 0]
    neg_cl = [r for r in cl if r["oi"] < 0]
    print(f"\nnegative Index: {len(neg_ow)}/{len(ow)} open-weight, {len(neg_cl)}/{len(cl)} closed")
    print("  open negatives:", [r["slug"] for r in neg_ow])
    print("  closed negatives:", [r["slug"] for r in neg_cl])

    inv_ow = inversions(ow)
    inv_cl = inversions(cl)
    inv_all = inversions(rows)
    n_ow = len(ow) * (len(ow) - 1) // 2
    n_cl = len(cl) * (len(cl) - 1) // 2
    print(f"\ninversions: open {len(inv_ow)}/{n_ow}, closed {len(inv_cl)}/{n_cl}, "
          f"all {len(inv_all)}/{len(rows)*(len(rows)-1)//2}")
    if inv_ow:
        d = sorted(x[4] for x in inv_ow)
        print(f"  open-weight median gap {median(d):.2f} pp, max {d[-1]:.2f} pp")

    for label, grp in (("open", ow), ("closed", cl), ("all", rows)):
        rho = spearman([r["c"] for r in grp], [r["hr"] for r in grp])
        print(f"rho(accuracy, HR) within {label:6}: {rho:+.3f}  (n={len(grp)})")

    with open(os.path.join(OUT, "openweight_inversions.csv"), "w",
              newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["more_accurate", "less_accurate", "d_accuracy_pp",
                    "d_incorrect_pp", "d_hr_pp"])
        for row in sorted(inv_ow, key=lambda x: -x[4]):
            w.writerow([row[0], row[1], f"{row[2]:.2f}", f"{row[3]:.2f}", f"{row[4]:.2f}"])


if __name__ == "__main__":
    main()
