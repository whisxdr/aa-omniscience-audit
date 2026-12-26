"""Inversion census and diagnostics for each normalisation of the incorrect-answer count.

Reads data/derived/model_metrics.csv and the frozen snapshot; writes
data/derived/comparator_inversions.csv (five counts) and comparator_diagnostics.csv
(ranges, the partial-share swing, and rho between the published rate and i/(1-a)).

    python code/comparator_inversions.py

A pair is eligible when one model is more accurate and no more wrong; a measure
inverts when it places that model worse.
"""
import csv
import itertools
import os
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS = os.path.join(ROOT, "data", "derived", "model_metrics.csv")
FROZEN = os.path.join(ROOT, "data", "frozen", "aa_omniscience_2026-10-27.csv")
OUT_COUNTS = os.path.join(ROOT, "data", "derived", "comparator_inversions.csv")
OUT_DIAG = os.path.join(ROOT, "data", "derived", "comparator_diagnostics.csv")


def load():
    """Read the frozen snapshot and the derived metrics, keyed by slug."""
    with open(FROZEN, encoding="utf-8") as f:
        hr = {r["slug"]: float(r["hallucination_rate"]) for r in csv.DictReader(f)}
    with open(METRICS, encoding="utf-8") as f:
        return {
            r["slug"]: dict(
                c=float(r["c"]), i=float(r["i"]), a=float(r["a"]), p=float(r["p"]),
                HR=hr[r["slug"]],
            )
            for r in csv.DictReader(f)
        }


def scores(m):
    """Each returns a 'higher is worse' score, so one criterion serves all five."""
    return {
        "published  i/(1-c)": m["HR"],
        "attempts   i/(1-a)": m["i"] / (1 - m["a"]) if (1 - m["a"]) > 1e-12 else float("nan"),
        "literal    i/(p+i)": (m["i"] / (m["p"] + m["i"])
                               if (m["p"] + m["i"]) > 1e-12 else float("nan")),
        "absolute   i": m["i"],
        "index      OI (lower worse)": -float(m["c"] - m["i"]),
    }


def spearman(xs, ys):
    """Spearman rho with average ranks for ties; nan if either side is constant."""
    def rank(v):
        order = sorted(range(len(v)), key=lambda k: v[k])
        r = [0.0] * len(v)
        k = 0
        while k < len(order):
            j = k
            while j + 1 < len(order) and v[order[j + 1]] == v[order[k]]:
                j += 1
            avg = (k + j) / 2.0 + 1
            for t in range(k, j + 1):
                r[order[t]] = avg
            k = j + 1
        return r

    rx, ry = rank(xs), rank(ys)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


def main():
    """Write the count table and the diagnostics, and print both."""
    M = load()
    slugs = sorted(M)
    eligible = []
    # combinations yields each pair once in list order, so orient by accuracy
    # before testing; otherwise the criterion is checked in one direction only.
    for x, y in itertools.combinations(slugs, 2):
        A, B = (x, y) if M[x]["c"] > M[y]["c"] else (y, x)
        if M[A]["c"] > M[B]["c"] and M[A]["i"] <= M[B]["i"]:
            eligible.append((A, B))

    names = list(scores(M[slugs[0]]).keys())
    counts = []
    for name in names:
        n = sum(1 for A, B in eligible if scores(M[A])[name] > scores(M[B])[name])
        counts.append((name, n, len(eligible)))
    with open(OUT_COUNTS, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["measure", "inversions", "eligible_pairs", "share"])
        for name, n, tot in counts:
            w.writerow([name, n, tot, f"{n/tot:.4f}"])

    # --- diagnostics -------------------------------------------------------
    pmin = min(m["p"] for m in M.values())
    pmax = max(m["p"] for m in M.values())
    lit = [M[s]["i"] / (M[s]["p"] + M[s]["i"]) for s in slugs]

    def a_after(s, p):
        """Abstention share implied by substituting the partial share p.

        a = 1 - c - i - p, so changing p changes a; carrying the observed a
        would score the pair on a row that never existed.
        """
        return 1 - M[s]["c"] - M[s]["i"] - p

    feasible = [
        (A, B) for A, B in eligible
        if a_after(A, pmin) >= -1e-12 and a_after(B, pmax) >= -1e-12
    ]

    def att(s, p):
        return M[s]["i"] / (M[s]["c"] + M[s]["i"] + p)

    def literal(s, p):
        return M[s]["i"] / (p + M[s]["i"])

    swing_att = sum(1 for A, B in feasible if att(A, pmin) > att(B, pmax))
    swing_lit = sum(1 for A, B in feasible if literal(A, pmin) > literal(B, pmax))

    rho_att = spearman(
        [M[s]["HR"] for s in slugs],
        [M[s]["i"] / (1 - M[s]["a"]) for s in slugs],
    )

    def full(x):
        return repr(float(x))

    rows = [
        ("min_published_HR", full(min(m["HR"] for m in M.values())),
         "lowest published hallucination rate among the 27 models"),
        ("p_range_low", full(pmin), "minimum observed partial share p"),
        ("p_range_high", full(pmax), "maximum observed partial share p"),
        ("i_over_p_plus_i_min", full(min(lit)), "minimum of i/(p+i)"),
        ("i_over_p_plus_i_median", full(statistics.median(lit)), "median of i/(p+i)"),
        ("i_over_p_plus_i_max", full(max(lit)), "maximum of i/(p+i)"),
        ("swing_base_feasible", str(len(feasible)),
         "eligible pairs whose substitution leaves abstention share >= 0"),
        ("swing_attempts_inversions", str(swing_att),
         "inversions of i/(1-a) under the swing (more accurate model at p_min, "
         "less accurate at p_max)"),
        ("swing_literal_inversions", str(swing_lit),
         "inversions of i/(p+i) under the same swing; NOT the quantity in the row above"),
        ("rho_HR_attempts", full(rho_att),
         "Spearman correlation between the published rate and i/(1-a)"),
    ]
    with open(OUT_DIAG, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["quantity", "value", "definition"])
        w.writerows(rows)

    print(f"\nwritten -> {os.path.relpath(OUT_COUNTS, ROOT)}, "
          f"{os.path.relpath(OUT_DIAG, ROOT)}")


if __name__ == "__main__":
    main()
