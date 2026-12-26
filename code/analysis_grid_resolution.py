#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Adjacent-model resolution of the Index grid, in grading decisions.

Post-hoc robustness analysis, not part of the pre-registered confirmatory set.
Three noise models are kept separate because they are routinely conflated: grid
or regrade (deterministic), rule shift under a hedged-but-correct answer (also
deterministic, but the hedging rate is unobservable), and question sampling (an
assumption, and the only one that decides whether a gap is distinguishable
rather than merely different). Reporting the first as if it settled the third is
the error this script exists to prevent.

Input  : data/frozen/aa_omniscience_2026-10-27.csv
Output : data/derived/grid_*.csv, data/derived/grid_tables_for_docs.md

    python code/analysis_grid_resolution.py
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CSV = os.path.join(ROOT, "data", "frozen", "aa_omniscience_2026-10-27.csv")
OUT = os.path.join(ROOT, "data", "derived")
os.makedirs(OUT, exist_ok=True)

N_ITEMS = 6000          # benchmark size, from the source paper
STEP = 100.0 / N_ITEMS  # 1/60 percentage point = 1 grading decision of Index
Z95 = 1.959963984540054

df = pd.read_csv(CSV)
N = len(df)
df["c"] = df["accuracy"].astype(float)
df["i"] = df["c"] - df["omniscience_index"].astype(float) / 100.0
df["a"] = 1.0 - df["attempt_rate"].astype(float)
df["p"] = 1.0 - df["c"] - df["i"] - df["a"]
df["OI"] = 100.0 * (df["c"] - df["i"])
df["HR"] = df["i"] / (1.0 - df["c"])

# --------------------------------------------------------------------------
# 1. Integrality of the grid
# --------------------------------------------------------------------------
net = df["OI"] * N_ITEMS / 100.0          # = OI / STEP, in grading decisions
resid = np.abs(net - np.round(net))
n_exceptions = int((resid > 1e-6).sum())

integrality = pd.DataFrame([{
    "n_models": N,
    "n_items": N_ITEMS,
    "step_size_pp": STEP,
    "max_abs_deviation_from_integer": float(resid.max()),
    "n_exceptions": n_exceptions,
    "tolerance": 1e-6,
    "interpretation": "OI*6000/100 is an integer for every model -> Index lives on a 1/60 pp grid",
}])
integrality.to_csv(os.path.join(OUT, "grid_integrality.csv"), index=False)

df["net_decisions"] = np.round(net).astype(int)

# --------------------------------------------------------------------------
# 2. Adjacent-rank gaps, ordered by leaderboard position (rank 1 = best)
# --------------------------------------------------------------------------
s = df.sort_values("OI", ascending=False).reset_index(drop=True)
s["rank"] = np.arange(1, N + 1)

gaps = []
for k in range(N - 1):
    a, b = s.iloc[k], s.iloc[k + 1]
    gaps.append({
        "rank_upper": int(a["rank"]),
        "model_upper": a["slug"],
        "model_lower": b["slug"],
        "OI_upper": a["OI"],
        "OI_lower": b["OI"],
        "gap_steps": int(a["net_decisions"] - b["net_decisions"]),
        "gap_pp": float(a["OI"] - b["OI"]),
        "h_diff_pp_to_flip": float((a["net_decisions"] - b["net_decisions"]) / (N_ITEMS / 100.0)),
        "regrades_to_flip_at_2_steps": int(
            np.ceil(((a["net_decisions"] - b["net_decisions"]) + 1) / 2)),
    })
g = pd.DataFrame(gaps)
g.to_csv(os.path.join(OUT, "grid_adjacent_gaps.csv"), index=False)

# --------------------------------------------------------------------------
# 3. Sampling resolution (C). Multinomial SE of OI, and of HR via delta method.
#    [H] assumes the 6000 items are exchangeable draws from the target domain.
# --------------------------------------------------------------------------
var_c = df["c"] * (1 - df["c"]) / N_ITEMS
var_i = df["i"] * (1 - df["i"]) / N_ITEMS
cov_ci = -df["c"] * df["i"] / N_ITEMS
var_oi = 100.0 ** 2 * (var_c + var_i - 2 * cov_ci)
df["se_OI_pp"] = np.sqrt(var_oi)
df["se_OI_steps"] = df["se_OI_pp"] / STEP

d_hr_di = 1.0 / (1.0 - df["c"])
d_hr_dc = df["i"] / (1.0 - df["c"]) ** 2
var_hr = (d_hr_di ** 2) * var_i + (d_hr_dc ** 2) * var_c + 2 * d_hr_di * d_hr_dc * cov_ci
df["se_HR_pp"] = 100.0 * np.sqrt(var_hr)

se_map = dict(zip(df["slug"], df["se_OI_steps"]))

g["se_combined_steps"] = [
    float(np.hypot(se_map[a], se_map[b]))
    for a, b in zip(g["model_upper"], g["model_lower"])
]
g["gap_over_se"] = g["gap_steps"] / g["se_combined_steps"]
g["distinguishable_95"] = g["gap_over_se"] > Z95
g.to_csv(os.path.join(OUT, "grid_adjacent_gaps.csv"), index=False)

# Defensive: this script and analysis_rank_stability.py must agree on the gap
# vector, or one of them is wrong. analysis_rank_stability.py is canonical.
# A check that silently skips is worse than no check: it reports success. So a
# missing canonical file prints an explicit NOT-RUN warning rather than passing.
_canon = os.path.join(OUT, "rank_gaps_canonical.csv")
if os.path.exists(_canon):
    _c = pd.read_csv(_canon).dropna(subset=["gap_to_next_steps"])
    assert list(_c["gap_to_next_steps"].astype(int)) == list(g["gap_steps"].astype(int)), \
        "gap vector disagrees with canonical rank_gaps_canonical.csv"
    assert list(_c["min_regrades_to_flip"].astype(int)) == \
        list(g["regrades_to_flip_at_2_steps"].astype(int)), "regrade counts disagree with canonical"
    print("cross-check: gap vector and regrade counts match rank_gaps_canonical.csv (canonical)")
else:
    print("cross-check NOT RUN: data/derived/rank_gaps_canonical.csv is missing. "
          "Run code/analysis_rank_stability.py first. This is not a pass.")

n_dist = int(g["distinguishable_95"].sum())
n_indist = int((~g["distinguishable_95"]).sum())

se_tbl = df[["slug", "c", "i", "OI", "se_OI_pp", "se_OI_steps", "se_HR_pp"]].copy()
se_tbl = se_tbl.sort_values("OI", ascending=False)
se_tbl.to_csv(os.path.join(OUT, "grid_standard_errors.csv"), index=False)

# --------------------------------------------------------------------------
# 4. Does the inversion census survive? Rebuild it and express each gap in SEs.
# --------------------------------------------------------------------------
rows = []
for a_i in range(N):
    for b_i in range(a_i + 1, N):
        A, Bm = df.iloc[a_i], df.iloc[b_i]
        if A["c"] > Bm["c"]:
            hi, lo = A, Bm
        elif Bm["c"] > A["c"]:
            hi, lo = Bm, A
        else:
            continue
        if (hi["i"] <= lo["i"]) and (hi["HR"] > lo["HR"]):
            se_d = float(np.hypot(hi["se_HR_pp"], lo["se_HR_pp"]))
            rows.append({
                "more_accurate": hi["slug"], "less_accurate": lo["slug"],
                "d_c_pp": 100 * (hi["c"] - lo["c"]),
                "d_i_pp": 100 * (hi["i"] - lo["i"]),
                "d_HR_pp": 100 * (hi["HR"] - lo["HR"]),
                "se_d_HR_pp": se_d,
                "d_HR_over_se": 100 * (hi["HR"] - lo["HR"]) / se_d if se_d > 0 else np.nan,
            })
inv = pd.DataFrame(rows)
inv["d_HR_steps"] = inv["d_HR_pp"] / STEP
inv = inv.sort_values("d_HR_pp", ascending=False).reset_index(drop=True)
inv.to_csv(os.path.join(OUT, "grid_inversion_se.csv"), index=False)

inv_robust = pd.DataFrame([{
    "n_inversions": int(len(inv)),
    "median_d_HR_pp": float(inv["d_HR_pp"].median()),
    "median_d_HR_steps": float(inv["d_HR_steps"].median()),
    "min_d_HR_pp": float(inv["d_HR_pp"].min()),
    "median_d_HR_over_se": float(inv["d_HR_over_se"].median()),
    "min_d_HR_over_se": float(inv["d_HR_over_se"].min()),
    "n_survive_95": int((inv["d_HR_over_se"] > Z95).sum()),
    "share_survive_95": float((inv["d_HR_over_se"] > Z95).mean()),
}])
inv_robust.to_csv(os.path.join(OUT, "grid_inversion_robustness.csv"), index=False)

# --------------------------------------------------------------------------
# 5. Markdown tables for the paper
# --------------------------------------------------------------------------


def md(header, rows_, align=None):
    align = align or ["---"] * len(header)
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    for r in rows_:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


P = []
P.append("<!-- GENERATED by code/analysis_grid_resolution.py — do not edit by hand -->\n")

P.append("### G1. Grid integrality\n")
P.append(md(["quantity", "value"],
            [["models", N], ["items", N_ITEMS],
             ["step size (pp)", f"{STEP:.6f}"],
             ["max &#124;OI·6000/100 − round(·)&#124;", f"{resid.max():.3e}"],
             ["exceptions (tol 1e-6)", n_exceptions]],
            ["---", "---:"]))

P.append("\n### G2. Adjacent-rank gaps, by leaderboard position\n")
P.append(md(["gap size", "value", "note"],
            [["minimum (steps)", int(g["gap_steps"].min()),
              f"ranks {int(g.loc[g['gap_steps'].idxmin(),'rank_upper'])}–"
              f"{int(g.loc[g['gap_steps'].idxmin(),'rank_upper'])+1}"],
             ["median (steps)", f"{g['gap_steps'].median():.0f}",
              "half the table is finer than this"],
             ["maximum (steps)", int(g["gap_steps"].max()), "rank 5–6"],
             ["gaps ≤ 2 steps", int((g["gap_steps"] <= 2).sum()), "a single regrade would tie it"],
             ["gaps ≤ 5 steps", int((g["gap_steps"] <= 5).sum()), "a handful of regrades"],
             ["gaps ≤ 20 steps", int((g["gap_steps"] <= 20).sum()), ""]],
            ["---", "---:", "---"]))

P.append("\n### G3. Ten smallest adjacent gaps\n")
P.append(md(["rank", "upper model", "lower model", "gap (steps)", "gap (pp)",
             "h diff to flip (pp)", "regrades to flip"],
            [[int(r["rank_upper"]), f"`{r['model_upper']}`", f"`{r['model_lower']}`",
              int(r["gap_steps"]), f"{r['gap_pp']:.4f}", f"{r['h_diff_pp_to_flip']:.4f}",
              int(r["regrades_to_flip_at_2_steps"])]
             for _, r in g.nsmallest(10, "gap_steps").iterrows()],
            ["---:", "---", "---", "---:", "---:", "---:", "---:"]))

P.append("\n### G4. Are adjacent pairs distinguishable under question sampling? [H]\n")
P.append(md(["quantity", "value"],
            [["adjacent pairs", len(g)],
             ["distinguishable at 95% (gap > 1.96·SE)", n_dist],
             ["not distinguishable", n_indist],
             ["median gap / combined SE", f"{g['gap_over_se'].median():.2f}"]],
            ["---", "---:"]))
P.append("\n" + md(["rank", "pair", "gap (steps)", "combined SE (steps)", "gap / SE", "95%"],
                   [[int(r["rank_upper"]),
                     f"`{r['model_upper']}` vs `{r['model_lower']}`",
                     int(r["gap_steps"]), f"{r['se_combined_steps']:.1f}",
                     f"{r['gap_over_se']:.2f}",
                     "yes" if r["distinguishable_95"] else "**no**"]
                    for _, r in g.iterrows()],
                   ["---:", "---", "---:", "---:", "---:", "---:"]))

P.append("\n### G5. Does the 84/351 census survive?\n")
r = inv_robust.iloc[0]
P.append(md(["quantity", "value"],
            [["inversions", int(r["n_inversions"])],
             ["median ΔHR (pp)", f"{r['median_d_HR_pp']:.2f}"],
             ["median ΔHR (steps)", f"{r['median_d_HR_steps']:.0f}"],
             ["smallest ΔHR (pp)", f"{r['min_d_HR_pp']:.2f}"],
             ["median ΔHR / SE", f"{r['median_d_HR_over_se']:.1f}"],
             ["smallest ΔHR / SE", f"{r['min_d_HR_over_se']:.2f}"],
             ["inversions surviving 95%", f"{int(r['n_survive_95'])} of {int(r['n_inversions'])}"]],
            ["---", "---:"]))

with open(os.path.join(OUT, "grid_tables_for_docs.md"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(P) + "\n")

# --------------------------------------------------------------------------
# 6. Summary
# --------------------------------------------------------------------------
line = "=" * 78
print(line)
print("GRID RESOLUTION (post-hoc robustness; disclosed as deviation D4)")
print(line)
print(f"integrality: max dev {resid.max():.3e}, exceptions {n_exceptions}/{N}")
print(f"gaps (steps): min {g['gap_steps'].min()}  median {g['gap_steps'].median():.0f}  "
      f"max {g['gap_steps'].max()}")
print(f"  <=2 steps: {(g['gap_steps']<=2).sum()}   <=5: {(g['gap_steps']<=5).sum()}   "
      f"<=20: {(g['gap_steps']<=20).sum()}")
print("\nten smallest gaps:")
for _, rr in g.nsmallest(10, "gap_steps").iterrows():
    print(f"  rank {int(rr['rank_upper']):>2}: {rr['model_upper']:<26} vs "
          f"{rr['model_lower']:<26} {int(rr['gap_steps']):>4} steps  "
          f"h={rr['h_diff_pp_to_flip']:.4f} pp  gap/SE={rr['gap_over_se']:.2f}")
print(f"\ntop three: rank1-rank2 = {int(g.iloc[0]['gap_steps'])} steps, "
      f"rank2-rank3 = {int(g.iloc[1]['gap_steps'])} steps")
print(f"SE of OI (steps): min {df['se_OI_steps'].min():.1f}  "
      f"median {df['se_OI_steps'].median():.1f}  max {df['se_OI_steps'].max():.1f}")
print(f"adjacent pairs distinguishable at 95%: {n_dist}/{len(g)} "
      f"(not distinguishable: {n_indist})")
print(f"  rank1 vs rank2 gap/SE = {g.iloc[0]['gap_over_se']:.2f}  "
      f"rank2 vs rank3 gap/SE = {g.iloc[1]['gap_over_se']:.2f}")
print(f"\ninversion census: {int(r['n_inversions'])} pairs, median dHR "
      f"{r['median_d_HR_pp']:.2f} pp = {r['median_d_HR_steps']:.0f} steps, "
      f"median dHR/SE {r['median_d_HR_over_se']:.1f}")
print(f"  surviving 95%: {int(r['n_survive_95'])}/{int(r['n_inversions'])}")
print(line)
