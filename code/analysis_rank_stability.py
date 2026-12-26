#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rank stability of the AA-Omniscience leaderboard, per the pre-registered plan.

Reads data/frozen/aa_omniscience_2026-10-27.csv (never modified) and writes
data/derived/*.csv plus run_manifest.json.

Deterministic: fixed seed (20261027), no wall-clock in any artefact, no network,
no environment-dependent ordering, so re-running reproduces byte-identical files.
It reads nothing but the frozen CSV and writes nothing outside data/derived/.

It deliberately computes no partial correlation, regression coefficient, p-value
or confidence interval for the price-reliability association: the plan permits
only a detectability bound, and that is all that is computed here.

    python code/analysis_rank_stability.py
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys

import numpy as np
import pandas as pd
from scipy import stats

# --------------------------------------------------------------------------
# 0. Paths, constants fixed by the pre-registration
# --------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CSV = os.path.join(ROOT, "data", "frozen", "aa_omniscience_2026-10-27.csv")
OUT = os.path.join(ROOT, "data", "derived")
os.makedirs(OUT, exist_ok=True)

SEED = 20261027          # plan 4.3
B = 10_000               # plan 4.3
LAMBDAS = (0.5, 1.0, 2.0)
ALPHA = 0.05
POWER = 0.80
DISPLACEMENT_REPORT = 5  # |drank| >= 5, plan 4.2
TOP_INVERSION_GAPS = 10  # plan 4.4

# Pre-registered decision threshold (plan 3).
NEAR_IDENTICAL = 0.95

np.set_printoptions(precision=6, suppress=False)
np.seterr(all="ignore")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# 1. Load + derive. No row is dropped, no value is imputed, no transform.
# --------------------------------------------------------------------------
raw = pd.read_csv(CSV)
N = len(raw)

df = pd.DataFrame({
    "slug": raw["slug"].astype(str),
    "name": raw["name"].astype(str),
    "creator": raw["creator"].astype(str),
    "is_open_weights": raw["is_open_weights"].astype(bool),
    "parameters": raw["parameters"],
    "active_params": raw["active_params"],
    "price_1m_input": raw["price_1m_input"],
    "price_1m_output": raw["price_1m_output"],
    "omniscience_index": raw["omniscience_index"].astype(float),
    "accuracy": raw["accuracy"].astype(float),
    "hallucination_rate": raw["hallucination_rate"].astype(float),
    "attempt_rate": raw["attempt_rate"].astype(float),
})

df["c"] = df["accuracy"]                       # share correct
df["i"] = df["c"] - df["omniscience_index"] / 100.0   # share incorrect
df["a"] = 1.0 - df["attempt_rate"]             # share not attempted
df["p"] = 1.0 - df["c"] - df["i"] - df["a"]    # share partially correct
df["OI"] = 100.0 * (df["c"] - df["i"])
df["HR"] = df["i"] / (1.0 - df["c"])           # == hallucination_rate by identity

for lam in LAMBDAS:
    df[f"OI_{lam:g}"] = 100.0 * (df["c"] - lam * df["i"])

# --------------------------------------------------------------------------
# 2. Identity / consistency checks (plan section 2 and 4.5)
#    These are checks of algebra, NOT hypothesis tests.
# --------------------------------------------------------------------------
identity_rows = []


def add_check(name, value, threshold, note=""):
    identity_rows.append({"check": name, "value": value, "threshold": threshold,
                          "passed": bool(value <= threshold), "note": note})


# A. HR == (Acc - OI/100)/(1-Acc)   [reported to be 8.88e-16]
dev_A = float(np.max(np.abs(df["HR"] - (df["accuracy"] - df["omniscience_index"] / 100.0)
                            / (1.0 - df["accuracy"]))))
add_check("max |HR - (Acc - OI/100)/(1-Acc)|", dev_A, 1e-9, "validated identity, 27/27")

# B. OI_1 == omniscience_index exactly (same expression, one code path)
dev_B = float(np.max(np.abs(df["OI_1"] - df["omniscience_index"])))
add_check("max |OI_lambda=1 - omniscience_index|", dev_B, 1e-9, "internal consistency of OI_lambda")

# C. HR column vs reconstructed HR (guards against a mis-parsed column)
dev_C = float(np.max(np.abs(df["HR"] - df["hallucination_rate"])))
add_check("max |reconstructed HR - published hallucination_rate|", dev_C, 1e-9, "")

# D. shares sum to 1
dev_D = float(np.max(np.abs(df["c"] + df["i"] + df["a"] + df["p"] - 1.0)))
add_check("max |c+i+a+p - 1|", dev_D, 1e-9, "share partition")

# E. p must be a share in [0,1]
p_min = float(df["p"].min())
p_max = float(df["p"].max())
add_check("min p (partial share)", -min(0.0, p_min), 1e-9,
          f"range [{p_min:.6f}, {p_max:.6f}]")
p_neg = df.loc[df["p"] < -1e-9, "slug"].tolist()
add_check("n models with p < 0 beyond tolerance", float(len(p_neg)), 0.0,
          "slugs: " + (", ".join(p_neg) if p_neg else "none"))

# F. undefined statistics? (division by zero cases the plan requires us to report)
undef = []
for _, r in df.iterrows():
    if abs(1.0 - r["c"]) < 1e-12:
        undef.append(f"{r['slug']}: c=1 -> HR undefined (denominator 1-c = 0)")
    if abs(r["attempt_rate"]) < 1e-12:
        undef.append(f"{r['slug']}: attempt_rate=0 -> a=1, HR denominator 1-c may be 0")
add_check("n undefined statistics", float(len(undef)), 0.0,
          "; ".join(undef) if undef
          else "none: every requested statistic is defined for all 27 models")

pd.DataFrame(identity_rows).to_csv(os.path.join(OUT, "identity_checks.csv"), index=False)

# --------------------------------------------------------------------------
# 3. Analysis 1 -- rank correlations (plan 4.1)
# --------------------------------------------------------------------------
ORDERINGS = ["OI", "HR", "i", "c", "OI_0.5", "OI_1", "OI_2"]
BASE4 = ["OI", "HR", "i", "c"]


def pair_key(x, y):
    return f"{x}~{y}"


pairs = []
for ix in range(len(ORDERINGS)):
    for jy in range(ix + 1, len(ORDERINGS)):
        x, y = ORDERINGS[ix], ORDERINGS[jy]
        in_P = (x in BASE4) and (y in BASE4)
        pairs.append({"x": x, "y": y, "pair": pair_key(x, y),
                      "family": "P" if in_P else "S"})

# --- point estimates
for rec in pairs:
    xv = df[rec["x"]].to_numpy(float)
    yv = df[rec["y"]].to_numpy(float)
    rho, p_rho = stats.spearmanr(xv, yv)
    tau, p_tau = stats.kendalltau(xv, yv, variant="b")
    rec.update(rho=float(rho), p_rho=float(p_rho), tau=float(tau), p_tau=float(p_tau))

# --- bootstrap over models, B x N index matrix, shared across all pairs
rng = np.random.default_rng(SEED)
idx = rng.integers(0, N, size=(B, N), dtype=np.int64)


def rank_rows(mat):
    """Average ranks along axis 1 (matches scipy spearmanr tie handling)."""
    return stats.rankdata(mat, method="average", axis=1)


def row_pearson(a, b):
    ac = a - a.mean(axis=1, keepdims=True)
    bc = b - b.mean(axis=1, keepdims=True)
    num = (ac * bc).sum(axis=1)
    den = np.sqrt((ac * ac).sum(axis=1) * (bc * bc).sum(axis=1))
    return num / den


def kendall_b_rows(xm, ym):
    """Vectorised Kendall tau-b for a chunk of resamples (ties handled properly)."""
    m, n = xm.shape
    sx = np.sign(xm[:, :, None] - xm[:, None, :])
    sy = np.sign(ym[:, :, None] - ym[:, None, :])
    S = 0.5 * (sx * sy).sum(axis=(1, 2))          # each unordered pair counted twice
    n0 = n * (n - 1) / 2.0
    tx = 0.5 * ((sx == 0).sum(axis=(1, 2)) - n)    # subtract diagonal
    ty = 0.5 * ((sy == 0).sum(axis=(1, 2)) - n)
    den = np.sqrt((n0 - tx) * (n0 - ty))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(den > 0, S / den, np.nan)
    return out


def boot_pair(xv, yv, chunk=1000):
    rhos = np.empty(B)
    taus = np.empty(B)
    for start in range(0, B, chunk):
        stop = min(start + chunk, B)
        sel = idx[start:stop]
        xm = xv[sel]
        ym = yv[sel]
        rx = rank_rows(xm)
        ry = rank_rows(ym)
        rhos[start:stop] = row_pearson(rx, ry)
        taus[start:stop] = kendall_b_rows(xm, ym)
    return rhos, taus


# sanity: vectorised spearman must reproduce scipy on the observed data
for rec in pairs:
    xv = df[rec["x"]].to_numpy(float)
    yv = df[rec["y"]].to_numpy(float)
    rx = rank_rows(xv[None, :])
    ry = rank_rows(yv[None, :])
    v = float(row_pearson(rx, ry)[0])
    assert abs(v - rec["rho"]) < 1e-12, (rec["pair"], v, rec["rho"])

boot_rho, boot_tau = {}, {}
for rec in pairs:
    xv = df[rec["x"]].to_numpy(float)
    yv = df[rec["y"]].to_numpy(float)
    br, bt = boot_pair(xv, yv)
    boot_rho[rec["pair"]] = br
    boot_tau[rec["pair"]] = bt
    rec["rho_lo"] = float(np.nanpercentile(br, 2.5))
    rec["rho_hi"] = float(np.nanpercentile(br, 97.5))
    rec["tau_lo"] = float(np.nanpercentile(bt, 2.5))
    rec["tau_hi"] = float(np.nanpercentile(bt, 97.5))
    rec["n_boot_defined_rho"] = int(np.isfinite(br).sum())
    rec["n_boot_defined_tau"] = int(np.isfinite(bt).sum())


# --- multiplicity: Holm within family P (m=6), BH within family S (m=15)
def holm(pvals):
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank_i, k in enumerate(order):
        val = (m - rank_i) * p[k]
        running = max(running, val)
        adj[k] = min(1.0, running)
    return adj


def bh(pvals):
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 1.0
    for rank_i in range(m - 1, -1, -1):
        k = order[rank_i]
        val = m / (rank_i + 1.0) * p[k]
        running = min(running, val)
        adj[k] = min(1.0, running)
    return adj


for fam, method, fn in (("P", "holm", holm), ("S", "BH", bh)):
    members = [r for r in pairs if r["family"] == fam]
    adj = fn([r["p_rho"] for r in members])
    for r, a in zip(members, adj):
        r["p_adj"] = float(a)
        r["adj_method"] = method
        r["m_family"] = len(members)
        r["label"] = ("confirmatory" if fam == "P" else "exploratory")

corr = pd.DataFrame(pairs)[[
    "pair", "x", "y", "family", "label", "rho", "rho_lo", "rho_hi", "tau",
    "tau_lo", "tau_hi", "p_rho", "p_adj", "adj_method", "m_family",
    "n_boot_defined_rho", "n_boot_defined_tau"]]
corr["n_models"] = N
corr["B"] = B
corr["seed"] = SEED
corr["ci_method"] = "percentile, bootstrap over models"
corr["duplicate_of_OI"] = corr["pair"].isin(["OI~OI_1", "HR~OI_1", "i~OI_1", "c~OI_1",
                                             "OI_0.5~OI_1", "OI_1~OI_2"])
corr.to_csv(os.path.join(OUT, "correlations.csv"), index=False)

# bootstrap draws kept for audit (binary, compact)
np.savez_compressed(os.path.join(OUT, "bootstrap_draws.npz"),
                    **{f"rho__{k}": v for k, v in boot_rho.items()},
                    **{f"tau__{k}": v for k, v in boot_tau.items()},
                    idx=idx, seed=np.array([SEED]), B=np.array([B]))

# --------------------------------------------------------------------------
# 4. Analysis 2 -- rank displacement (plan 4.2)
#    Descending ranks: rank 1 = largest value = worst for both HR and i.
# --------------------------------------------------------------------------
for col in ORDERINGS:
    df[f"rank_{col}"] = stats.rankdata(-df[col].to_numpy(float), method="average")

df["delta_rank_HR_minus_i"] = df["rank_HR"] - df["rank_i"]

rank_cols = ["slug", "name", "creator", "c", "i", "HR", "OI"] + \
            [f"rank_{c}" for c in ORDERINGS] + ["delta_rank_HR_minus_i"]
df[rank_cols].sort_values("rank_OI").to_csv(
    os.path.join(OUT, "ranks.csv"), index=False)

disp = df[["slug", "name", "creator", "c", "i", "HR", "rank_HR", "rank_i",
           "delta_rank_HR_minus_i"]].copy()
disp["abs_delta_rank"] = disp["delta_rank_HR_minus_i"].abs()
disp["meets_threshold"] = disp["abs_delta_rank"] >= DISPLACEMENT_REPORT
disp.sort_values(["abs_delta_rank", "slug"], ascending=[False, True]).to_csv(
    os.path.join(OUT, "rank_displacement.csv"), index=False)

disp_report = disp[disp["meets_threshold"]].sort_values(
    "abs_delta_rank", ascending=False)

# --------------------------------------------------------------------------
# 4b. Adjacent-rank gaps in grading-decision units  [added post-hoc, D4/D6]
#     The Index is reported on a 1/60 pp grid because the benchmark has 6000
#     questions: OI = 100*(n_c - n_i)/6000 = (n_c - n_i)/60. One question is
#     therefore one step. This block is the CANONICAL source for the gap table
#     cited in the paper.
# --------------------------------------------------------------------------
N_ITEMS = 6000
STEP = 100.0 / N_ITEMS

net = df["OI"] * N_ITEMS / 100.0
net_resid = float(np.abs(net - np.round(net)).max())
assert net_resid < 1e-6, f"off-lattice Index values (max dev {net_resid})"
df["index_steps"] = np.round(net).astype(int)

srt = df.sort_values("OI", ascending=False).reset_index(drop=True)

gap_rows = []
for k in range(len(srt)):
    a = srt.iloc[k]
    if k + 1 < len(srt):
        b = srt.iloc[k + 1]
        g_steps = int(a["index_steps"] - b["index_steps"])
        # A tie is NOT a flip: reversing a gap of g needs a swing of g+1 steps,
        # and a single regrade contributes at most 2. Hence ceil((g+1)/2).
        # ceil(g/2) is WRONG for every even gap: it would report that one
        # regrade flips a 2-step gap, when one regrade only ties it.
        min_regrades = int(np.ceil((g_steps + 1) / 2.0))
        gap_rows.append({
            "rank": k + 1, "slug": a["slug"], "name": a["name"],
            "creator": a["creator"], "OI": a["OI"], "index_steps": int(a["index_steps"]),
            "next_slug": b["slug"], "next_name": b["name"],
            "gap_to_next_steps": g_steps,
            "gap_to_next_pp": g_steps / (N_ITEMS / 100.0),
            "min_regrades_to_flip": min_regrades,
            "h_pp_to_flip": g_steps / (N_ITEMS / 100.0),
        })
    else:
        gap_rows.append({
            "rank": k + 1, "slug": a["slug"], "name": a["name"],
            "creator": a["creator"], "OI": a["OI"], "index_steps": int(a["index_steps"]),
            "next_slug": None, "next_name": None,
            "gap_to_next_steps": None, "gap_to_next_pp": None,
            "min_regrades_to_flip": None, "h_pp_to_flip": None,
        })

rank_gaps = pd.DataFrame(gap_rows)
rank_gaps.to_csv(os.path.join(OUT, "rank_gaps_canonical.csv"), index=False)

gv = rank_gaps["gap_to_next_steps"].dropna().astype(int)
n_pairs_gap = len(gv)

# --------------------------------------------------------------------------
# 5. Analysis 4 -- inversion count (plan 4.4)
# --------------------------------------------------------------------------
rows = []
for a_i in range(N):
    for b_i in range(a_i + 1, N):
        A, Bm = df.iloc[a_i], df.iloc[b_i]
        # orient so that A is the more accurate model
        if A["c"] > Bm["c"]:
            hi, lo = A, Bm
        elif Bm["c"] > A["c"]:
            hi, lo = Bm, A
        else:
            continue  # equal accuracy: not a "more accurate model" pair
        if (hi["i"] <= lo["i"]) and (hi["HR"] > lo["HR"]):
            rows.append({
                "more_accurate": hi["slug"],
                "less_accurate": lo["slug"],
                "c_more": hi["c"], "c_less": lo["c"], "d_c_pp": 100 * (hi["c"] - lo["c"]),
                "i_more": hi["i"], "i_less": lo["i"], "d_i_pp": 100 * (hi["i"] - lo["i"]),
                "HR_more": hi["HR"], "HR_less": lo["HR"],
                "d_HR_pp": 100 * (hi["HR"] - lo["HR"]),
                "OI_more": hi["OI"], "OI_less": lo["OI"],
            })

inv = pd.DataFrame(rows)
if inv.empty:
    inv = pd.DataFrame(columns=["more_accurate", "less_accurate", "c_more", "c_less", "d_c_pp",
                                "i_more", "i_less", "d_i_pp", "HR_more", "HR_less", "d_HR_pp",
                                "OI_more", "OI_less"])
inv = inv.sort_values("d_HR_pp", ascending=False).reset_index(drop=True)
inv.to_csv(os.path.join(OUT, "inversions.csv"), index=False)

total_pairs = N * (N - 1) // 2
inv_summary = pd.DataFrame([{
    "n_models": N,
    "total_unordered_pairs": total_pairs,
    "n_pairs_equal_accuracy": int(sum(k * (k - 1) // 2 for k in df["c"].value_counts() if k > 1)),
    "n_inversions": int(len(inv)),
    "share_of_all_pairs": len(inv) / total_pairs if total_pairs else np.nan,
    "criterion": "c_A > c_B AND i_A <= i_B AND HR_A > HR_B",
    "largest_d_HR_pp": float(inv["d_HR_pp"].iloc[0]) if len(inv) else np.nan,
    "median_d_HR_pp": float(inv["d_HR_pp"].median()) if len(inv) else np.nan,
}])
inv_summary.to_csv(os.path.join(OUT, "inversion_summary.csv"), index=False)
inv_top = inv.head(TOP_INVERSION_GAPS)

# --------------------------------------------------------------------------
# 6. Analysis 5 -- sign check (plan 4.5)
# --------------------------------------------------------------------------
df["c_gt_half"] = df["c"] > 0.5
df["OI_positive"] = df["OI"] > 0
df["violates_sign_theorem"] = df["c_gt_half"] & ~df["OI_positive"]

sign_tbl = df[["slug", "name", "c", "i", "OI", "HR", "c_gt_half", "OI_positive",
               "violates_sign_theorem"]].sort_values("c", ascending=False)
sign_tbl.to_csv(os.path.join(OUT, "sign_check.csv"), index=False)

n_c_gt = int(df["c_gt_half"].sum())
n_viol = int(df["violates_sign_theorem"].sum())
low = df[~df["c_gt_half"]]
n_low = int(len(low))
n_low_pos = int((low["OI"] > 0).sum())
low_pos_slugs = low.loc[low["OI"] > 0, "slug"].tolist()

sign_summary = pd.DataFrame([{
    "n_models": N,
    "n_c_gt_0.5": n_c_gt,
    "n_violations_of_sign_theorem": n_viol,
    "violating_slugs": "; ".join(df.loc[df["violates_sign_theorem"], "slug"].tolist()) or "none",
    "n_c_le_0.5": n_low,
    "n_c_le_0.5_with_OI_positive": n_low_pos,
    "c_le_0.5_OI_positive_slugs": "; ".join(low_pos_slugs) or "none",
    "n_c_le_0.5_with_OI_negative": int((low["OI"] < 0).sum()),
}])
sign_summary.to_csv(os.path.join(OUT, "sign_check_summary.csv"), index=False)

# --------------------------------------------------------------------------
# 7. Analysis 6 -- detectability bound (plan 4.6). BOUND ONLY.
#    Deliberately computes no estimate, no p-value, no CI for any association.
# --------------------------------------------------------------------------
price = df["price_1m_output"]
usable = price.notna() & (price > 0)
n_price = int(usable.sum())
excluded = df.loc[~usable, ["slug", "price_1m_output"]].copy()
excluded["reason"] = np.where(excluded["price_1m_output"].isna(),
                              "price_1m_output missing", "price_1m_output = 0")

z_a = float(stats.norm.ppf(1 - ALPHA / 2))
z_b = float(stats.norm.ppf(POWER))
K_COVARIATES = 1
FORMULA = ("r_min = tanh( (z_{1-alpha/2} + z_{1-beta}) / sqrt(n - 3 - k) ), "
           "k = number of partialled-out covariates (Fisher z, variance 1/(n-3-k))")


def r_min(n, k=K_COVARIATES, alpha=ALPHA, power=POWER):
    za = stats.norm.ppf(1 - alpha / 2)
    zb = stats.norm.ppf(power)
    return float(np.tanh((za + zb) / np.sqrt(n - 3 - k)))


rows = []
for label, n_use, note in (
        ("primary (n = rows with price_1m_output > 0)", n_price, "pre-registered sample"),
        ("sensitivity (all 27 rows)", N, "shows the two excluded rows do not drive the bound")):
    r = r_min(n_use)
    rows.append({
        "analysis": label, "n": n_use, "k_covariates": K_COVARIATES,
        "alpha_two_sided": ALPHA, "power": POWER,
        "z_alpha": z_a, "z_beta": z_b,
        "sqrt_n_minus_3_minus_k": float(np.sqrt(n_use - 3 - K_COVARIATES)),
        "r_min_partial": r, "r_min_squared": r * r,
        "formula": FORMULA, "note": note,
    })
detect = pd.DataFrame(rows)
detect.to_csv(os.path.join(OUT, "detectability_bound.csv"), index=False)
excluded.to_csv(os.path.join(OUT, "detectability_excluded_rows.csv"), index=False)

# --------------------------------------------------------------------------
# 8. Per-model metrics table (the single source for every quoted number)
# --------------------------------------------------------------------------
metric_cols = ["slug", "name", "creator", "is_open_weights", "parameters", "active_params",
               "c", "i", "a", "p", "OI", "HR", "OI_0.5", "OI_1", "OI_2",
               "price_1m_input", "price_1m_output"]
df[metric_cols].to_csv(os.path.join(OUT, "model_metrics.csv"), index=False)

# --------------------------------------------------------------------------
# 9. Mechanical hypothesis verdicts, using ONLY pre-registered thresholds
# --------------------------------------------------------------------------
C = corr.set_index("pair")


def verdict_less_than(key, thr=NEAR_IDENTICAL):
    r = C.loc[key]
    if r["rho_hi"] < thr and r["tau_hi"] < thr:
        return "supported"
    if r["rho_lo"] >= thr:
        return "falsified"
    return "indeterminate"


def verdict_greater_than_zero(key):
    r = C.loc[key]
    if r["rho_lo"] > 0 and r["tau_lo"] > 0:
        return "supported"
    if r["rho_hi"] <= 0:
        return "falsified"
    return "indeterminate"


verdicts = [
    {"id": "H1", "claim": "OI and HR order the 27 models materially differently",
     "statistic": "rho(OI,HR)", "value": C.loc["OI~HR", "rho"],
     "ci": f"[{C.loc['OI~HR','rho_lo']:.3f}, {C.loc['OI~HR','rho_hi']:.3f}]",
     "threshold": f"rho_hi < {NEAR_IDENTICAL}", "verdict": verdict_less_than("OI~HR")},
    {"id": "H2", "claim": "HR is not a faithful ranking of absolute error",
     "statistic": "rho(i,HR)", "value": C.loc["HR~i", "rho"],
     "ci": f"[{C.loc['HR~i','rho_lo']:.3f}, {C.loc['HR~i','rho_hi']:.3f}]",
     "threshold": f"rho_hi < {NEAR_IDENTICAL}", "verdict": verdict_less_than("HR~i")},
    {"id": "H3", "claim": "higher-accuracy models tend to show higher reported HR",
     "statistic": "rho(c,HR)", "value": C.loc["HR~c", "rho"],
     "ci": f"[{C.loc['HR~c','rho_lo']:.3f}, {C.loc['HR~c','rho_hi']:.3f}]",
     "threshold": "rho_lo > 0", "verdict": verdict_greater_than_zero("HR~c")},
    {"id": "H4", "claim": "reliability ordering depends on the penalty weight lambda",
     "statistic": "rho(OI_0.5,OI_2)", "value": C.loc["OI_0.5~OI_2", "rho"],
     "ci": f"[{C.loc['OI_0.5~OI_2','rho_lo']:.3f}, {C.loc['OI_0.5~OI_2','rho_hi']:.3f}]",
     "threshold": f"rho_hi < {NEAR_IDENTICAL}", "verdict": verdict_less_than("OI_0.5~OI_2")},
    {"id": "H5", "claim": "at least one inversion exists (more accurate, no more error, higher HR)",
     "statistic": "inversion count", "value": len(inv),
     "ci": "census of the snapshot, no interval",
     "threshold": "count >= 1", "verdict": "supported" if len(inv) >= 1 else "falsified"},
    {"id": "H6", "claim": "sign of OI is determined by the 50% accuracy line",
     "statistic": "sign-theorem violations", "value": n_viol,
     "ci": "exact arithmetic", "threshold": "violations == 0",
     "verdict": "supported" if (n_viol == 0 and n_low_pos >= 1) else
                ("falsified" if n_viol > 0 else "vacuous (no c<=0.5 model is positive)")},
]
pd.DataFrame(verdicts).to_csv(os.path.join(OUT, "hypothesis_verdicts.csv"), index=False)

# --------------------------------------------------------------------------
# 10. Run manifest (no wall-clock: keeps outputs byte-deterministic)
# --------------------------------------------------------------------------
manifest = {
    "input": os.path.relpath(CSV, ROOT).replace("\\", "/"),
    "input_sha256": sha256(CSV),
    "n_rows": int(N),
    "seed": SEED,
    "bootstrap_B": B,
    "bootstrap_unit": "model (not item)",
    "ci_method": "percentile",
    "lambdas": list(LAMBDAS),
    "alpha": ALPHA,
    "power": POWER,
    "n_price_usable": n_price,
    "versions": {"python": platform.python_version(), "numpy": np.__version__,
                 "scipy": __import__("scipy").__version__, "pandas": pd.__version__},
    "analysis_plan": "docs/07-analysis-plan.md",
    "note": "Deterministic: no wall-clock recorded. Re-running yields byte-identical outputs.",
}
with open(os.path.join(OUT, "run_manifest.json"), "w", encoding="utf-8") as fh:
    json.dump(manifest, fh, indent=2, sort_keys=True)

# --------------------------------------------------------------------------
# 10b. Machine-generated markdown tables for the paper.
#      Presentation only: every cell is formatted from an in-memory object that
#      was just written to data/derived/. Nothing is typed by hand.
# --------------------------------------------------------------------------


def md(header, rows, align=None):
    align = align or ["---"] * len(header)
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join(align) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


md_parts = []
md_parts.append("<!-- GENERATED by code/analysis_rank_stability.py — do not edit by hand -->\n")

md_parts.append("### T1. Rank correlations, family P (confirmatory, Holm m=6)\n")
rows = []
for r in pairs:
    if r["family"] != "P":
        continue
    rows.append([r["pair"].replace("~", " vs "), f"{r['rho']:.3f}",
                 f"[{r['rho_lo']:.3f}, {r['rho_hi']:.3f}]", f"{r['tau']:.3f}",
                 f"[{r['tau_lo']:.3f}, {r['tau_hi']:.3f}]", f"{r['p_rho']:.4g}",
                 f"{r['p_adj']:.4g}"])
md_parts.append(md(["pair", "Spearman ρ", "ρ 95% CI", "Kendall τ", "τ 95% CI",
                    "p (raw)", "p (Holm)"], rows,
                   ["---", "---:", "---:", "---:", "---:", "---:", "---:"]))

md_parts.append("\n### T2. Rank correlations, family S (exploratory, BH m=15)\n")
rows = []
for r in pairs:
    if r["family"] != "S":
        continue
    tag = " *(≡OI)*" if r["pair"] in ("OI~OI_1",) else ""
    rows.append([r["pair"].replace("~", " vs ") + tag, f"{r['rho']:.3f}",
                 f"[{r['rho_lo']:.3f}, {r['rho_hi']:.3f}]", f"{r['tau']:.3f}",
                 f"{r['p_adj']:.3g}"])
md_parts.append(md(["pair", "Spearman ρ", "ρ 95% CI", "Kendall τ", "q (BH)"], rows,
                   ["---", "---:", "---:", "---:", "---:"]))

md_parts.append(f"\n### T3. Rank displacement |Δrank| ≥ {DISPLACEMENT_REPORT} "
                f"({len(disp_report)} of {N} models)\n")
rows = []
for _, r in disp_report.iterrows():
    rows.append([f"`{r['slug']}`", f"{r['c']:.3f}", f"{r['i']:.3f}", f"{r['HR']:.3f}",
                 f"{int(r['rank_HR'])}", f"{int(r['rank_i'])}",
                 f"{r['delta_rank_HR_minus_i']:+.0f}"])
md_parts.append(md(["model", "c", "i", "HR", "rank by HR", "rank by i", "Δrank"], rows,
                   ["---", "---:", "---:", "---:", "---:", "---:", "---:"]))

md_parts.append(f"\n### T4. Ten largest HR gaps among the {len(inv)} inversions\n")
rows = []
for _, r in inv_top.iterrows():
    rows.append([f"`{r['more_accurate']}`", f"`{r['less_accurate']}`",
                 f"{r['d_c_pp']:+.1f}", f"{r['d_i_pp']:+.1f}", f"{r['d_HR_pp']:+.1f}"])
md_parts.append(md(["more accurate (A)", "less accurate (B)", "Δc (pp)",
                    "Δi (pp)", "ΔHR (pp)"], rows,
                   ["---", "---", "---:", "---:", "---:"]))

md_parts.append("\n### T5. Sign check\n")
rows = [["models with c > 0.5", n_c_gt, "all must have OI > 0 (theorem C)"],
        ["violations of `c>0.5 ⟹ OI>0`", n_viol, "expected 0"],
        ["models with c ≤ 0.5", n_low, ""],
        ["…of those, OI > 0", n_low_pos, "sign not determined by reliability"],
        ["…of those, OI < 0", int((low["OI"] < 0).sum()), ""]]
md_parts.append(md(["quantity", "count", "note"], rows, ["---", "---:", "---"]))

md_parts.append("\n### T6. Detectability bound (bound only — no estimate is computed)\n")
rows = []
for _, r in detect.iterrows():
    rows.append([r["analysis"], int(r["n"]), int(r["k_covariates"]), f"{r['alpha_two_sided']}",
                 f"{r['power']:.2f}", f"{r['r_min_partial']:.4f}", f"{r['r_min_squared']:.4f}"])
md_parts.append(md(["sample", "n", "k covariates", "α (2-sided)", "power",
                    "r_min", "r_min²"], rows,
                   ["---", "---:", "---:", "---:", "---:", "---:", "---:"]))
md_parts.append(f"\n`{FORMULA}`\n\nExcluded rows: " +
                ("; ".join(f"`{r['slug']}` ({r['reason']})"
                           for _, r in excluded.iterrows()) or "none") + ".")

md_parts.append("\n### T7. Pre-registered verdicts (computed from the thresholds in §3)\n")
rows = []
for v in verdicts:
    val = v["value"] if isinstance(v["value"], int) else f"{v['value']:.3f}"
    rows.append([v["id"], v["claim"], f"{v['statistic']} = {val}", v["ci"],
                 v["threshold"], f"**{v['verdict']}**"])
md_parts.append(md(["ID", "claim", "statistic", "interval", "rule", "verdict"], rows,
                   ["---", "---", "---", "---", "---", "---"]))

with open(os.path.join(OUT, "tables_for_docs.md"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(md_parts) + "\n")

# --------------------------------------------------------------------------
# 11. Stdout summary
# --------------------------------------------------------------------------
line = "=" * 78
print(line)
print("AA-Omniscience rank-stability analysis  |  n = %d models  |  B = %d  |  seed = %d" % (N, B, SEED))
print("input sha256 =", manifest["input_sha256"])
print(line)
print("\n[identity checks]")
for r in identity_rows:
    print(f"  {r['check']:<58} {r['value']:.3e}  {'PASS' if r['passed'] else 'FAIL'}"
          + (f"  ({r['note']})" if r["note"] else ""))
print(f"  undefined statistics: {len(undef)}")

print("\n[Analysis 1] rank correlations (family P = confirmatory, Holm m=6; S = exploratory, BH m=15)")
print(f"  {'pair':<14}{'family':<8}{'rho':>7}{'95% CI':>18}{'tau':>7}{'p_holm/BH':>12}")
for r in pairs:
    star = " *" if r["pair"] == "OI~OI_1" else ""
    print(f"  {r['pair']:<14}{r['family']:<8}{r['rho']:>7.3f}"
          f"{('[' + format(r['rho_lo'], '.3f') + ',' + format(r['rho_hi'], '.3f') + ']'):>18}"
          f"{r['tau']:>7.3f}{r['p_adj']:>12.3g}{star}")

print("\n[Analysis 2] rank displacement HR - i  (descending ranks, 1 = worst)")
print(f"  mean {df['delta_rank_HR_minus_i'].mean():+.2f}   median {df['delta_rank_HR_minus_i'].median():+.1f}"
      f"   max {df['delta_rank_HR_minus_i'].max():+.1f}   min {df['delta_rank_HR_minus_i'].min():+.1f}")
print(f"  models with |delta| >= {DISPLACEMENT_REPORT}: {len(disp_report)} of {N}")
for _, r in disp_report.iterrows():
    print(f"    {r['slug']:<28} d={r['delta_rank_HR_minus_i']:+5.1f}  "
          f"rank_HR={r['rank_HR']:>5.1f} rank_i={r['rank_i']:>5.1f}  "
          f"c={r['c']:.3f} i={r['i']:.3f} HR={r['HR']:.3f}")

print("\n[Analysis 2b] adjacent gaps in grading-decision units (1 step = 1/60 pp = 1 question)")
print(f"  grid check: max |OI*6000/100 - int| = {net_resid:.3e} (tolerance 1e-6)")
print(f"  gaps (steps): min {gv.min()}  median {gv.median():.0f}  max {gv.max()}")
print(f"    <=2 steps: {(gv<=2).sum()}   <=5: {(gv<=5).sum()}   <=20: {(gv<=20).sum()}")
for _, r in (rank_gaps.dropna(subset=["gap_to_next_steps"])
             .nsmallest(3, "gap_to_next_steps").iterrows()):
    print(f"    rank {int(r['rank']):>2}: {r['slug']:<26} vs {r['next_slug']:<26} "
          f"{int(r['gap_to_next_steps']):>4} steps  min_regrades={int(r['min_regrades_to_flip'])}  "
          f"h={r['h_pp_to_flip']:.4f} pp")

print("\n[Analysis 4] inversions")
print(f"  {len(inv)} of {total_pairs} unordered pairs ({100*len(inv)/total_pairs:.1f}%)")
if len(inv):
    print(f"  largest d_HR = {inv['d_HR_pp'].iloc[0]:.1f} pp ; median d_HR = {inv['d_HR_pp'].median():.1f} pp")
    for _, r in inv_top.iterrows():
        print(f"    {r['more_accurate']:<26} > {r['less_accurate']:<26} "
              f"dc={r['d_c_pp']:+5.1f}pp di={r['d_i_pp']:+5.1f}pp dHR={r['d_HR_pp']:+6.1f}pp")

print("\n[Analysis 5] sign check")
print(f"  models with c > 0.5: {n_c_gt}; violations of 'c>0.5 => OI>0': {n_viol}")
print(f"  models with c <= 0.5: {n_low}; of these OI > 0: {n_low_pos}"
      + (f"  ({', '.join(low_pos_slugs)})" if low_pos_slugs else ""))

print("\n[Analysis 6] detectability bound (NO estimate, NO p-value, NO CI for the association)")
for _, r in detect.iterrows():
    print(f"  n={r['n']:<3} k={r['k_covariates']}  r_min = {r['r_min_partial']:.4f}"
          f"  (r_min^2 = {r['r_min_squared']:.4f})   [{r['analysis']}]")
print(f"  excluded rows: " + ("; ".join(f"{r['slug']} ({r['reason']})"
                                       for _, r in excluded.iterrows()) or "none"))

print("\n[verdicts] (mechanical, pre-registered thresholds)")
for v in verdicts:
    print(f"  {v['id']}: {v['verdict']:<14} {v['statistic']} = "
          f"{v['value'] if isinstance(v['value'], int) else format(v['value'], '.3f')} {v['ci']}")

print("\n[artefacts] data/derived/")
for f in sorted(os.listdir(OUT)):
    print("  ", f)
print(line)
