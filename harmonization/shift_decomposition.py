"""How much of the pooled-slope loss is a uniform shift of site A?

If harmonization adds a constant c to every site-A tissue fraction, the pooled
OLS slope of fraction on age (no site term) changes by exactly

    c * cov(1_A, age) / var(age)

computed over the pooled study scans (60 + 60, train + val). Dividing by the
true slope beta*, the change in slope retention is

    delta_retention_pred = shift_years * cov(1_A, age) / var(age)

where shift_years = (mean harmonized A - mean raw A) / beta* is the apparent
aging the harmonizer adds to the study's site-A scans (pooled.json:
*_shift_vs_raw_years). For a constant shift this is an identity; the gap
between predicted and observed change measures how much of the loss comes from
distorting the age trend WITHIN site A rather than from shifting the whole site.

Observed change = pooled retention of the run minus that of "none" on the same
rho and split. Needs pooled.json for every run (python pooled_analysis.py).

Outputs (in --runs):
  shift_decomposition.csv
  figures/fig6_shift_decomposition.png  predicted vs observed, GM and CSF

Usage:  python shift_decomposition.py [--runs ../runs] [--data ../data/processed]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from make_figures import LABELS, MS, STYLE

MAIN = ["histmatch", "fm_uncond_s3k", "fm_cond_eta1_s3k", "ddib_s0.25_s3k", "ddib_s0.50_s3k", "ddib_s0.75_s3k", "ddib_s1.00_s3k"]


def design_factor(data: Path, rho: float, split: int) -> float:
    d = "splits" if split == 0 else f"splits_seed{split}"
    df = pd.read_csv(data / d / f"rho_{rho:.2f}.csv")
    df = df[df.role.isin(["train", "val"])]
    a = (df.site_label == "A").to_numpy(float)
    return float(np.cov(a, df.age)[0, 1] / np.var(df.age, ddof=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="../runs")
    ap.add_argument("--data", default="../data/processed")
    a = ap.parse_args()
    runs, data = Path(a.runs), Path(a.data)
    rows = []
    for p in sorted(runs.glob("*/pooled.json")):
        try:
            r = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):  # run still being written
            continue
        m = re.search(r"splitseed(\d)", r["run"])
        rows.append(dict(run=r["run"], variant=r["variant"], rho=r["rho"], split=int(m.group(1)) if m else 0,
                         gm=r["pooled_gm_retention"], csf=r["pooled_csf_retention"],
                         gm_shift=r["gm_shift_vs_raw_years"], csf_shift=r["csf_shift_vs_raw_years"]))
    df = pd.DataFrame(rows)
    base = df[df.variant == "none"].set_index(["rho", "split"])
    df = df[(df.variant != "none") & df.set_index(["rho", "split"]).index.isin(base.index)].copy()
    df["k"] = [design_factor(data, r.rho, r.split) for r in df.itertuples()]
    for t in ("gm", "csf"):
        df[f"{t}_obs"] = df[t].to_numpy() - base.loc[list(zip(df.rho, df.split)), t].to_numpy()
        df[f"{t}_pred"] = df[f"{t}_shift"] * df.k
    df.to_csv(runs / "shift_decomposition.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, t, name in zip(axes, ("gm", "csf"), ("GM", "CSF")):
        r = np.corrcoef(df[f"{t}_pred"], df[f"{t}_obs"])[0, 1]
        slope, icpt = np.polyfit(df[f"{t}_pred"], df[f"{t}_obs"], 1)
        print(f"{name}: n={len(df)}  r={r:.3f}  R2={r*r:.3f}  fit slope={slope:.2f}  intercept={icpt:+.3f}  "
              f"MAE={np.mean(np.abs(df[f'{t}_obs'] - df[f'{t}_pred'])):.3f}")
        other = df[~df.variant.isin(MAIN)]
        ax.scatter(other[f"{t}_pred"], other[f"{t}_obs"], s=14, c="#bbbbbb", marker="o", label="Ablations", zorder=1)
        for v in MAIN:
            g = df[df.variant == v]
            if g.empty:
                continue
            c, mk, _ = STYLE[v]
            ax.scatter(g[f"{t}_pred"], g[f"{t}_obs"], s=(MS.get(mk, 6) ** 2) * 0.9, c=c, marker=mk,
                       edgecolors="none", label=LABELS.get(v, v), zorder=2)
        lo = min(df[f"{t}_pred"].min(), df[f"{t}_obs"].min()) - 0.03
        hi = max(df[f"{t}_pred"].max(), df[f"{t}_obs"].max()) + 0.03
        ax.plot([lo, hi], [lo, hi], color="k", lw=0.8, alpha=0.6, zorder=0)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
        ax.set_xlabel(f"Predicted change from mean shift of site A")
        ax.set_ylabel(f"Observed change in pooled {name} slope kept")
        ax.set_title(f"{name}  (R² = {r*r:.2f}, n = {len(df)})", fontsize=10)
        ax.grid(alpha=0.25)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    out = runs / "figures"; out.mkdir(exist_ok=True)
    fig.savefig(out / "fig6_shift_decomposition.png", dpi=200)
    fig.savefig(out / "fig6_shift_decomposition.pdf")
    print("wrote", out / "fig6_shift_decomposition.png")


if __name__ == "__main__":
    main()
