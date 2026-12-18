"""Report figures and a results table from everything in ../runs.

  fig1_age_shift.png      test-set apparent aging (CSF, GM, age probe) vs rho
  fig2_pooled_slope.png   proportion of the true age slope kept in the pooled, harmonized study vs rho
  fig3_site_auc.png       site classifier AUC vs rho (site removal)
  fig4_examples.png       same site-A test brains: raw, harmonized at rho=0 and at high rho, difference
  fig5_tradeoff.png       site AUC vs pooled GM slope kept, per rho (DDIB strengths joined by a line)
  results_table.csv       mean and sd over split seeds, per method and rho

Error bars = sd over split seeds (runs made with --splits splits_seedN); with one
seed there are no bars.

Usage:  python make_figures.py [--runs ../runs] [--example-variant fm_uncond_s3k]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
                     "pdf.fonttype": 42})  # embed TrueType so text stays editable in the PDF
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

LABELS = {
    "none": "No harmonization",
    "histmatch": "Histogram matching",
    "fm_uncond_s3k": "FM A→B (U-Net)",
    "fm_uncond_local3_s3k": "FM A→B (local)",
    "fm_cond_eta1_local3_s3k": "FM + age (local)",
    "fm_cond_eta1_s3k": "FM + age (U-Net)",
    "fm_cond_eta1_rw_s3k": "FM + age, reweighted (U-Net)",
    "ddib_s0.25_s3k": "Site-flow DDIB, s=0.25",
    "ddib_s0.50_s3k": "Site-flow DDIB, s=0.5",
    "ddib_s0.75_s3k": "Site-flow DDIB, s=0.75",
    "ddib_s1.00_s3k": "Site-flow DDIB, s=1",
}
STYLE = {"none": ("#7f7f7f", "o", "--"), "histmatch": ("#1f77b4", "s", "-"), "fm_uncond_s3k": ("#d62728", "^", "-"),
         "fm_uncond_local3_s3k": ("#ff7f0e", "v", "-"), "fm_cond_eta1_local3_s3k": ("#2ca02c", "D", "-"),
         "fm_cond_eta1_s3k": ("#17becf", "P", "-"), "fm_cond_eta1_rw_s3k": ("#8c564b", "P", "-"),
         # DDIB: purple shades, one marker shape per strength
         "ddib_s0.25_s3k": ("#bcbddc", "h", ":"), "ddib_s0.50_s3k": ("#9e9ac8", "p", ":"),
         "ddib_s0.75_s3k": ("#756bb1", "X", ":"), "ddib_s1.00_s3k": ("#54278f", "*", ":")}
MS = {"*": 10, "X": 7, "P": 7}  # star/X/plus look small at the default size
DDIB_LINE = "#756bb1"
# methods drawn in the rho-curve figures (fig1-fig3); the tradeoff figure shows every variant
MAIN = ["none", "histmatch", "fm_uncond_s3k", "fm_cond_eta1_s3k", "ddib_s0.75_s3k", "ddib_s1.00_s3k"]
def handle(v, line=True, ms=None):
    """Legend entry drawn exactly like the plotted series (same color, marker, size, line style)."""
    c, mk, ls = STYLE.get(v, ("k", "o", "-"))
    return Line2D([], [], color=c, marker=mk, ms=ms or MS.get(mk, 6), ls=ls if line else "none",
                  label=LABELS.get(v, v))


def legend(ax, drawn, **kw):
    """Legend in plotting order. A series with a single point is drawn as a lone marker, so its entry has no line."""
    ax.legend(handles=[handle(v, n > 1) for v, n in drawn], **kw)


VARIANT_RE = r"_rho[0-9.]+_seed\d+(_split\w+?(?=_|$))?"


def load(runs: Path) -> pd.DataFrame:
    rows = []
    for f in runs.glob("*/metrics.json"):
        try:
            m = json.loads(f.read_text())
            p = f.parent / "pooled.json"
            if p.is_file():
                m.update({k: v for k, v in json.loads(p.read_text()).items() if k.startswith(("pooled_", "age_corr"))})
        except (OSError, json.JSONDecodeError):  # run still being written (e.g. by a sweep on another machine)
            print(f"skip {f.parent.name}: not readable yet")
            continue
        m["variant"] = re.sub(VARIANT_RE, "", f.parent.name)
        m.setdefault("splits", "splits")
        rows.append(m)
    return pd.DataFrame(rows)


def lines(ax, df, col, variants, ref=None, ylabel=""):
    """Plot one line per variant; return [(variant, number of rho values plotted)] for legend()."""
    drawn = []
    for v in variants:
        g = df[df.variant == v].groupby("rho")[col].agg(["mean", "std", "count"]).reset_index()
        if g.empty or g["mean"].isna().all():
            continue
        c, mk, ls = STYLE.get(v, ("k", "o", "-"))
        ax.errorbar(g["rho"], g["mean"], yerr=g["std"].where(g["count"] > 1), color=c, marker=mk, ls=ls,
                    ms=MS.get(mk, 6), capsize=3, label=LABELS.get(v, v))
        drawn.append((v, int(g["mean"].notna().sum())))
    if ref is not None:
        ax.axhline(ref, color="k", lw=0.8, alpha=0.5)
    ax.set_xlabel("site–age correlation ρ")
    ax.set_ylabel(ylabel)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 0.9])
    return drawn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="../runs")
    ap.add_argument("--data", default="../data/processed")
    # fm_cond_eta1_rw_s3k is excluded by default: its rho=0.75 run used an earlier age embedding
    ap.add_argument("--variants", nargs="*", default=[v for v in LABELS if v != "fm_cond_eta1_rw_s3k"])
    ap.add_argument("--example-variant", default="fm_uncond_s3k")
    ap.add_argument("--example-rho", type=float, default=0.75)
    ap.add_argument("--tradeoff-rhos", type=float, nargs="*", default=[0.5, 0.75, 0.9])
    ap.add_argument("--curve-variants", nargs="*", default=MAIN, help="methods drawn in fig1-fig3")
    args = ap.parse_args()
    runs = Path(args.runs)
    out = runs / "figures"
    out.mkdir(exist_ok=True)
    df = load(runs)
    variants = [v for v in args.variants if v in set(df.variant)]
    curves = [v for v in args.curve_variants if v in set(df.variant)]

    def save(fig, name):
        fig.savefig(out / f"{name}.png", dpi=200)
        fig.savefig(out / f"{name}.pdf")
        plt.close(fig)
    print(f"{len(df)} runs; plotting {variants}")

    # results table
    cols = [c for c in ["site_auc", "csf_age_shift_years", "gm_age_shift_years", "probe_age_shift_years",
                        "ov_csf_age_shift_years", "ov_gm_age_shift_years", "ov_probe_age_shift_years",
                        "gm_slope_retention", "pooled_gm_retention", "pooled_csf_retention", "intensity_w1"] if c in df]
    tab = df[df.variant.isin(variants)].groupby(["variant", "rho"])[cols].agg(["mean", "std", "count"]).round(3)
    tab.to_csv(out / "results_table.csv")

    # fig 1: apparent aging on the age-matched test set
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (c, t) in zip(axes, [("csf_age_shift_years", "CSF fraction"), ("gm_age_shift_years", "GM fraction"),
                                 ("probe_age_shift_years", "Brain-age probe")]):
        drawn = lines(ax, df, c, curves, ref=0, ylabel="apparent aging of site-A scans (years)")
        ax.set_title(t)
    legend(axes[0], drawn, fontsize=8)
    fig.tight_layout(); save(fig, "fig1_age_shift")

    # fig 2: pooled-study slope retention
    if "pooled_gm_retention" in df:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
        for ax, (c, t) in zip(axes, [("pooled_gm_retention", "Gray matter fraction ~ age"),
                                     ("pooled_csf_retention", "CSF fraction ~ age")]):
            drawn = lines(ax, df, c, curves, ref=1, ylabel="proportion of true age slope kept")
            ax.set_title(t); ax.set_ylim(0, 1.2)
        legend(axes[0], drawn, fontsize=8)
        fig.tight_layout(); save(fig, "fig2_pooled_slope")

    # fig 3: site removal
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    drawn = lines(ax, df, "site_auc", curves, ref=0.5, ylabel="site classifier AUC (0.5 = no site signal)")
    ax.set_ylim(0.45, 1.02); legend(ax, drawn, fontsize=8)
    fig.tight_layout(); save(fig, "fig3_site_auc")

    # fig 4: example harmonized slices
    ev, er = args.example_variant, args.example_rho
    pick = lambda rho: df[(df.variant == ev) & (np.isclose(df.rho, rho)) & (df.splits == "splits")]
    r0, r1 = pick(0.0), pick(er)
    have = lambda r: len(r) and (runs / r.iloc[0]["run"] / "harmonized_test_A.npz").is_file()
    if have(r0) and have(r1):
        d = np.load(Path(args.data) / "slices_64.npz", allow_pickle=True)
        raw = dict(zip(d["participant_id"], d["images"].astype(np.float32)))
        age = dict(zip(d["participant_id"], d["age"]))
        h0 = np.load(runs / r0.iloc[0]["run"] / "harmonized_test_A.npz")
        h1 = np.load(runs / r1.iloc[0]["run"] / "harmonized_test_A.npz")
        m0 = dict(zip(h0["participant_id"], h0["images"].astype(np.float32)))
        m1 = dict(zip(h1["participant_id"], h1["images"].astype(np.float32)))
        ids = sorted(set(m0) & set(m1), key=lambda p: age[p])
        ids = [ids[i] for i in np.linspace(0, len(ids) - 1, 4).astype(int)]
        zi = raw[ids[0]].shape[0] // 2
        rows = [("site A (raw)", lambda p: raw[p][zi]), (f"harmonized, ρ = 0", lambda p: m0[p][zi]),
                (f"harmonized, ρ = {er:g}", lambda p: m1[p][zi]),
                (f"ρ = {er:g} minus ρ = 0", lambda p: m1[p][zi] - m0[p][zi])]
        fig, axes = plt.subplots(len(rows), len(ids), figsize=(2.3 * len(ids), 2.3 * len(rows)))
        for r, (title, f) in enumerate(rows):
            for c, p in enumerate(ids):
                img = f(p)
                diff = r == len(rows) - 1
                axes[r, c].imshow(img, cmap="RdBu_r" if diff else "gray", vmin=-0.3 if diff else 0, vmax=0.3 if diff else 1)
                axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
                if r == 0:
                    axes[r, c].set_title(f"age {age[p]:.0f}", fontsize=9)
                if c == 0:
                    axes[r, c].set_ylabel(title, fontsize=9)
        fig.tight_layout(); save(fig, "fig4_examples")
    # fig 5: tradeoff, site removal vs biology kept, every method/strength at each rho
    if "pooled_gm_retention" in df:
        rhos = [r for r in sorted(df.rho.unique()) if any(np.isclose(r, t) for t in args.tradeoff_rhos)]
        fig, axes = plt.subplots(1, len(rhos), figsize=(4.2 * len(rhos), 4), squeeze=False)
        for ax, rho in zip(axes[0], rhos):
            sub = df[np.isclose(df.rho, rho) & df.variant.isin(variants)]
            for v, g in sub.groupby("variant"):
                c, mk, _ = STYLE.get(v, ("k", "o", "-"))
                ax.errorbar(g["site_auc"].mean(), g["pooled_gm_retention"].mean(),
                            xerr=g["site_auc"].std() if len(g) > 1 else None,
                            yerr=g["pooled_gm_retention"].std() if len(g) > 1 else None,
                            color=c, marker=mk, ms=MS.get(mk, 6) + 2, capsize=3, label=LABELS.get(v, v))
            dd = sub[sub.variant.str.startswith("ddib_s")].groupby("variant")[["site_auc", "pooled_gm_retention"]].mean().sort_index()
            if len(dd) > 1:
                ax.plot(dd["site_auc"], dd["pooled_gm_retention"], ":", color=DDIB_LINE)
            ax.set_title(f"ρ = {rho:g}"); ax.set_xlabel("site AUC (lower = better)"); ax.set_ylim(0, 1.15)
            ax.axhline(1, color="k", lw=0.6, alpha=0.5)
        axes[0, 0].set_ylabel("pooled GM age slope kept (higher = better)")
        present = set(df[df.rho.isin(rhos)].variant)
        hs = [handle(v, line=False, ms=MS.get(STYLE.get(v, "kok")[1], 6) + 2) for v in variants if v in present]
        fig.legend(handles=hs, fontsize=8, loc="lower center", ncol=min(5 if len(rhos) > 2 else 3, len(hs)), frameon=False)
        fig.tight_layout(rect=(0, 0.2 if len(rhos) <= 2 else 0.14, 1, 1)); save(fig, "fig5_tradeoff")
    print(f"saved figures and results_table.csv to {out}")


if __name__ == "__main__":
    main()
