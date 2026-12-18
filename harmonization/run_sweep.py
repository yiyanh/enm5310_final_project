"""Run every method at every rho (and seed), resumably, and collect results.

A run whose folder already has metrics.json is skipped, so rerunning the same
command resumes an interrupted sweep. Arguments after -- are passed to train.py.

Usage
  python run_sweep.py --data ../data/processed --out ../runs
  python run_sweep.py --methods none histmatch fm_uncond fm_cond_rw --rhos 0 0.5 0.9 --steps 20000
  python run_sweep.py --methods none histmatch -- --splits splits_seed1
  python run_sweep.py --summarize-only
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import train

# Short names -> extra train.py flags
METHODS = {
    "none": ["--method", "none"],
    "histmatch": ["--method", "histmatch"],
    "fm_uncond": ["--method", "fm_uncond"],
    "fm_uncond_rw": ["--method", "fm_uncond", "--reweight"],
    "fm_cond": ["--method", "fm_cond"],
    "fm_cond_rw": ["--method", "fm_cond", "--reweight"],
    "fm_cond_rw_ov": ["--method", "fm_cond", "--reweight", "--overlap-only"],
}


def summarize(out: Path):
    rows = [json.loads(p.read_text()) for p in out.glob("*/metrics.json")]
    if not rows:
        print("no finished runs yet"); return None
    df = pd.DataFrame(rows)
    # variant = run name without rho and seed, so tags (e.g. _s3k) stay separate
    df["variant"] = df["run"].str.replace(r"_rho[0-9.]+_seed\d+(_split\w+?(?=_|$))?", "", regex=True)
    cols = ["gm_slope_retention", "csf_slope_retention", "probe_slope_retention", "site_auc", "intensity_w1"]
    table = df.groupby(["variant", "rho"])[cols].agg(["mean", "std", "count"]).round(3)
    df.to_csv(out / "all_results.csv", index=False)
    table.to_csv(out / "summary.csv")
    print(df.groupby(["variant", "rho"])[cols].mean().round(3).to_string())
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 4, figsize=(18, 4))
        for ax, c in zip(axes, ["gm_slope_retention", "csf_slope_retention", "probe_slope_retention", "site_auc"]):
            for v, g in df.groupby("variant"):
                m = g.groupby("rho")[c].agg(["mean", "std"]).reset_index()
                ax.errorbar(m["rho"], m["mean"], yerr=m["std"].fillna(0), marker="o", capsize=3, label=v)
            ax.axhline(0.5 if c == "site_auc" else 1.0, color="gray", ls="--", lw=1)
            ax.set_xlabel("site-age correlation rho"); ax.set_title(c)
        axes[0].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(out / "summary.png", dpi=120); plt.close(fig)
        print(f"saved {out / 'summary.png'}")
    except ImportError:
        pass
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/processed")
    ap.add_argument("--out", default="../runs")
    ap.add_argument("--methods", nargs="+", default=["none", "histmatch", "fm_uncond", "fm_cond_rw"], choices=list(METHODS))
    ap.add_argument("--rhos", type=float, nargs="+", default=[0, 0.25, 0.5, 0.75, 0.9])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("extra", nargs=argparse.REMAINDER, help="anything after -- is passed to train.py")
    a = ap.parse_args()
    out = Path(a.out)
    extra = [x for x in a.extra if x != "--"]

    if not a.summarize_only:
        for rho in a.rhos:
            for meth in a.methods:
                for seed in a.seeds:
                    argv = ["--data", a.data, "--out", a.out, "--rho", str(rho), "--seed", str(seed),
                            "--steps", str(a.steps), "--batch", str(a.batch), *METHODS[meth], *extra]
                    name = train.run_name(train.get_args(argv))
                    if (out / name / "metrics.json").is_file():
                        print(f"skip {name} (done)"); continue
                    print(f"\n===== {name} =====")
                    train.main(argv)
    summarize(out)


if __name__ == "__main__":
    main()
