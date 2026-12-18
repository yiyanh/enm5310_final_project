"""Download OpenBHB participants.tsv and summarise every acquisition site.

OpenBHB's own train/test split is not used: all 3,984 scans are pooled and the
site-age-confounded splits are built by 04_make_splits.py.

Usage:
    python 01_survey_sites.py                 # table of all sites
    python 01_survey_sites.py --min-n 60      # only sites with >= 60 scans
    python 01_survey_sites.py --plot          # also save age histograms per site
"""
from __future__ import annotations

import argparse

import numpy as np

from common import OUT_ROOT, SITE_COL, load_participants


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-n", type=int, default=0, help="hide sites with fewer scans")
    ap.add_argument("--plot", action="store_true", help="save per-site age histograms")
    args = ap.parse_args()

    df = load_participants()
    print(f"{len(df)} scans, columns: {list(df.columns)}")
    print("OpenBHB split counts (we will not use these):")
    print(df["split"].value_counts().to_string(), "\n")

    extra = [c for c in ("study", "site", "tiv") if c in df.columns and c != SITE_COL]
    g = df.groupby(SITE_COL)
    summary = g.agg(
        n=("participant_id", "size"),
        age_min=("age", "min"),
        age_q25=("age", lambda a: np.percentile(a, 25)),
        age_median=("age", "median"),
        age_q75=("age", lambda a: np.percentile(a, 75)),
        age_max=("age", "max"),
        frac_female=("sex", lambda s: (s.astype(str).str.lower().str.startswith(("f", "1"))).mean()),
    )
    for c in extra:
        if c != "tiv":
            summary[c] = g[c].agg(lambda s: ",".join(sorted(map(str, s.unique()))[:3]))
    summary["age_span"] = summary["age_max"] - summary["age_min"]
    summary = summary[summary["n"] >= args.min_n].sort_values(["age_span", "n"], ascending=False)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    out = OUT_ROOT / "site_summary.csv"
    summary.round(1).to_csv(out)
    with_pd_opts = summary.round(1).to_string()
    print(with_pd_opts)
    print(f"\nSaved {out}")
    print(
        "\nPick two sites that both have many scans and a wide, overlapping age range "
        "(rho = 0 needs both sites to cover the same ages). Ideally same field strength."
    )

    if args.plot:
        import matplotlib.pyplot as plt

        sites = summary.index[:16]
        fig, axes = plt.subplots(4, 4, figsize=(14, 10), sharex=True)
        for ax, s in zip(axes.flat, sites):
            ax.hist(df.loc[df[SITE_COL] == s, "age"], bins=np.arange(5, 95, 5))
            ax.set_title(f"site {s} (n={summary.loc[s, 'n']})", fontsize=9)
        fig.supxlabel("age")
        fig.tight_layout()
        fig.savefig(OUT_ROOT / "site_age_hist.png", dpi=120)
        print(f"Saved {OUT_ROOT / 'site_age_hist.png'}")


if __name__ == "__main__":
    main()
