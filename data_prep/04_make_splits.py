"""Build site-age-confounded training sets plus an unconfounded test set.

Design (one run = one --seed = one split folder):
  * TEST: drawn first and shared by every rho in this folder, so results are
    comparable across rho. Age-matched between the two sites (in each 5-year
    age bin, floor(test_frac * min(n_A, n_B)) per site), so site and age are
    uncorrelated in test. It measures (a) how much of the age effect
    survives harmonization and (b) how much site information is left.
    A different --seed draws a different test set.
  * TRAIN/VAL for each rho: from the remaining scans, draw the same number of
    scans per site, tilting site A toward younger and site B toward older
    subjects until corr(site, age) ~= rho (point-biserial, site B = 1).
    Then split those subjects 85/15 into train/val, stratified by site.
  Every split is by subject, so slices of one person never cross splits.
  With sites 10/24 and --n-per-site 60: 26 test, 51 train, 9 val per site.

Very high rho may be unreachable for a given pair of sites; the script reports
the rho it actually achieved.

Output (PREP_OUT/splits/):
  rho_<rho>.csv    participant_id, site, site_label (A/B), age, sex, role
  summary.csv      target vs achieved rho, ages per site and role

Usage:
    python 04_make_splits.py --site-a 10 --site-b 24 --n-per-site 60
    python 04_make_splits.py --site-a 10 --site-b 24 --n-per-site 60 --seed 1 --out-name splits_seed1
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import OUT_ROOT, SITE_COL

AGE_BINS = np.arange(0, 100, 5)


def age_matched_test(df: pd.DataFrame, frac: float, rng) -> pd.Index:
    df = df.assign(bin=pd.cut(df["age"], AGE_BINS, right=False))
    picked = []
    for _, g in df.groupby("bin", observed=True):
        a, b = g[g.site_label == "A"], g[g.site_label == "B"]
        k = int(np.floor(frac * min(len(a), len(b))))
        if k == 0:
            continue
        picked += list(rng.choice(a.index, k, replace=False)) + list(rng.choice(b.index, k, replace=False))
    return pd.Index(picked)


def tilted_draw(pool: pd.DataFrame, n: int, beta: float, rng) -> pd.Index:
    z = (pool["age"] - pool["age"].mean()) / pool["age"].std()
    idx = []
    for lab, sign in (("A", -1.0), ("B", 1.0)):
        g = pool[pool.site_label == lab]
        logits = sign * beta * z.loc[g.index].to_numpy()
        w = np.exp(logits - logits.max())
        idx += list(rng.choice(g.index, n, replace=False, p=w / w.sum()))
    return pd.Index(idx)


def corr(df: pd.DataFrame) -> float:
    return float(np.corrcoef((df.site_label == "B").astype(float), df["age"])[0, 1])


def draw_for_rho(pool, n, rho, seed, n_mc=30):
    def mean_corr(beta):
        r = np.random.default_rng(seed + 1000)
        return np.mean([corr(pool.loc[tilted_draw(pool, n, beta, r)]) for _ in range(n_mc)])

    lo, hi = 0.0, 1.0
    while mean_corr(hi) < rho and hi < 64:
        hi *= 2
    for _ in range(25):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mean_corr(mid) < rho else (lo, mid)
    beta = (lo + hi) / 2
    # Several candidate draws at that beta; keep the one closest to the target.
    r = np.random.default_rng(seed)
    best = min((tilted_draw(pool, n, beta, r) for _ in range(50)), key=lambda ix: abs(corr(pool.loc[ix]) - rho))
    return best, beta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site-a", type=int, required=True)
    ap.add_argument("--site-b", type=int, required=True)
    ap.add_argument("--rhos", type=float, nargs="+", default=[0, 0.25, 0.5, 0.75, 0.9])
    ap.add_argument("--test-frac", type=float, default=0.2, help="per 5-year age bin, hold out floor(frac * min(n_A, n_B)) scans from each site for test")
    ap.add_argument("--n-per-site", type=int, default=None, help="training-pool draws per site (default: 60%% of the smaller site's pool)")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-name", default="splits", help="output folder under PREP_OUT, e.g. splits_seed1 for a second random split")
    ap.add_argument("--size", type=int, default=64, help="slice size used in step 3; its meta file restricts splits to scans you have")
    ap.add_argument("--meta", default=None, help="explicit path to a slices_<size>_meta.csv (overrides --size)")
    args = ap.parse_args()

    meta = Path(args.meta) if args.meta else OUT_ROOT / f"slices_{args.size}_meta.csv"
    if not meta.is_file():
        raise SystemExit(f"{meta} not found. Run 03_extract_slices.py --sites ... first (it writes this file).")
    print(f"Using scans listed in {meta}")
    df = pd.read_csv(meta)
    df = df[df[SITE_COL].isin([args.site_a, args.site_b])].copy()
    df["site_label"] = np.where(df[SITE_COL] == args.site_a, "A", "B")
    df = df.reset_index(drop=True)
    rng = np.random.default_rng(args.seed)

    test_idx = age_matched_test(df, args.test_frac, rng)
    pool = df.drop(test_idx)
    pool_sizes = pool.site_label.value_counts().reindex(["A", "B"], fill_value=0)
    n = args.n_per_site or int(0.6 * pool_sizes.min())
    if n < 1 or pool_sizes.min() < n:
        raise SystemExit(f"Not enough scans left after the test split (pool sizes {pool_sizes.to_dict()}, need {n} per site).")
    print(f"site A={args.site_a}: {sum(df.site_label == 'A')} scans, site B={args.site_b}: {sum(df.site_label == 'B')} scans")
    print(f"test: {len(test_idx)} scans (age-matched, corr={corr(df.loc[test_idx]):+.2f}); drawing {n} per site for train/val")

    out_dir = OUT_ROOT / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for rho in args.rhos:
        idx, beta = draw_for_rho(pool, n, rho, args.seed)
        chosen = pool.loc[idx].copy()
        achieved = corr(chosen)
        chosen["role"] = "train"
        for lab in ("A", "B"):
            g = chosen[chosen.site_label == lab]
            val = rng.choice(g.index, int(round(args.val_frac * len(g))), replace=False)
            chosen.loc[val, "role"] = "val"
        test = df.loc[test_idx].assign(role="test")
        split = pd.concat([chosen, test])[["participant_id", SITE_COL, "site_label", "age", "sex", "role"]]
        split = split.rename(columns={SITE_COL: "site"})
        split.to_csv(out_dir / f"rho_{rho:.2f}.csv", index=False)

        flag = "" if abs(achieved - rho) < 0.05 else "  <-- could not reach target with these sites"
        print(f"rho target {rho:.2f}  achieved {achieved:+.3f}  (beta={beta:.2f}){flag}")
        row = {"rho_target": rho, "rho_achieved": round(achieved, 3), "beta": round(beta, 3), "n_per_site": n}
        for lab in ("A", "B"):
            a = chosen.loc[chosen.site_label == lab, "age"]
            row[f"age_mean_{lab}"], row[f"age_min_{lab}"], row[f"age_max_{lab}"] = round(a.mean(), 1), a.min(), a.max()
        rows.append(row)

    pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)
    print(f"Saved splits to {out_dir}")


if __name__ == "__main__":
    main()
