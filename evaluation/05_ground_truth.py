"""Ground truth, the brain-age probe, and the reference baselines.

Run once after data_prep (needs slices_<size>.npz and splits/rho_*.csv).

Steps
  1. Checks the slice-level tissue measures against the 3D CAT12 gray-matter
     volume (gmv / tiv in participants.tsv), to confirm that the 2D measure
     tracks the 3D anatomy.
  2. Ground-truth age slopes, measured on REAL site-B scans (the target space a
     harmonizer maps into): CSF and GM fraction vs age (all site-B scans), and
     brain-age-probe slope (cross-validated over all site-B scans). These use
     every site-B scan, so they do not depend on the split and are shared by
     every experiment.
  3. Trains the brain-age probe on real site-B scans that are not in the
     seed-0 test set (splits/), and saves it. The test set is the same for every
     rho within a split folder, but each split seed has its own, so the training
     scripts (harmonization/evaluate_run.py) refit the probe on the non-test
     site-B scans of whichever split folder they use.
  4. Scores two baselines with metrics.evaluate() on the seed-0 test set:
     'no harmonization' (raw site-A test scans) and classical histogram matching to site B (one map
     per site, and per image).

Output (PREP_OUT/eval/): ground_truth.json, age_probe.joblib,
baseline_no_harmonization.json,
baseline_histogram_matching[_per_image].json, tissue_vs_age.png

Usage:
    python 05_ground_truth.py
    python 05_ground_truth.py --size 128
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import metrics as M

OUT_ROOT = Path(os.environ.get("PREP_OUT", Path(__file__).resolve().parent.parent / "data" / "processed"))


def load(size: int):
    d = np.load(OUT_ROOT / f"slices_{size}.npz")
    meta = pd.read_csv(OUT_ROOT / f"slices_{size}_meta.csv")
    split = pd.read_csv(OUT_ROOT / "splits" / "rho_0.00.csv")
    x = d["images"].astype(np.float32)
    pid = d["participant_id"]
    lab = split.set_index("participant_id")["site_label"]
    meta = meta.set_index("participant_id").loc[pid].reset_index()
    a_sites = split.loc[split.site_label == "A", "site"].unique()
    meta["site_label"] = np.where(meta["siteXacq"].isin(a_sites), "A", "B")
    test_ids = set(split.loc[split.role == "test", "participant_id"])
    meta["is_test"] = meta["participant_id"].isin(test_ids)
    assert (meta.loc[meta.participant_id.isin(lab.index), "site_label"].values
            == lab.loc[meta.loc[meta.participant_id.isin(lab.index), "participant_id"]].values).all()
    return x, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=64)
    args = ap.parse_args()

    x, meta = load(args.size)
    age = meta["age"].to_numpy(dtype=float)
    out_dir = OUT_ROOT / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    A, B = (meta.site_label == "A").to_numpy(), (meta.site_label == "B").to_numpy()
    test = meta.is_test.to_numpy()
    print(f"{A.sum()} site-A and {B.sum()} site-B scans; test = {(A & test).sum()} A + {(B & test).sum()} B")

    print("Tissue fractions for every scan (a minute or two)...")
    tis = M.tissue_table(x)

    # 1. Agreement of the 2D measure with 3D gray-matter volume.
    check = {}
    if {"gmv", "tiv"}.issubset(meta.columns):
        gm3d = (meta["gmv"] / meta["tiv"]).to_numpy()
        for s, m in (("A", A), ("B", B)):
            check[f"corr_slice_gm_vs_3d_gm_frac_{s}"] = float(np.corrcoef(tis[m, 1], gm3d[m])[0, 1])
            check[f"3d_gmv_slope_mL_per_year_{s}"] = M.slope(meta.loc[m, "gmv"].to_numpy(), age[m])[0]

    # 2. Ground truth in site-B space.
    truth = {}
    for k, name in ((0, "csf"), (1, "gm")):
        truth[f"{name}_slope"], truth[f"{name}_slope_se"] = M.slope(tis[B, k], age[B])
        truth[f"{name}_slope_siteA_own_contrast"] = M.slope(tis[A, k], age[A])[0]

    # 3. Brain-age probe on real site-B, non-test scans.
    probe = M.fit_age_probe(x[B & ~test], age[B & ~test])
    joblib.dump(probe, out_dir / "age_probe.joblib")
    # The probe's own slope on real site-B data, from 5-fold out-of-fold
    # predictions over all site-B scans (less noisy than the 26 test scans alone).
    from sklearn.base import clone
    from sklearn.model_selection import cross_val_predict
    pred_b = cross_val_predict(clone(probe), M._flat(x[B]), age[B], cv=5)
    truth["probe_slope"], truth["probe_slope_se"] = M.slope(pred_b, age[B])
    truth["probe_mae_on_real_B"] = float(np.mean(np.abs(pred_b - age[B])))
    truth.update(check)
    (out_dir / "ground_truth.json").write_text(json.dumps(truth, indent=2))

    # 4. No-harmonization baseline on the test set.
    base = M.evaluate(x[A & test], age[A & test], x[B & test], age[B & test], probe, truth)
    (out_dir / "baseline_no_harmonization.json").write_text(json.dumps(base, indent=2))

    # Classical baseline: histogram matching to site B (reference = non-test site-B scans).
    # Here the site-level map is fit on all non-test site-A scans (no confounding);
    # train.py refits it on each rho's training scans.
    hm = M.histogram_match(x[A & test], x[B & ~test], x_fit=x[A & ~test])
    hm_res = M.evaluate(hm, age[A & test], x[B & test], age[B & test], probe, truth)
    (out_dir / "baseline_histogram_matching.json").write_text(json.dumps(hm_res, indent=2))
    hmi = M.histogram_match(x[A & test], x[B & ~test], per_image=True)
    hmi_res = M.evaluate(hmi, age[A & test], x[B & test], age[B & test], probe, truth)
    (out_dir / "baseline_histogram_matching_per_image.json").write_text(json.dumps(hmi_res, indent=2))

    print("\nGround truth (real site-B):")
    for k, v in truth.items():
        print(f"  {k:40s} {v:+.4f}")
    print("\nNo harmonization (raw site-A test scans vs real site-B):")
    for k, v in base.items():
        print(f"  {k:40s} {v:+.4f}")
    for title, res in (("Histogram matching, one map per site", hm_res), ("Histogram matching, per image", hmi_res)):
        print(f"\n{title}:")
        for k, v in res.items():
            print(f"  {k:40s} {v:+.4f}")
    print(f"\nSaved to {out_dir}")

    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, k, name in ((axes[0], 0, "CSF fraction"), (axes[1], 1, "GM fraction")):
            for s, m, c in (("A", A, "tab:blue"), ("B", B, "tab:orange")):
                ax.scatter(age[m], tis[m, k], s=8, alpha=0.6, c=c, label=f"site {s}")
            ax.set_xlabel("age"); ax.set_ylabel(name); ax.legend()
        fig.tight_layout(); fig.savefig(out_dir / "tissue_vs_age.png", dpi=120)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
