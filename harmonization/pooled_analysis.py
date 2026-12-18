"""Pooled-study analysis: harmonize the confounded study data, pool both sites, fit age.

For each finished run (none / histmatch / fm_*), this takes the site-A scans
that this rho's study has (train + val roles), maps them to site B with that
run's harmonizer, pools them with the real site-B scans of the same study, and
fits tissue fraction ~ age on the pooled data (no site covariate, because the
point of harmonizing is to not need one). Compared with the true age slope.

Under site-age confounding (site A young, site B old), a harmonizer that makes
site-A scans look older flattens the pooled age slope. The age-matched test set
cannot show this, because there a constant shift is uncorrelated with age.

This is in-sample by design: the site-A scans are the ones the harmonizer was
trained on (train, 51 per site) or validated on (val, 9 per site), as in a real
study that harmonizes its own data. The test scans are never used here.

No retraining: flow-matching runs are reloaded from their ckpt.pt.

Usage
  python pooled_analysis.py                     # every run in ../runs
  python pooled_analysis.py --runs ../runs --only fm_uncond_rho0.50_seed0_s3k
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import fm
from data import from_model_range, load_split
from evaluate_run import M
from model import LocalNet, UNet
from train import harmonize_fm, pick_device


def load_model(run: Path, device):
    ck = torch.load(run / "ckpt.pt", map_location="cpu", weights_only=False)
    a = ck["args"]
    cond = a["method"] == "fm_cond"
    if a.get("arch", "unet") == "local":
        net = LocalNet(ck["n_slices"], cond, n_layers=a.get("local_layers", 3), age_mean=ck["age_mean"], age_std=ck["age_std"])
    else:
        net = UNet(ck["n_slices"], cond, img_size=a["size"], age_mean=ck["age_mean"], age_std=ck["age_std"])
    net.load_state_dict(ck["ema"])
    return net.to(device).eval()


def pooled_slope(y_a, age_a, y_b, age_b):
    return M.slope(np.r_[y_a, y_b], np.r_[age_a, age_b])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="../runs")
    ap.add_argument("--data", default=None, help="default: the --data each run was trained with, else ../data/processed")
    ap.add_argument("--only", nargs="*", default=None, help="run folder names to process")
    ap.add_argument("--ode-steps", type=int, default=50)
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    runs = Path(args.runs)
    device = pick_device()
    cache = {}
    rows = []
    for cfg_path in sorted(runs.glob("*/config.json")):
        run = cfg_path.parent
        if args.only and run.name not in args.only:
            continue
        if not (run / "metrics.json").is_file():
            continue
        out_file = run / "pooled.json"
        if out_file.is_file() and not args.redo:
            rows.append(json.loads(out_file.read_text())); continue
        a = json.loads(cfg_path.read_text())
        data_dir = Path(args.data or a["data"])
        if not (data_dir / f"slices_{a['size']}.npz").is_file():
            # data path from config.json not found on this machine: use ../data/processed
            data_dir = Path(__file__).resolve().parent.parent / "data" / "processed"
        splits = a.get("splits", "splits")
        key = (str(data_dir), a["rho"], a["size"], splits)
        if key not in cache:
            d = load_split(data_dir, a["rho"], a["size"], splits=splits)
            S, sz = d["n_slices"], a["size"]
            to_scans = lambda s: from_model_range(s.x.numpy()).reshape(-1, S, sz, sz)
            A = {k: d[f"A_{k}"] for k in ("train", "val")}
            B = {k: d[f"B_{k}"] for k in ("train", "val")}
            xa = np.concatenate([to_scans(A["train"]), to_scans(A["val"])])
            xb = np.concatenate([to_scans(B["train"]), to_scans(B["val"])])
            age_a = np.r_[A["train"].age.numpy()[::S], A["val"].age.numpy()[::S]]
            age_b = np.r_[B["train"].age.numpy()[::S], B["val"].age.numpy()[::S]]
            truth = json.loads((data_dir / "eval" / "ground_truth.json").read_text())
            cache[key] = dict(d=d, xa=xa, xb=xb, xa_train=to_scans(A["train"]), xb_train=to_scans(B["train"]), age_a=age_a, age_b=age_b, tis_b=M.tissue_table(xb), truth=truth)
        c = cache[key]
        if a["method"] == "none":
            harm = c["xa"]
        elif a["method"] == "histmatch":
            harm = M.histogram_match(c["xa"], c["xb_train"], x_fit=c["xa_train"])
        elif a["method"] == "ddib":
            from ddib import ddib_harmonize, load_ddib
            ck = Path(a["ckpt"])
            if not ck.is_file():  # moved folder: model dir is a sibling run folder
                ck = run.parent / run.name.replace(f"ddib_s{a['strength']:.2f}", "ddib_model") / "ckpt.pt"
            net = load_ddib(ck, device)
            parts = [from_model_range(ddib_harmonize(net, c["d"][f"A_{role}"], device, a["strength"], a["ode_steps"])).reshape(-1, *c["xa"].shape[1:])
                     for role in ("train", "val")]
            harm = np.concatenate(parts)
        else:
            if not (run / "ckpt.pt").is_file():
                continue
            try:
                net = load_model(run, device)
            except RuntimeError as e:  # checkpoint from an older model version
                print(f"skip {run.name}: cannot load checkpoint ({str(e).splitlines()[0][:80]})"); continue
            parts = []
            for role in ("train", "val"):
                s = c["d"][f"A_{role}"]
                parts.append(from_model_range(harmonize_fm(net, s, device, args.ode_steps)).reshape(-1, *c["xa"].shape[1:]))
            harm = np.concatenate(parts)
        tis_a = M.tissue_table(harm)
        tis_raw = M.tissue_table(c["xa"]) if a["method"] != "none" else tis_a
        r = {"splits": splits, "run": run.name, "variant": re.sub(r"_rho[0-9.]+_seed\d+(_split\w+?(?=_|$))?", "", run.name), "rho": a["rho"],
             "n_A": len(harm), "n_B": len(c["xb"]),
             "age_corr_site": float(np.corrcoef(np.r_[np.zeros(len(harm)), np.ones(len(c["xb"]))], np.r_[c["age_a"], c["age_b"]])[0, 1])}
        for k, name in ((0, "csf"), (1, "gm")):
            b, se = pooled_slope(tis_a[:, k], c["age_a"], c["tis_b"][:, k], c["age_b"])
            r[f"pooled_{name}_slope"], r[f"pooled_{name}_slope_se"] = b, se
            r[f"pooled_{name}_retention"] = b / c["truth"][f"{name}_slope"]
            # apparent aging of site-A scans caused by harmonization, in years
            r[f"{name}_shift_vs_raw_years"] = float((tis_a[:, k].mean() - tis_raw[:, k].mean()) / c["truth"][f"{name}_slope"])
        out_file.write_text(json.dumps(r, indent=2))
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}))
        rows.append(r)
    if rows:
        df = pd.DataFrame(rows).sort_values(["variant", "rho"])
        df.to_csv(runs / "pooled_summary.csv", index=False)
        print(df[["variant", "rho", "pooled_gm_retention", "pooled_csf_retention", "gm_shift_vs_raw_years", "csf_shift_vs_raw_years"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
