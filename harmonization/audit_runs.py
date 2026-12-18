"""Inventory every run in ../runs: what settings and code version produced it.

Writes runs/run_inventory.csv with one row per run folder:
  run, variant, method, rho, splits, steps, batch, lr, sigma, eta, reweight,
  overlap_only, arch, ode_steps, eval_every, tag, strength,
  age_embedding  ('smooth9' = [a, sin, cos] x 4 low frequencies, as in model.py;
                  'other(<dim>)' = an older embedding; '-' = model has no age input),
  has_ckpt, has_metrics, has_pooled,
  ckpt_time (file modification time, UTC)
and prints the rows that break the main roster (see ROSTER below).

No GPU needed; it only reads config.json and the checkpoint's tensor shapes.

Usage:  python audit_runs.py [--runs ../runs]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from pathlib import Path

import pandas as pd

VARIANT_RE = r"_rho[0-9.]+_seed\d+(_split\w+?(?=_|$))?"

# The settings every main-roster run should share.
ROSTER = dict(steps=3000, batch=64, lr=2e-4, size=64)


def age_embedding(ckpt: Path) -> str:
    try:
        import torch
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)["ema"]
    except Exception as e:  # noqa: BLE001
        return f"unreadable({type(e).__name__})"
    if "age_mlp.0.weight" not in sd:
        return "site" if "site_emb.weight" in sd else "-"
    dim = sd["age_mlp.0.weight"].shape[1]
    if dim == 9 and "age_freqs" in sd and [round(float(f), 3) for f in sd["age_freqs"]] == [0.25, 0.5, 1.0, 2.0]:
        return "smooth9"
    return f"other({dim})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="../runs")
    a = ap.parse_args()
    runs = Path(a.runs)
    rows = []
    for cfg_path in sorted(runs.glob("*/config.json")):
        run = cfg_path.parent
        c = json.loads(cfg_path.read_text())
        method = c.get("method", "ddib_model" if run.name.startswith("ddib_model") else "?")
        ck = Path(c["ckpt"]) if method == "ddib" and c.get("ckpt") else run / "ckpt.pt"
        if method == "ddib" and not ck.is_file():
            ck = run.parent / re.sub(r"^ddib_s[0-9.]+", "ddib_model", run.name) / "ckpt.pt"
        log = run / "train_log.json"
        rows.append({
            "run": run.name,
            "variant": re.sub(VARIANT_RE, "", run.name),
            "method": method, "rho": c.get("rho"), "splits": c.get("splits", "splits"),
            "steps": c.get("steps") if method not in ("none", "histmatch") else None,
            "batch": c.get("batch"), "lr": c.get("lr"),
            "sigma": c.get("sigma", 0.0 if method.startswith("ddib") else None),
            "eta": c.get("eta") if method == "fm_cond" else None,
            "reweight": c.get("reweight"), "overlap_only": c.get("overlap_only"),
            "arch": c.get("arch", "unet"), "ode_steps": c.get("ode_steps"),
            "eval_every": c.get("eval_every"), "tag": c.get("tag"), "strength": c.get("strength"),
            "age_embedding": age_embedding(ck) if ck.is_file() else "-",
            "has_ckpt": ck.is_file(), "has_metrics": (run / "metrics.json").is_file(),
            "has_pooled": (run / "pooled.json").is_file(), "has_log": log.is_file(),
            "ckpt_time": dt.datetime.fromtimestamp(ck.stat().st_mtime, dt.timezone.utc).strftime("%Y-%m-%d %H:%M") if ck.is_file() else
                         (dt.datetime.fromtimestamp((run / "metrics.json").stat().st_mtime, dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
                          if (run / "metrics.json").is_file() else ""),
        })
    df = pd.DataFrame(rows).sort_values(["variant", "rho", "splits"])
    df.to_csv(runs / "run_inventory.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 30)
    print(df[["run", "steps", "eta", "reweight", "arch", "ode_steps", "eval_every", "age_embedding",
              "has_pooled", "ckpt_time"]].to_string(index=False))

    print("\n== runs per variant x rho (number of splits) ==")
    print(df[df.has_metrics].pivot_table(index="variant", columns="rho", values="run", aggfunc="count").fillna(0).astype(int))

    trained = df[df.method.isin(["fm_uncond", "fm_cond", "ddib_model"])]
    bad = trained[(trained.steps != ROSTER["steps"]) | (trained.batch != ROSTER["batch"])]
    if len(bad):
        print("\n!! trained with other steps/batch than the roster:")
        print(bad[["run", "steps", "batch"]].to_string(index=False))
    old = df[df.age_embedding.str.startswith("other")]
    if len(old):
        print("\n!! older age embedding (not what Methods 4.3 describes):")
        print(old[["run", "age_embedding", "ckpt_time"]].to_string(index=False))
    nopool = df[df.has_metrics & ~df.has_pooled & ~df.run.str.startswith("ddib_model")]
    if len(nopool):
        print("\n!! metrics but no pooled.json (missing from pooled-slope figures):")
        print(nopool["run"].to_string(index=False))
    print(f"\nwrote {runs / 'run_inventory.csv'}")


if __name__ == "__main__":
    main()
