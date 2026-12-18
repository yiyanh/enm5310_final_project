"""Run the main method roster over data-split seeds and rho, with identical settings.

For every rho x split folder it trains (3k steps, batch 64, same optimizer/EMA)
  * fm_uncond  (train.py)                      -> fm_uncond_rho.._seed0[_splitseedN]_s3k/
  * fm_cond    (train.py, U-Net, eta 1, smooth age embedding; no
                reweighting unless --cond-reweight)  -> fm_cond_eta1_rho.._s3k/
  * DDIB       (ddib.py, strength sweep)       -> ddib_s{s}_rho.._seed0[_splitseedN]_s3k/
and then runs the pooled analysis for those runs, so every finished run has
metrics.json AND pooled.json.

Resumable: a finished run is skipped and a DDIB model that was trained but not
yet swept is reused (--skip-train), so rerunning the same command continues an
interrupted sweep. By default it covers all 5 split folders ("splits" = seed 0)
and all 5 rho, starting with rho 0.5.

Usage
  python seed_sweep.py --data "$DATA" --out "$RUNS"
  python seed_sweep.py --data "$DATA" --out "$RUNS" --rhos 0.5 --methods fm_uncond ddib
  python seed_sweep.py --data "$DATA" --out "$RUNS" --rhos 0.75 --splits splits_seed1 splits_seed2
  python seed_sweep.py --data "$DATA" --out /content/smoke --rhos 0.5 --splits splits_seed1 --steps 100 --smoke
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import ddib
import train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/processed")
    ap.add_argument("--out", default="../runs")
    ap.add_argument("--splits", nargs="+", default=["splits", "splits_seed1", "splits_seed2", "splits_seed3", "splits_seed4"])
    ap.add_argument("--rhos", type=float, nargs="+", default=[0.5, 0.75, 0.9, 0.25, 0.0])
    ap.add_argument("--methods", nargs="+", default=["fm_uncond", "ddib", "fm_cond"], choices=["fm_uncond", "ddib", "fm_cond"])
    ap.add_argument("--eta", type=float, default=1.0, help="fm_cond: age weight in the OT cost")
    ap.add_argument("--cond-reweight", action="store_true", help="fm_cond: also reweight site-A ages by p_B/p_A")
    ap.add_argument("--strengths", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--tag", default="s3k")
    ap.add_argument("--smoke", action="store_true", help="tiny batch / few ODE steps, to test the pipeline")
    a = ap.parse_args()
    out = Path(a.out)
    small = ["--batch", "16", "--ode-steps", "10"] if a.smoke else []

    def pooled(names):
        subprocess.run([sys.executable, "pooled_analysis.py", "--runs", str(out), "--data", a.data,
                        *(["--ode-steps", "10"] if a.smoke else []), "--only", *names], check=True)

    t_start = time.time()
    for rho in a.rhos:
        for sp in a.splits:
            common = ["--data", a.data, "--out", a.out, "--rho", str(rho), "--splits", sp,
                      "--steps", str(a.steps), "--tag", a.tag, *small]
            for meth in [m for m in ("fm_uncond", "fm_cond") if m in a.methods]:
                argv = [*common, "--method", meth, "--eval-every", "1000"]
                if meth == "fm_cond":
                    argv += ["--eta", str(a.eta)] + (["--reweight"] if a.cond_reweight else [])
                name = train.run_name(train.get_args(argv))
                if (out / name / "metrics.json").is_file():
                    print(f"skip {name} (done)")
                else:
                    print(f"\n===== {name}  ({(time.time() - t_start) / 60:.0f} min elapsed) =====", flush=True)
                    train.main(argv)
                if not (out / name / "pooled.json").is_file():
                    pooled([name])
            if "ddib" in a.methods:
                argv = [*common, "--strengths", *map(str, a.strengths)]
                da = ddib.get_args(argv)
                runs = [ddib.names(da, s) for s in a.strengths]
                if all((out / r / "metrics.json").is_file() for r in runs):
                    print(f"skip {ddib.names(da)} (done)")
                else:
                    if (out / ddib.names(da) / "ckpt.pt").is_file():
                        argv.append("--skip-train")
                    print(f"\n===== {ddib.names(da)}  ({(time.time() - t_start) / 60:.0f} min elapsed) =====", flush=True)
                    ddib.main(argv)
                todo = [r for r in runs if not (out / r / "pooled.json").is_file()]
                if todo:
                    pooled(todo)
    print(f"\nall done in {(time.time() - t_start) / 60:.0f} min")


if __name__ == "__main__":
    main()
