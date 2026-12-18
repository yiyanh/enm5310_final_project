"""Site-conditioned flow + dual-ODE translation (DDIB-style), with partial transport.

One flow-matching model learns noise -> image, conditioned ONLY on site (A or B)
and slice position. Age is never an input. To harmonize a site-A scan x:

    1. integrate the ODE backward from t=1 (data) to t=1-s with the site-A label
    2. integrate forward from t=1-s back to t=1 with the site-B label

s = 1 is full DDIB (go all the way to noise, the "latent" carries the subject's
anatomy because the ODE is deterministic and invertible). s < 1 is partial
transport (SDEdit-like, but deterministic): the smaller s, the closer the output
stays to the input. One trained model serves every s, so a sweep over s traces
a tradeoff curve of site removal vs biology kept.

Each strength becomes its own run folder (method "ddib", e.g.
ddib_s0.50_rho0.75_seed0_s3k/) with the usual metrics.json, so run_sweep.py,
pooled_analysis.py and make_figures.py pick them up. The trained model is saved
once in ddib_model_rho..._seed.../ckpt.pt.

Usage
  python ddib.py --rho 0.75 --steps 3000 --tag s3k
  python ddib.py --rho 0.75 --strengths 0.25 0.5 0.75 1.0 --tag s3k --skip-train   # re-sweep only
  python ddib.py --rho 0.5 --steps 200 --batch 16 --strengths 0.5 1.0 --ode-steps 10 --out /tmp/smoke  # smoke test
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from data import from_model_range, load_split
from evaluate_run import EvalContext
from fm import overlap_range
from model import UNet
from train import pick_device, save_preview


class SiteUNet(UNet):
    """UNet whose conditioning is (t, slice position, site). Site is passed in the
    `age` argument slot so the parent's forward() can be reused unchanged."""

    def __init__(self, n_slices, **kw):
        super().__init__(n_slices, conditional=False, **kw)
        self.site_emb = torch.nn.Embedding(2, self.emb_dim)

    def embed(self, t, z, age=None, sex=None):
        site = age
        return super().embed(t, z) + self.site_emb(site.long())


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/processed")
    ap.add_argument("--out", default="../runs")
    ap.add_argument("--rho", type=float, required=True)
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--strengths", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--ode-steps", type=int, default=40, help="ODE steps for a full t: 0->1 pass (scaled by strength)")
    ap.add_argument("--skip-train", action="store_true", help="reuse the saved model, only (re)run the strength sweep")
    ap.add_argument("--tag", default="")
    return ap.parse_args(argv)


def names(a, s=None):
    sp = "" if a.splits == "splits" else "_" + a.splits.replace("splits_", "split")
    tail = f"_rho{a.rho:.2f}_seed{a.seed}{sp}{('_' + a.tag) if a.tag else ''}"
    return f"ddib_model{tail}" if s is None else f"ddib_s{s:.2f}{tail}"


def load_ddib(ckpt_path: Path, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    net = SiteUNet(ck["n_slices"], img_size=ck["args"]["size"])
    net.load_state_dict(ck["ema"])
    return net.to(device).eval()


@torch.no_grad()
def _integrate(net, x, z, site, t_from, t_to, n_steps):
    ts = torch.linspace(t_from, t_to, n_steps + 1, device=x.device)
    for i in range(n_steps):
        t0, t1 = ts[i], ts[i + 1]
        dt = t1 - t0
        v0 = net(x, t0.expand(len(x)), z, site)
        x_e = x + dt * v0
        v1 = net(x_e, t1.expand(len(x)), z, site)
        x = x + dt * 0.5 * (v0 + v1)
    return x


@torch.no_grad()
def ddib_harmonize(net, s_set, device, strength: float, ode_steps: int, src=0, tgt=1, bs=128):
    """Map slices of SiteSet s_set from site `src` to site `tgt`; returns model-range numpy."""
    n = max(2, math.ceil(ode_steps * strength))
    t_mid = 1.0 - strength
    out = []
    for i in range(0, len(s_set), bs):
        sl = slice(i, i + bs)
        x = s_set.x[sl].to(device)
        z = s_set.z[sl].to(device)
        lab_s = torch.full((len(x),), src, device=device)
        lab_t = torch.full((len(x),), tgt, device=device)
        lat = _integrate(net, x, z, lab_s, 1.0, t_mid, n)
        out.append(_integrate(net, lat, z, lab_t, t_mid, 1.0, n).float().cpu())
    return torch.cat(out).numpy()


def train(a, data, model_dir: Path, device):
    A, B = data["A_train"], data["B_train"]
    x_all = torch.cat([A.x, B.x]).to(device)
    z_all = torch.cat([A.z, B.z]).to(device)
    site_all = torch.cat([torch.zeros(len(A)), torch.ones(len(B))]).long().to(device)
    # sample both sites equally often
    w = torch.cat([torch.full((len(A),), 0.5 / len(A)), torch.full((len(B),), 0.5 / len(B))])
    net = SiteUNet(data["n_slices"], img_size=a.size).to(device)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500))
    use_amp = device.type == "cuda"
    try:
        bf16_ok = use_amp and torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        bf16_ok = use_amp and torch.cuda.get_device_capability()[0] >= 8
    amp_dtype = torch.bfloat16 if bf16_ok else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    warnings.filterwarnings("ignore", message="Detected call of `lr_scheduler.step()`")
    ep, mp = list(ema.parameters()), list(net.parameters())
    print(f"model: {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M params, device {device}")
    g = torch.Generator().manual_seed(a.seed)

    def loss_fn(m, x1, z, site):
        x0 = torch.randn_like(x1)
        t = torch.rand(len(x1), device=x1.device)
        tt = t[:, None, None, None]
        xt = (1 - tt) * x0 + tt * x1
        return (m(xt, t, z, site).float() - (x1 - x0).float()).pow(2).mean()

    @torch.no_grad()
    def val_loss():
        torch.manual_seed(123)
        vs = []
        for lab, s in ((0, data["A_val"]), (1, data["B_val"])):
            n = min(len(s), 256)
            vs.append(float(loss_fn(ema, s.x[:n].to(device), s.z[:n].to(device), torch.full((n,), lab, device=device))))
        return float(np.mean(vs))

    log, t0 = [], time.time()
    for step in range(1, a.steps + 1):
        idx = torch.multinomial(w, a.batch, replacement=True, generator=g).to(device)
        x1, z, site = x_all[idx], z_all[idx], site_all[idx]
        flip = torch.rand(len(x1), device=device) < 0.5
        x1 = torch.where(flip[:, None, None, None], x1.flip(-1), x1)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            loss = loss_fn(net, x1, z, site)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(ep, mp, 1 - min(a.ema, (1 + step) / (10 + step)))
        if step % 100 == 0 or step == 1 or step % a.eval_every == 0:
            rec = {"step": step, "loss": loss.item(), "sec": round(time.time() - t0, 1)}
            if step % a.eval_every == 0 or step == a.steps:
                rec["val_loss_ema"] = val_loss()
            log.append(rec); print(json.dumps(rec), flush=True)
    torch.save({"ema": ema.state_dict(), "args": vars(a), "n_slices": data["n_slices"]}, model_dir / "ckpt.pt")
    (model_dir / "train_log.json").write_text(json.dumps(log))
    return ema


def main(argv=None):
    a = get_args(argv)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = pick_device()
    data = load_split(a.data, a.rho, a.size, splits=a.splits)
    S, sz = data["n_slices"], a.size
    model_dir = Path(a.out) / names(a)
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(vars(a), indent=2))
    if a.skip_train:
        net = load_ddib(model_dir / "ckpt.pt", device)
    else:
        net = train(a, data, model_dir, device)

    ctx = EvalContext(a.data, a.size, splits=a.splits)
    At = data["A_test"]
    raw = from_model_range(At.x.numpy()).reshape(-1, S, sz, sz)
    pid_a = At.pid[::S]
    lo, hi = overlap_range(data["A_train"].age.numpy(), data["B_train"].age.numpy(), q=5)

    # reconstruction check: inverting and regenerating with the site-A label should return the input
    rec = from_model_range(ddib_harmonize(net, At, device, 1.0, a.ode_steps, src=0, tgt=0)).reshape(raw.shape)
    recon_mae = float(np.abs(rec - raw).mean())
    print(f"reconstruction check (A->noise->A): mean abs error {recon_mae:.4f} (image range 0-1)")

    results = []
    for s in a.strengths:
        run_dir = Path(a.out) / names(a, s)
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg = dict(vars(a), method="ddib", strength=s, ckpt=str((model_dir / "ckpt.pt").resolve()))
        (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
        harm = from_model_range(ddib_harmonize(net, At, device, s, a.ode_steps)).reshape(raw.shape)
        np.savez_compressed(run_dir / "harmonized_test_A.npz", images=harm.astype(np.float16), participant_id=pid_a)
        res = ctx.evaluate(harm, pid_a, age_range=(lo, hi) if hi > lo else None)
        res.update({"method": "ddib", "strength": s, "rho": a.rho, "seed": a.seed, "splits": a.splits,
                    "run": run_dir.name, "recon_mae": recon_mae})
        (run_dir / "metrics.json").write_text(json.dumps(res, indent=2))
        save_preview(raw, harm, ctx.x[ctx.B_test], run_dir / "preview.png")
        results.append(res)
        print(f"strength {s:.2f}: site_auc {res['site_auc']:.3f}  shifts csf/gm/probe "
              f"{res['csf_age_shift_years']:+.1f}/{res['gm_age_shift_years']:+.1f}/{res['probe_age_shift_years']:+.1f} yr  "
              f"test GM slope kept {res['gm_slope_retention']:.2f}", flush=True)
    return results


if __name__ == "__main__":
    main()
