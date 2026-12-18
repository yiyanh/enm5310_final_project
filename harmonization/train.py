"""Train one harmonizer for one rho, harmonize the site-A test scans, evaluate.

Methods
  none        no harmonization (identity map)
  histmatch   classical quantile mapping, one map per slice position, fit on this
              rho's site-A and site-B training scans
  fm_uncond   flow matching, image-only minibatch OT pairing, no covariates
  fm_cond     flow matching, OT pairing on image + age, FiLM conditioning on age
              and sex; optional --reweight (p_B(age)/p_A(age) sampling) and
              --overlap-only (train only on the shared age range)

Examples
  python train.py --data ../data/processed --rho 0.75 --method fm_uncond
  python train.py --data ../data/processed --rho 0.75 --method fm_cond --reweight
  python train.py --data ../data/processed --rho 0.75 --method fm_cond --steps 200 --batch 16   # smoke test
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

import fm
from data import from_model_range, load_split, to_model_range
from evaluate_run import M, EvalContext
from model import LocalNet, UNet


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/processed", help="folder with slices_<size>.npz, splits/, eval/")
    ap.add_argument("--out", default="../runs")
    ap.add_argument("--rho", type=float, required=True)
    ap.add_argument("--method", choices=["none", "histmatch", "fm_uncond", "fm_cond"], required=True)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0, help="training seed")
    ap.add_argument("--splits", default="splits", help="split folder under --data, e.g. splits_seed1 (made by 04_make_splits.py --out-name)")
    # flow matching
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--sigma", type=float, default=0.1, help="interpolant noise scale gamma(t) = sigma t(1-t)")
    ap.add_argument("--eta", type=float, default=1.0, help="age weight in the OT cost (fm_cond only)")
    ap.add_argument("--reweight", action="store_true", help="sample site-A training slices by p_B(age)/p_A(age) (any fm method)")
    ap.add_argument("--overlap-only", action="store_true", help="train only on the age range both sites cover (any fm method)")
    ap.add_argument("--no-ot", action="store_true", help="random (independent) pairing instead of minibatch OT")
    ap.add_argument("--arch", choices=["unet", "local"], default="unet",
                    help="local = small-receptive-field net that can change contrast but not move anatomy")
    ap.add_argument("--local-layers", type=int, default=3, help="local arch: 3x3 layers (receptive field 1+2n px)")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--ode-steps", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--no-hflip", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for the run folder name")
    return ap.parse_args(argv)


def run_name(a) -> str:
    name = f"{a.method}"
    if a.method == "fm_cond":
        name += f"_eta{a.eta:g}"
    if a.method.startswith("fm"):
        name += ("_rw" if a.reweight else "") + ("_ov" if a.overlap_only else "")
        if a.arch == "local":
            name += f"_local{a.local_layers}"
    if a.method.startswith("fm") and a.no_ot:
        name += "_noot"
    sp = "" if a.splits == "splits" else "_" + a.splits.replace("splits_", "split")
    return f"{name}_rho{a.rho:.2f}_seed{a.seed}{sp}{('_' + a.tag) if a.tag else ''}"


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_fm(a, data, out_dir: Path, device):
    cond = a.method == "fm_cond"
    A, B = data["A_train"], data["B_train"]
    ia, ib = np.arange(len(A)), np.arange(len(B))
    if a.overlap_only:
        lo, hi = fm.overlap_range(A.age.numpy(), B.age.numpy())
        ia = ia[(A.age.numpy() >= lo) & (A.age.numpy() <= hi)]
        ib = ib[(B.age.numpy() >= lo) & (B.age.numpy() <= hi)]
        print(f"overlap-only: ages [{lo:.1f}, {hi:.1f}] -> {len(ia)} A / {len(ib)} B training slices")
    pa = fm.age_weights(A.age.numpy()[ia], B.age.numpy()[ib]) if a.reweight else None

    all_age = np.concatenate([A.age.numpy(), B.age.numpy()])
    Net = LocalNet if a.arch == "local" else UNet
    kw = {"n_layers": a.local_layers} if a.arch == "local" else {"img_size": a.size}
    model = Net(data["n_slices"], cond, age_mean=float(all_age.mean()), age_std=float(all_age.std()), **kw).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500))
    n_par = sum(p.numel() for p in model.parameters())
    print(f"model: {n_par / 1e6:.1f}M params, device {device}")
    use_amp = device.type == "cuda"
    # GPUs without native bfloat16 (e.g. T4) use fp16 with loss scaling.
    try:
        bf16_ok = use_amp and torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:  # older torch
        bf16_ok = use_amp and torch.cuda.get_device_capability()[0] >= 8
    amp_dtype = torch.bfloat16 if bf16_ok else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    if use_amp:
        print(f"mixed precision: {amp_dtype}")
        torch.backends.cudnn.benchmark = True
    # Keep all training data on the device (a few hundred MB at most) to avoid per-step copies.
    A = type(A)(A.x.to(device), A.age.to(device), A.sex.to(device), A.z.to(device), A.pid)
    B = type(B)(B.x.to(device), B.age.to(device), B.sex.to(device), B.z.to(device), B.pid)
    A_z_np = A.z.cpu().numpy()
    rng = np.random.default_rng(a.seed)

    # Slices grouped by position so each B draw can match the A draw's slice positions.
    zb = B.z.cpu().numpy()[ib]
    b_by_z = {z: ib[zb == z] for z in np.unique(zb)}

    def batch():
        sa = rng.choice(ia, a.batch, replace=len(ia) < a.batch, p=pa)
        za = A_z_np[sa]
        sb = np.array([rng.choice(b_by_z[z]) for z in za])
        sa_t, sb_t = torch.as_tensor(sa, device=device), torch.as_tensor(sb, device=device)
        x0, x1 = A.x[sa_t], B.x[sb_t]
        if not a.no_hflip:
            f0 = torch.rand(len(x0), device=device) < 0.5
            f1 = torch.rand(len(x1), device=device) < 0.5
            x0 = torch.where(f0[:, None, None, None], x0.flip(-1), x0)
            x1 = torch.where(f1[:, None, None, None], x1.flip(-1), x1)
        age0, age1 = A.age[sa_t], B.age[sb_t]
        z0, z1 = A.z[sa_t], B.z[sb_t]
        if not a.no_ot:
            perm = fm.ot_pair(x0, x1, age0, age1, z0, z1, a.eta if cond else 0.0)
            x1, age1, z1 = x1[perm], age1[perm], z1[perm]
        return x0, x1, z0, age0, A.sex[sa_t]

    @torch.no_grad()
    def val_loss():
        g = torch.Generator(device="cpu").manual_seed(123)
        Av, Bv = data["A_val"], data["B_val"]
        n = min(len(Av), len(Bv), 256)
        ja = torch.randperm(len(Av), generator=g)[:n]
        jb = torch.randperm(len(Bv), generator=g)[:n]
        torch.manual_seed(123)
        return fm_loss_eval(ema, Av.x[ja].to(device), Bv.x[jb].to(device), Av.z[ja].to(device), Av.age[ja].to(device), Av.sex[ja].to(device))

    def fm_loss_eval(m, x0, x1, z, age, sex):
        return float(fm.fm_loss(m, x0, x1, z, age, sex, a.sigma))

    ema_params, model_params = list(ema.parameters()), list(model.parameters())
    import warnings
    warnings.filterwarnings("ignore", message="Detected call of `lr_scheduler.step()`")  # harmless: fp16 scaler skips step 1
    log, t0 = [], time.time()
    for step in range(1, a.steps + 1):
        model.train()
        x0, x1, z, age, sex = batch()
        with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            loss = fm.fm_loss(model, x0, x1, z, age, sex, a.sigma)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        with torch.no_grad():
            d = min(a.ema, (1 + step) / (10 + step))
            torch._foreach_lerp_(ema_params, model_params, 1 - d)
        if step % 100 == 0 or step == 1 or step % a.eval_every == 0:
            rec = {"step": step, "loss": loss.item(), "sec": round(time.time() - t0, 1)}
            if step % a.eval_every == 0 or step == a.steps:
                rec["val_loss_ema"] = val_loss()
            log.append(rec)
            print(json.dumps(rec), flush=True)
    torch.save({"ema": ema.state_dict(), "args": vars(a), "n_slices": data["n_slices"],
                "age_mean": ema.age_mean, "age_std": ema.age_std}, out_dir / "ckpt.pt")
    (out_dir / "train_log.json").write_text(json.dumps(log))
    return ema


@torch.no_grad()
def harmonize_fm(model, s, device, n_steps, bs=128):
    outs = []
    for i in range(0, len(s), bs):
        sl = slice(i, i + bs)
        outs.append(fm.integrate(model, s.x[sl].to(device), s.z[sl].to(device), s.age[sl].to(device),
                                 s.sex[sl].to(device), n_steps).float().cpu())
    return torch.cat(outs).numpy()


def save_preview(raw, harm, ref, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    k = min(4, len(raw))
    fig, ax = plt.subplots(3, k, figsize=(2.2 * k, 6.6), squeeze=False)
    for j in range(k):
        for r, (img, t) in enumerate(((raw, "site A"), (harm, "A -> B"), (ref, "real site B"))):
            ax[r, j].imshow(img[j, img.shape[1] // 2], cmap="gray", vmin=0, vmax=1); ax[r, j].axis("off")
            if j == 0:
                ax[r, j].set_title(t, fontsize=9, loc="left")
    fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)


def main(argv=None):
    a = get_args(argv)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    out_dir = Path(a.out) / run_name(a)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(a), indent=2))
    print(f"run -> {out_dir}")

    data = load_split(a.data, a.rho, a.size, splits=a.splits)
    ctx = EvalContext(a.data, a.size, splits=a.splits)
    S = data["n_slices"]
    At = data["A_test"]
    raw = from_model_range(At.x.numpy()).reshape(-1, S, a.size, a.size)
    pid_a = At.pid[::S]

    if a.method == "none":
        harm = raw
    elif a.method == "histmatch":
        a_tr = from_model_range(data["A_train"].x.numpy()).reshape(-1, S, a.size, a.size)
        b_tr = from_model_range(data["B_train"].x.numpy()).reshape(-1, S, a.size, a.size)
        harm = M.histogram_match(raw, b_tr, x_fit=a_tr)
    else:
        device = pick_device()
        model = train_fm(a, data, out_dir, device)
        harm = from_model_range(harmonize_fm(model, At, device, a.ode_steps)).reshape(-1, S, a.size, a.size)

    np.savez_compressed(out_dir / "harmonized_test_A.npz", images=harm.astype(np.float16), participant_id=pid_a)
    lo, hi = fm.overlap_range(data["A_train"].age.numpy(), data["B_train"].age.numpy(), q=5)
    res = ctx.evaluate(harm, pid_a, age_range=(lo, hi) if hi > lo else None)
    res.update({"method": a.method, "rho": a.rho, "seed": a.seed, "splits": a.splits, "run": out_dir.name})
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2))
    ref = ctx.x[ctx.B_test]
    save_preview(raw, harm, ref, out_dir / "preview.png")
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}, indent=1))
    return res


if __name__ == "__main__":
    main()
