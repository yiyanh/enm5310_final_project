"""Flow matching pieces: minibatch OT pairing, the interpolant loss, ODE sampler.

Stochastic interpolant (Albergo et al.):
    x_t = (1 - t) x0 + t x1 + gamma(t) z,   gamma(t) = sigma t (1 - t),  z ~ N(0, I)
    target velocity = (x1 - x0) + gamma'(t) z,   gamma'(t) = sigma (1 - 2t)
x0 = site-A slice (source), x1 = site-B slice (target).
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def ot_pair(x0, x1, age0, age1, z0, z1, eta: float) -> torch.Tensor:
    """Exact minibatch OT (uniform weights -> assignment problem).

    cost = image_sq_dist / mean + eta * age_sq_diff / mean, and pairs at
    different slice positions are forbidden. Returns a permutation of the
    x1 batch so that (x0[i], x1[perm[i]]) are the OT pairs.
    """
    with torch.no_grad():
        f0, f1 = x0.flatten(1).float(), x1.flatten(1).float()
        c = torch.cdist(f0, f1).pow(2)
        c = c / c.mean().clamp_min(1e-8)
        if eta > 0:
            ca = (age0[:, None] - age1[None, :]).float().pow(2)
            c = c + eta * ca / ca.mean().clamp_min(1e-8)
        c = c + 1e6 * (z0[:, None] != z1[None, :]).float()
        _, col = linear_sum_assignment(c.cpu().numpy())
    return torch.as_tensor(col, device=x1.device)


def fm_loss(model, x0, x1, z, age, sex, sigma: float):
    """Mean squared error between predicted and target interpolant velocity."""
    b = x0.shape[0]
    t = torch.rand(b, device=x0.device)
    tt = t[:, None, None, None]
    noise = torch.randn_like(x0)
    xt = (1 - tt) * x0 + tt * x1 + sigma * tt * (1 - tt) * noise
    target = (x1 - x0) + sigma * (1 - 2 * tt) * noise
    pred = model(xt, t, z, age, sex)
    return (pred.float() - target.float()).pow(2).mean()


@torch.no_grad()
def integrate(model, x0, z, age, sex, n_steps: int = 50, method: str = "heun"):
    """Solve dx/dt = v(x, t, c) from t=0 (site A) to t=1 (site B)."""
    x = x0.clone()
    ts = torch.linspace(0, 1, n_steps + 1, device=x0.device)
    for i in range(n_steps):
        t0, t1 = ts[i], ts[i + 1]
        dt = t1 - t0
        v0 = model(x, t0.expand(len(x)), z, age, sex)
        if method == "euler":
            x = x + dt * v0
        else:
            x_e = x + dt * v0
            v1 = model(x_e, t1.expand(len(x)), z, age, sex)
            x = x + dt * 0.5 * (v0 + v1)
    return x


def age_weights(age_src: np.ndarray, age_tgt: np.ndarray, bin_width: float = 5.0, clip=(0.1, 10.0)) -> np.ndarray:
    """Importance weights p_tgt(age) / p_src(age) from smoothed histograms."""
    bins = np.arange(0, 105, bin_width)
    ps = np.histogram(age_src, bins)[0] + 0.5
    pt = np.histogram(age_tgt, bins)[0] + 0.5
    ps, pt = ps / ps.sum(), pt / pt.sum()
    k = np.clip(np.digitize(age_src, bins) - 1, 0, len(ps) - 1)
    w = np.clip(pt[k] / ps[k], *clip)
    return w / w.sum()


def overlap_range(age_a: np.ndarray, age_b: np.ndarray, q: float = 2.5) -> tuple[float, float]:
    """Age range covered by both sites (between the q-th and (100-q)-th percentiles)."""
    lo = max(np.percentile(age_a, q), np.percentile(age_b, q))
    hi = min(np.percentile(age_a, 100 - q), np.percentile(age_b, 100 - q))
    return float(lo), float(hi)
