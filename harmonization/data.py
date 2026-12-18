"""Load slices + one rho split into per-slice training tensors.

Each 2D slice is one sample; its slice position (0..S-1) is passed to the
network as a condition, so one model handles all slice levels.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch


@dataclass
class SiteSet:
    """All slices of one site in one role. Arrays are aligned per slice."""
    x: torch.Tensor          # (n, 1, H, W) in [-1, 1]
    age: torch.Tensor        # (n,)
    sex: torch.Tensor        # (n,) 0 = female, 1 = male
    z: torch.Tensor          # (n,) slice position index
    pid: np.ndarray          # (n,) participant id

    def __len__(self):
        return len(self.x)


def to_model_range(x01: np.ndarray) -> np.ndarray:
    return x01 * 2.0 - 1.0


def from_model_range(xm: np.ndarray) -> np.ndarray:
    return np.clip((xm + 1.0) / 2.0, 0.0, 1.0)


def load_split(data_dir: str | Path, rho: float, size: int = 64, split_file: str | None = None, splits: str = "splits"):
    """Return {"A_train", "A_val", "A_test", "B_train", ...: SiteSet, "n_slices": int} for one rho."""
    data_dir = Path(data_dir)
    d = np.load(data_dir / f"slices_{size}.npz", allow_pickle=True)
    split = pd.read_csv(split_file or data_dir / splits / f"rho_{rho:.2f}.csv")
    imgs = d["images"].astype(np.float32)                       # (N, S, H, W)
    pid = d["participant_id"]
    idx = {p: i for i, p in enumerate(pid)}
    sex_all = np.array([1.0 if str(s).lower().startswith(("m", "1")) else 0.0 for s in d["sex"]], dtype=np.float32)

    def make(rows: pd.DataFrame) -> SiteSet:
        ii = np.array([idx[p] for p in rows.participant_id])
        n_s = imgs.shape[1]
        x = imgs[ii]                                            # (n, S, H, W)
        return SiteSet(
            x=torch.from_numpy(to_model_range(x.reshape(-1, 1, *x.shape[2:]))),
            age=torch.from_numpy(np.repeat(rows.age.to_numpy(np.float32), n_s)),
            sex=torch.from_numpy(np.repeat(sex_all[ii], n_s)),
            z=torch.from_numpy(np.tile(np.arange(n_s), len(ii))).long(),
            pid=np.repeat(rows.participant_id.to_numpy(), n_s),
        )

    out = {}
    for role in ("train", "val", "test"):
        for lab in ("A", "B"):
            out[f"{lab}_{role}"] = make(split[(split.role == role) & (split.site_label == lab)])
    out["n_slices"] = imgs.shape[1]
    return out


def to_scan_array(s: SiteSet, x_model: np.ndarray, n_slices: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-slice model outputs -> (N_scans, S, H, W) in [0, 1] plus per-scan pid and age."""
    x = from_model_range(x_model).reshape(-1, n_slices, *x_model.shape[-2:])
    return x, s.pid[::n_slices], s.age.numpy()[::n_slices]
