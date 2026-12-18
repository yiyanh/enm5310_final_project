"""Shared evaluation context: test scans, ground truth and the brain-age probe.

Uses the evaluation/ folder (metrics.py) next to this one.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evaluation"))
import metrics as M  # noqa: E402


class EvalContext:
    def __init__(self, data_dir: str | Path, size: int = 64, splits: str = "splits"):
        data_dir = Path(data_dir)
        d = np.load(data_dir / f"slices_{size}.npz", allow_pickle=True)
        split = pd.read_csv(data_dir / splits / "rho_0.00.csv")  # test set: same for every rho in this split folder, different across split seeds
        x = d["images"].astype(np.float32)
        pid = d["participant_id"]
        age = d["age"].astype(float)
        a_sites = set(split.loc[split.site_label == "A", "site"])
        is_a = np.isin(d["site"], list(a_sites))
        test_ids = set(split.loc[split.role == "test", "participant_id"])
        is_test = np.isin(pid, list(test_ids))
        self.pid, self.age, self.x = pid, age, x
        self.A_test, self.B_test = is_a & is_test, ~is_a & is_test
        self.B_nontest = ~is_a & ~is_test

        truth_file = data_dir / "eval" / "ground_truth.json"
        if not truth_file.is_file():
            raise SystemExit(f"{truth_file} missing: run evaluation/05_ground_truth.py first")
        self.truth = json.loads(truth_file.read_text())
        # Refit the probe here (seconds) instead of unpickling, so sklearn versions never clash.
        self.probe = M.fit_age_probe(x[self.B_nontest], age[self.B_nontest])

    def test_a(self):
        """Raw site-A test scans (N, S, H, W), their ids and ages."""
        return self.x[self.A_test], self.pid[self.A_test], self.age[self.A_test]

    def evaluate(self, harm_a: np.ndarray, pid_a: np.ndarray, age_range: tuple[float, float] | None = None) -> dict:
        """All metrics on the full test set; with age_range, also on the test
        scans inside the age range both sites' TRAINING data cover (prefix ov_).
        Outside that range a conditional map has no site-B data at the same age
        to learn from, so only the ov_ numbers test what the model can know."""
        order = {p: i for i, p in enumerate(self.pid[self.A_test])}
        ii = np.array([order[p] for p in pid_a])
        harm = np.empty_like(harm_a)
        harm[ii] = harm_a                                   # align to canonical order
        age_a, age_b = self.age[self.A_test], self.age[self.B_test]
        xb = self.x[self.B_test]
        out = M.evaluate(harm, age_a, xb, age_b, self.probe, self.truth)
        if age_range is not None:
            lo, hi = age_range
            ma, mb = (age_a >= lo) & (age_a <= hi), (age_b >= lo) & (age_b <= hi)
            out.update({"overlap_lo": lo, "overlap_hi": hi, "ov_n_A": int(ma.sum()), "ov_n_B": int(mb.sum())})
            if ma.sum() >= 8 and mb.sum() >= 8:
                sub = M.evaluate(harm[ma], age_a[ma], xb[mb], age_b[mb], self.probe, self.truth)
                out.update({f"ov_{k}": v for k, v in sub.items()})
        return out
