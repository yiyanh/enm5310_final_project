"""Turn each quasi-raw 3D volume into a few normalized 2D axial slices.

For each scan of the chosen sites:
  1. take axial slices at fixed template positions (same anatomy for everyone,
     because quasi-raw volumes are already registered to MNI space),
  2. normalize intensities per volume: background stays 0, brain voxels are
     divided by their 99.5th percentile and clipped to [0, 1],
  3. pad to a square, low-pass filter, and resize to --size (64 by default).

Per-volume percentile scaling already removes some global intensity differences
between scanners; the same preprocessing is used for every method.

Output (in PREP_OUT, default ../data/processed):
  slices_<size>.npz  images float16 (N_scans, N_slices, size, size), z_index,
                     participant_id, age, sex, site
  slices_<size>_meta.csv   one row per scan
  slices_<size>_preview.png

Usage:
    python 03_extract_slices.py --sites 10 24
    python 03_extract_slices.py --sites 10 24 --size 128 --z 76 82 88 94 100
"""
from __future__ import annotations

import argparse

import numpy as np
from scipy.ndimage import gaussian_filter, zoom

from common import DATA_ROOT, OUT_ROOT, SITE_COL, load_participants, quasiraw_path

# Axis 2 of the (182, 218, 182) MNI volume is inferior -> superior. Voxel 72 is
# MNI z = 0; these defaults cover roughly z = +8 to +24 mm (ventricles, deep GM,
# lots of cortex), where age-related atrophy is clearly visible.
DEFAULT_Z = [80, 84, 88, 92, 96]


def normalize(vol: np.ndarray, pct: float = 99.5) -> np.ndarray:
    brain = vol > 0
    if brain.sum() == 0:
        raise ValueError("empty volume")
    hi = np.percentile(vol[brain], pct)
    out = np.clip(vol / hi, 0.0, 1.0)
    out[~brain] = 0.0
    return out.astype(np.float32)


def to_square_resized(sl: np.ndarray, size: int) -> np.ndarray:
    h, w = sl.shape
    s = max(h, w)
    canvas = np.zeros((s, s), dtype=np.float32)
    canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = sl
    factor = s / size
    if factor > 1:  # anti-alias before downsampling
        canvas = gaussian_filter(canvas, sigma=(factor - 1) / 2)
    out = zoom(canvas, size / s, order=1)
    return np.clip(out[:size, :size], 0.0, 1.0)


def extract(vol: np.ndarray, z_idx: list[int], size: int) -> np.ndarray:
    vol = normalize(vol)
    # vol[:, :, z] is (x=left-right, y=posterior-anterior); rotate so anterior is up.
    return np.stack([to_square_resized(np.rot90(vol[:, :, z]), size) for z in z_idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", type=int, nargs="+", required=True)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--z", type=int, nargs="+", default=DEFAULT_Z, help="axial voxel indices (0-181)")
    args = ap.parse_args()

    df = load_participants()
    sel = df[df[SITE_COL].isin(args.sites)].reset_index(drop=True)

    imgs, keep, missing = [], [], 0
    for i, row in enumerate(sel.itertuples(index=False)):
        path = DATA_ROOT / quasiraw_path(row.participant_id, row.hf_folder)
        if not path.is_file():
            missing += 1
            continue
        vol = np.squeeze(np.load(path, mmap_mode="r")).astype(np.float32)
        if vol.ndim != 3:
            raise SystemExit(f"Unexpected volume shape {vol.shape} in {path.name}")
        imgs.append(extract(vol, args.z, args.size).astype(np.float16))
        keep.append(i)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(sel)}")
    if missing:
        print(f"Skipped {missing} scans whose volume is not downloaded (run 02_download_quasiraw.py).")
    if not imgs:
        raise SystemExit("No volumes found.")

    meta = sel.iloc[keep].reset_index(drop=True)
    images = np.stack(imgs)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    stem = OUT_ROOT / f"slices_{args.size}"
    np.savez_compressed(
        f"{stem}.npz",
        images=images,
        z_index=np.array(args.z),
        participant_id=meta["participant_id"].to_numpy(),
        age=meta["age"].to_numpy(dtype=np.float32),
        sex=meta["sex"].astype(str).to_numpy(),
        site=meta[SITE_COL].to_numpy(),
    )
    meta.to_csv(f"{stem}_meta.csv", index=False)
    print(f"Saved {images.shape} to {stem}.npz")

    try:  # preview: youngest and oldest scan of each site
        import matplotlib.pyplot as plt

        picks = []
        for s in args.sites:
            m = meta[meta[SITE_COL] == s]
            if len(m):
                picks += [(s, m["age"].idxmin()), (s, m["age"].idxmax())]
        fig, axes = plt.subplots(len(picks), len(args.z), figsize=(2 * len(args.z), 2 * len(picks)), squeeze=False)
        for r, (s, idx) in enumerate(picks):
            for c in range(len(args.z)):
                axes[r, c].imshow(images[idx, c].astype(np.float32), cmap="gray", vmin=0, vmax=1)
                axes[r, c].axis("off")
            axes[r, 0].set_title(f"site {s}, age {meta.loc[idx, 'age']:.0f}", fontsize=8, loc="left")
        fig.tight_layout()
        fig.savefig(f"{stem}_preview.png", dpi=100)
        print(f"Saved {stem}_preview.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
