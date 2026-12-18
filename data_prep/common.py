"""Shared settings for the OpenBHB data-prep scripts."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

# Pinned dataset snapshot (the same one the nidl OpenBHB loader uses).
REPO_ID = "benoit-dufumier/openBHB"
REVISION = "8508cda68fea74f217926acbf46ee5863f8879d1"

# Raw OpenBHB files (about 29 MB per scan, several GB in total).
# Defaults to ~/data/openbhb; override with the OPENBHB_ROOT environment variable.
DATA_ROOT = Path(os.environ.get("OPENBHB_ROOT", Path.home() / "data" / "openbhb"))
# Processed outputs (slices, splits, eval); override with PREP_OUT.
OUT_ROOT = Path(os.environ.get("PREP_OUT", Path(__file__).resolve().parent.parent / "data" / "processed"))

SITE_COL = "siteXacq"  # integer site-by-acquisition id


def hf_download(filename: str) -> Path:
    """Download one file from the OpenBHB repo into DATA_ROOT (skips if present)."""
    local = DATA_ROOT / filename
    if local.is_file():
        return local
    from huggingface_hub import hf_hub_download

    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    return Path(
        hf_hub_download(
            repo_id=REPO_ID,
            revision=REVISION,
            filename=filename,
            repo_type="dataset",
            local_dir=str(DATA_ROOT),
        )
    )


def load_participants() -> pd.DataFrame:
    """participants.tsv for all 3,984 scans (train + internal_test + external_test)."""
    df = pd.read_csv(hf_download("participants.tsv"), sep="\t")
    df["participant_id"] = df["participant_id"].astype(int)
    df[SITE_COL] = df[SITE_COL].astype(int)
    # Top-level folder of the scan's files in the Hugging Face repo.
    df["hf_folder"] = df["split"].map(lambda s: "train" if s == "train" else "val")
    return df


def quasiraw_path(pid: int, hf_folder: str) -> str:
    """Repo-relative path of one subject's quasi-raw T1 volume."""
    return f"{hf_folder}/derivatives/sub-{pid}/ses-1/sub-{pid}_preproc-quasiraw_T1w.npy"
