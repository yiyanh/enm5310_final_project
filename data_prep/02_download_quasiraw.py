"""Download the quasi-raw T1 volumes of the chosen sites from Hugging Face.

Each volume is a (1, 182, 218, 182) float array (~29 MB), 1 mm, in MNI space.
Files are downloaded one at a time with retries; files already on disk are skipped.

Usage:
    python 02_download_quasiraw.py --sites 10 24
    python 02_download_quasiraw.py --sites 10 24 --dry-run   # count + size only
"""
from __future__ import annotations

import argparse
import time

from common import DATA_ROOT, SITE_COL, hf_download, load_participants, quasiraw_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", type=int, nargs="+", required=True, help="siteXacq ids")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    df = load_participants()
    sel = df[df[SITE_COL].isin(args.sites)]
    missing = set(args.sites) - set(sel[SITE_COL])
    if missing:
        raise SystemExit(f"Unknown site ids: {sorted(missing)}")
    print(sel.groupby(SITE_COL).size().rename("n_scans").to_string())
    print(f"Total {len(sel)} volumes, about {len(sel) * 29 / 1024:.1f} GB -> {DATA_ROOT}")
    if args.dry_run:
        return

    failed = []
    for i, row in enumerate(sel.itertuples(index=False), 1):
        rel = quasiraw_path(row.participant_id, row.hf_folder)
        for attempt in range(4):
            try:
                hf_download(rel)
                break
            except Exception as e:  # network errors / rate limits: back off and retry
                wait = 10 * 2**attempt
                print(f"  retry {rel} in {wait}s ({type(e).__name__}: {e})")
                time.sleep(wait)
        else:
            failed.append(rel)
        if i % 25 == 0 or i == len(sel):
            print(f"{i}/{len(sel)} done")
    if failed:
        print(f"{len(failed)} files failed; rerun the same command to retry:")
        print("\n".join(failed))


if __name__ == "__main__":
    main()
