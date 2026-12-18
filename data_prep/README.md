# Data preparation (OpenBHB)

Scripts that turn OpenBHB into 2D slice datasets with controlled site-age confounding.
They ignore OpenBHB's own train/test split: step 1 surveys all 3,984 scans, and steps 2–4 use only the two chosen sites (all of their scans, whichever official split they came from).

## Setup

```bash
conda create -n enm5310 python=3.11 -y && conda activate enm5310
pip install -r requirements.txt
```

By default, raw volumes go to `~/data/openbhb`. The small processed outputs go to `../data/processed`.
To change these locations, set `OPENBHB_ROOT` and `PREP_OUT`.

## Run in order

| Step | Command | What it does |
|---|---|---|
| 1 | `python 01_survey_sites.py --plot` | Downloads `participants.tsv` (small) and prints a table of every site with its number of scans, age range and % female. Saves `site_summary.csv` and `site_age_hist.png`. |
| 2 | `python 02_download_quasiraw.py --sites A B --dry-run`, then run it again without `--dry-run` | Downloads quasi-raw T1 volumes (about 29 MB each) for the two chosen sites only. |
| 3 | `python 03_extract_slices.py --sites A B` | Normalizes each volume, takes 5 axial slices at fixed MNI positions, resizes them to 64×64, and saves `slices_64.npz` with a preview PNG. Use `--size 128` for the larger version. |
| 4 | `python 04_make_splits.py --site-a A --site-b B --n-per-site 60` | Reads the scan list that step 3 wrote, then writes one `splits/rho_X.csv` file for each ρ, with train, val and test roles. Add `--seed N --out-name splits_seedN` for another random split. |

`A` and `B` are `siteXacq` ids taken from the step 1 table. The experiments use site A = 10 (1.5T) and site B = 24 (3T).

## Choosing the two sites

The two sites should both have many scans and a wide age range, and their age ranges should overlap.
ρ = 0 is only possible if both sites cover the same ages.

## Creating splits

One run of `04_make_splits.py` (one `--seed`) writes one split folder with a `rho_X.csv` for each ρ.
With sites 10 and 24 and `--n-per-site 60`, every `rho_X.csv` has 26 test, 51 train and 9 val subjects per site.

- **Test set.** Drawn first, before any ρ. In each 5-year age bin the script takes ⌊0.2 · min(n_A, n_B)⌋ subjects from each site (`--test-frac 0.2`), which gives 26 per site with identical age histograms, so site and age are uncorrelated in test.
  Within one split folder the test set is the same for every ρ.
  It is **not** the same across split seeds: each `--seed` draws its own test set (the seed 1–4 test sets share only 6–9 of their 52 subjects with seed 0).
  Slope preservation and leftover site information are evaluated on this set.
- **Train and val sets for each ρ.** From the subjects left after the test draw (242 at site A, 134 at site B), the script draws `--n-per-site` subjects from each site.
  It tilts site A toward younger subjects and site B toward older ones until corr(site, age) ≈ ρ.
  It then moves 15% of each site's draw (`--val-frac 0.15`, 9 of 60) to val; the rest (51) is train.
  Val is used only for the validation loss during training. The pooled-slope analysis (`harmonization/pooled_analysis.py`) uses train + val together, on purpose, so it is an in-sample measure.
  Different ρ in the same folder are separate draws from the same pool, so they share some subjects.
- **Unused scans.** Scans in neither the test set nor the ρ draw are not used for training. The evaluation step still uses them: the reference age slopes use all site-B scans, and the brain-age probe is trained on all non-test site-B scans of the split.
- **Reaching high ρ.** A high ρ such as 0.9 can be impossible when `--n-per-site` is large (the default, 60% of the smaller pool, gives 80 here and tops out near 0.84).
  The script prints the ρ it actually achieved.
  If it misses the target, lower `--n-per-site` and use the same value for every ρ and every seed (the experiments use 60).
- **No subject crosses roles.** Roles are assigned per subject, and each subject has one scan at these sites, so the five slices of one person never appear in more than one of train, val and test.
