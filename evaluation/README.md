# Ground truth and evaluation metrics

```bash
conda activate enm5310
pip install -r requirements.txt
python 05_ground_truth.py                # about 2 minutes at 64x64
```

This needs the outputs of `data_prep` (`slices_64.npz` and `splits/`).
Results are written to `../data/processed/eval/`.

## What gets measured

`metrics.evaluate(harmonized_A_test, ages, real_B_test, ages, probe, truth)` scores one harmonizer on the age-matched test set (26 scans per site).
Within one split folder the test set is the same for every ρ; each split seed (`splits_seedN`) has its own test set.
`05_ground_truth.py` reads `splits/` (seed 0), so its baseline JSON files are for the seed-0 test set. The training scripts evaluate on the test set of the split folder they were given.

| Question | Metric | Ideal value |
|---|---|---|
| Is the biology kept? | `csf_slope_retention` and `gm_slope_retention`: the age slope of each slice's CSF and GM fraction, divided by the same slope measured on real site-B scans. The fractions come from a 3-class Gaussian mixture fitted to each image. | 1 |
| Is the biology kept? | `probe_slope_retention`: a linear brain-age model is trained on real site-B scans. This is the slope of its predicted age against true age, divided by the same slope on real site B. | 1 |
| Is apparent age kept? | `csf_age_shift_years`, `gm_age_shift_years`, `probe_age_shift_years`: how much older or younger the harmonized site-A scans look than the age-matched real site-B scans, in years of normal aging. A harmonizer trained under confounding (site B older) tends to "age" everyone, which a slope alone misses. | 0 |
| Is the site effect removed? | `site_auc`: a classifier separating harmonized-A from real-B scans, using intensity histograms and pixel principal components, with 5-fold cross-validation repeated 5 times. | 0.5 |
| Do the intensities match? | `intensity_w1`: the Wasserstein distance between the brain-intensity distributions. | 0 |

## Checks

- The slice GM fraction correlates with the 3D CAT12 GM fraction (gmv/tiv): r = 0.83 at site A and 0.73 at site B.
- In 3D, gray-matter volume drops by 2.8 to 3.3 mL per year.

## Baselines

The script reports three baselines:
- **No harmonization.**
- **Histogram matching with one map per site.** This is the fair classical baseline. In the ρ experiments (`harmonization/train.py --method histmatch`) it is refit on each ρ's training scans.
- **Histogram matching per image.** This is a worst case: it forces every brain onto the same histogram and erases atrophy.

## Caveat

The test set has only 26 scans per site, so test-set slope retentions have standard errors of roughly ±0.2.
The experiments therefore repeat every run over 5 split seeds (`04_make_splits.py --seed`).
