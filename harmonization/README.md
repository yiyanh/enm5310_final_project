# Harmonizers (site A → site B)

| File | What it is |
|---|---|
| `model.py` | FiLM U-Net velocity field (10.9M params), plus `LocalNet` (`--arch local`, 0.4M params). LocalNet has a receptive field of only 7 px, so it can change contrast but cannot move anatomy. Both are conditioned on t and slice position, plus age and sex when conditional. |
| `fm.py` | Stochastic interpolant loss, exact minibatch OT pairing (image cost, plus an age cost when conditional), Heun ODE solver, p_B(age)/p_A(age) weights, and the shared age range. |
| `data.py` | Loads `slices_64.npz` and one `splits/rho_X.csv`. Each slice is one sample. |
| `evaluate_run.py` | Loads the test scans, ground truth and brain-age probe of one split folder and scores harmonized scans with `evaluation/metrics.py`. |
| `train.py` | Trains one method at one ρ, harmonizes the site-A test scans, and evaluates them. It writes `runs/<name>/metrics.json`, `preview.png`, `ckpt.pt` and `harmonized_test_A.npz`. |
| `ddib.py` | Site-conditioned flow (noise → image, conditioned only on site and slice position, never age). It harmonizes by inverting with site A to t = 1 − s, then generating with site B. One model serves every strength s, from 0.25 (partial transport) to 1 (full DDIB). Each s is saved as its own run (`ddib_sX.XX_…`). |
| `pooled_analysis.py` | Pooled-study analysis. It harmonizes each ρ's confounded study scans (the train + val scans, so this is in-sample by design, never the test scans), pools them with the same study's site-B scans, and refits the age slope. It reloads the saved checkpoints, so nothing is retrained. Output: `runs/<run>/pooled.json` and `runs/pooled_summary.csv`. |
| `run_sweep.py` | Runs methods × ρ × training seeds through `train.py`. Resumable; writes `runs/all_results.csv`, `runs/summary.csv` and `summary.png`. Used for the `none` and `histmatch` baselines. |
| `seed_sweep.py` | Runs the main roster (FM A→B, FM + age U-Net η = 1, DDIB at all strengths) with identical settings (3k steps, batch 64) over all 5 split folders and all 5 ρ, followed by the pooled analysis. Resumable; `--rhos`, `--methods` and `--splits` select a subset. |
| `make_figures.py` | Report figures (`runs/figures/`): apparent aging vs ρ, pooled slope kept vs ρ, site AUC vs ρ, an example panel, the site-removal vs slope-kept tradeoff, and `results_table.csv`. Error bars show the SD over split seeds. |
| `shift_decomposition.py` | Tests how much of the pooled-slope loss a uniform shift of the site-A scans explains (predicted vs observed change in pooled slope kept). Needs `pooled.json` for every run. Writes `runs/shift_decomposition.csv` and `runs/figures/fig6_shift_decomposition.png`. |
| `audit_runs.py` | Lists every run folder with its settings (steps, η, reweighting, architecture, ODE steps) and the age embedding stored in its checkpoint, and flags runs that differ from the main roster. Writes `runs/run_inventory.csv`. CPU only. |
| `colab_train.ipynb` | Notebook that runs the training scripts on a Colab GPU with the project folder on Google Drive. |

## Methods

| Name | What it is |
|---|---|
| `none` | No harmonization. |
| `histmatch` | Classical quantile mapping, fitted on this ρ's training scans. |
| `fm_uncond` (FM A→B) | Flow matching with image-only OT pairing and no covariates. |
| `fm_cond` (FM + age) | OT pairing on image + age, and FiLM conditioning on age and sex. |
| `ddib` | Site-conditioned flow with dual-ODE translation (`ddib.py`). |

`fm_cond` has these options:
- `--reweight` samples site-A training slices by p_B(age)/p_A(age).
- `--overlap-only` trains only on the age range both sites cover. At high ρ this leaves very few subjects.
- `--eta` sets the weight of age in the OT cost. The default is 1, which gives image and age equal weight.

## Split seeds

Each split seed redraws the age-matched test set and the confounded train/val draw for every ρ. Within one seed the test set is shared across ρ; across seeds it is not. Error bars in the figures are the SD over the 5 split folders (`splits`, `splits_seed1` … `splits_seed4`).

## Quick check

```bash
python train.py --rho 0.75 --method fm_cond --steps 200 --batch 16
```

This short run only checks the pipeline. It runs on CPU or Apple Silicon (MPS); full training is faster on a CUDA GPU.

See the top-level `README.md` for the full sequence of commands that reproduces every result and figure.
