# Conditional Flow Matching for MRI Harmonization under Site–Age Confounding

ENM 5310 (Fall 2026) final project. The code tests whether flow-matching harmonizers keep the biological age signal in T1 MRI when acquisition site and age are confounded. Two OpenBHB sites (A = `siteXacq` 10, 1.5T; B = 24, 3T) are subsampled so that corr(site, age) = $\rho \in \{0, 0.25, 0.5, 0.75, 0.9\}$. Each harmonizer maps site-A scans to site B and is evaluated on an age-matched test set and on a pooled two-site study.

Harmonizers compared:

| Name in code | Name in report | Script |
|---|---|---|
| `none` | No harmonization | `harmonization/train.py` |
| `histmatch` | Histogram matching | `harmonization/train.py` |
| `fm_uncond` | FM $A \to B$ | `harmonization/train.py` |
| `fm_cond` | FM + age | `harmonization/train.py` |
| `ddib` | Site-flow DDIB, strength $s$ | `harmonization/ddib.py` |

## Repository layout

```
enm5310_final_project/
  README.md              this file
  run_all.ipynb          runs the whole pipeline in order
  requirements.txt
  data_prep/             OpenBHB download, slice extraction, confounded splits   (see data_prep/README.md)
  evaluation/            metrics and ground truth                                (see evaluation/README.md)
  harmonization/         models, training, sweeps, pooled analysis, figures      (see harmonization/README.md)
  data/processed/        created by data_prep/ and evaluation/
  runs/                  created by the training scripts; one folder per run
```

## Setup

```bash
conda create -n enm5310 python=3.11 -y && conda activate enm5310
pip install -r requirements.txt
```

Raw OpenBHB volumes are downloaded from Hugging Face to `~/data/openbhb` (or set `OPENBHB_ROOT`). Processed data go to `data/processed/` (or set `PREP_OUT`). Training a flow model takes about 45 minutes per run on a T4 GPU; `harmonization/colab_train.ipynb` runs the training scripts on Google Colab.

## Reproducing the results

All commands are run from the folder named in each step. (Run `run_all.ipynb` step by step).

### 1. Data preparation (`data_prep/`)

```bash
python 01_survey_sites.py --plot                     # site table and age histograms
python 02_download_quasiraw.py --sites 10 24          # ~428 volumes, ~12 GB
python 03_extract_slices.py --sites 10 24             # data/processed/slices_64.npz
python 04_make_splits.py --site-a 10 --site-b 24 --n-per-site 60                       # splits/ (split seed 0)
for s in 1 2 3 4; do
  python 04_make_splits.py --site-a 10 --site-b 24 --n-per-site 60 --seed $s --out-name splits_seed$s
done
```

### 2. Ground truth (`evaluation/`)

```bash
python 05_ground_truth.py                             # data/processed/eval/ground_truth.json
```

### 3. Baselines: no harmonization and histogram matching (`harmonization/`)

```bash
python run_sweep.py --methods none histmatch
for s in 1 2 3 4; do python run_sweep.py --methods none histmatch -- --splits splits_seed$s; done
```

### 4. Main flow matching methods: FM A→B, FM + age, DDIB (`harmonization/`)

```bash
python seed_sweep.py
```

This trains every flow model for 3k steps at batch 64 (run tag `s3k`) over 5 split seeds × 5 $\rho$'s, evaluates DDIB at strengths 0.25, 0.5, 0.75 and 1, and runs the pooled analysis for each finished run. It is resumable, and `--rhos`, `--splits` and `--methods` run a subset.

### 5. Ablations (`harmonization/`)

Local (7 px receptive field) velocity network at $\rho= 0.5$, all split seeds:

```bash
for sp in splits splits_seed1 splits_seed2 splits_seed3 splits_seed4; do
  python train.py --rho 0.5 --method fm_uncond --arch local --steps 3000 --tag s3k --splits $sp
  python train.py --rho 0.5 --method fm_cond   --arch local --steps 3000 --tag s3k --splits $sp
done
```

Age weight in the OT cost and age reweighting (split seed 0):

```bash
python train.py --rho 0 --method fm_cond --eta 0   --steps 3000 --tag s3k
python train.py --rho 0 --method fm_cond --eta 0.2 --steps 3000 --tag s3k
python train.py --rho 0 --method fm_cond --reweight --steps 3000 --tag s3k
python train.py --rho 0.75 --method fm_cond --reweight --steps 3000 --tag s3k
```

### 6. Pooled analysis, figures and run inventory (`harmonization/`)

```bash
python pooled_analysis.py      # adds pooled.json to every run that lacks one; writes runs/pooled_summary.csv
python make_figures.py         # runs/figures/fig1..fig5 and results_table.csv
python shift_decomposition.py  # runs/figures/fig6_shift_decomposition.png and runs/shift_decomposition.csv
python audit_runs.py           # runs/run_inventory.csv: settings of every run
```

| Output | Content |
|---|---|
| `fig1_age_shift.png` | Apparent aging of harmonized site-A test scans vs. $\rho$ (CSF, GM, brain-age probe) |
| `fig2_pooled_slope.png` | Proportion of the true GM/CSF age slope kept in the pooled study vs. $\rho$ |
| `fig3_site_auc.png` | Site-classifier AUC vs $\rho$ |
| `fig4_examples.png` | Example slices harmonized at $\rho=0$ and $\rho=0.75$ |
| `fig5_tradeoff.png` | Site AUC vs. pooled GM slope kept, per method, at $\rho=0.5, 0.75$ |
| `fig6_shift_decomposition.png` | Observed change in pooled slope kept vs. the change predicted by a uniform shift of site A |
| `results_table.csv` | Mean, SD and count over split seeds for every method and $\rho$ |


**Use of AI tools.** Claude (Anthropic, Claude Opus) was used to assist coding and report editing for this project. The author chose the research question and set up the experimental design, ran all experiments, and made all final decisions on methods, analysis, and interpretation of the outputs. The author has reviewed the AI-generated code and content and takes full responsibility for the materials presented.

