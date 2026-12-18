"""Evaluation metrics for MRI harmonization under site-age confounding.

All functions take slice arrays shaped (N_scans, N_slices, H, W) with values in
[0, 1] (the format written by data_prep/03_extract_slices.py) plus per-scan
ages. A harmonizer maps site-A test scans to look like site B; the metrics ask:

  1. Biology kept?   Does the age effect in the harmonized site-A scans match the
                     true age effect (slope), and do the scans keep their true
                     apparent age (no level shift; *_age_shift_years, ideal 0)?
                     Two read-outs:
                     a) tissue measures (GM / CSF fraction per slice, via a
                        3-class Gaussian mixture per image), slope vs age;
                     b) a brain-age probe trained on real site-B scans, slope of
                        predicted age vs true age.
  2. Site removed?   Can a classifier still tell harmonized-A from real-B?
                     (subject-level cross-validated AUC; 0.5 = indistinguishable)
  3. Intensities     Wasserstein distance between brain-intensity histograms
     matched?        of harmonized-A and real-B.

The test set is age-matched across sites, so neither the classifier nor the
slopes can be explained by age differences between the two groups.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_fill_holes
from scipy.stats import wasserstein_distance
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BRAIN_THRESH = 0.02


# ---------------------------------------------------------------- tissue measures
def brain_mask(img: np.ndarray) -> np.ndarray:
    return binary_fill_holes(img > BRAIN_THRESH)


def tissue_fractions(img: np.ndarray, seed: int = 0) -> tuple[float, float, float]:
    """(csf, gm, wm) area fractions of the brain mask for one 2D slice.

    Fits a 3-component Gaussian mixture to the in-mask intensities of this image
    alone, so it adapts to each image's contrast; components are ordered by mean
    (T1: CSF darkest, WM brightest).
    """
    m = brain_mask(img)
    v = img[m].reshape(-1, 1).astype(np.float64)
    if len(v) < 50:
        return (np.nan, np.nan, np.nan)
    init = np.percentile(v, [10, 50, 90]).reshape(-1, 1)
    gmm = GaussianMixture(3, means_init=init, random_state=seed, max_iter=200).fit(v)
    order = np.argsort(gmm.means_.ravel())
    lab = np.argsort(order)[gmm.predict(v)]  # 0=CSF, 1=GM, 2=WM
    return tuple(float((lab == k).mean()) for k in range(3))


def tissue_table(x: np.ndarray) -> np.ndarray:
    """(N_scans, 3) mean CSF/GM/WM fraction over each scan's slices."""
    out = np.array([[tissue_fractions(x[i, s].astype(np.float32)) for s in range(x.shape[1])] for i in range(len(x))])
    return np.nanmean(out, axis=1)


def slope(y: np.ndarray, age: np.ndarray) -> tuple[float, float]:
    """OLS slope of y on age and its standard error."""
    X = np.column_stack([np.ones_like(age), age])
    beta, res, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    s2 = resid @ resid / max(len(y) - 2, 1)
    se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
    return float(beta[1]), float(se)


# ---------------------------------------------------------------- brain-age probe
def _flat(x: np.ndarray) -> np.ndarray:
    return x.reshape(len(x), -1).astype(np.float32)


def fit_age_probe(x_train: np.ndarray, age_train: np.ndarray):
    """Linear brain-age regressor (ridge on raw pixels). Train it on REAL site-B scans only.

    Pixels are deliberately not standardized: that would blow up near-empty
    background pixels. Ridge shrinkage makes predicted-vs-true slopes < 1 even on
    real data, so slopes are reported as a ratio to the real-data slope.
    """
    return RidgeCV(alphas=np.logspace(-1, 6, 30)).fit(_flat(x_train), age_train)


def age_probe_metrics(probe, x: np.ndarray, age: np.ndarray) -> dict:
    pred = probe.predict(_flat(x))
    b, se = slope(pred, age)
    return {"probe_slope": b, "probe_slope_se": se, "probe_mae": float(np.mean(np.abs(pred - age))),
            "probe_corr": float(np.corrcoef(pred, age)[0, 1])}


# ---------------------------------------------------------------- site classifier
def site_auc(x_a: np.ndarray, x_b: np.ndarray, n_repeats: int = 5, n_pcs: int = 20) -> tuple[float, float]:
    """Cross-validated AUC of a classifier separating group A from group B.

    Features: brain-intensity histogram (scanner contrast) + top pixel PCs
    (texture/shape). Folds split by scan, so slices of one person never sit in
    both train and test. Returns mean and std over repeats.
    """
    x = np.concatenate([x_a, x_b]).astype(np.float32)
    y = np.r_[np.zeros(len(x_a)), np.ones(len(x_b))]
    hist = np.stack([np.histogram(s[brain_mask(s)], bins=32, range=(0, 1), density=True)[0]
                     for scan in x for s in scan]).reshape(len(x), -1)
    feats_pix = _flat(x)
    aucs = []
    for r in range(n_repeats):
        scores = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(x, y):
            pca = make_pipeline(StandardScaler(), PCA(min(n_pcs, len(tr) - 1), random_state=0)).fit(feats_pix[tr])
            f = np.hstack([hist, pca.transform(feats_pix)])
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)).fit(f[tr], y[tr])
            scores[te] = clf.predict_proba(f[te])[:, 1]
        aucs.append(roc_auc_score(y, scores))
    return float(np.mean(aucs)), float(np.std(aucs))


# ---------------------------------------------------------------- intensities
def intensity_w1(x_a: np.ndarray, x_b: np.ndarray) -> float:
    va = np.concatenate([s[brain_mask(s)] for scan in x_a for s in scan])
    vb = np.concatenate([s[brain_mask(s)] for scan in x_b for s in scan])
    return float(wasserstein_distance(va, vb))


# ---------------------------------------------------------------- simple baseline
def histogram_match(x_src: np.ndarray, x_ref: np.ndarray, per_image: bool = False, n_q: int = 256,
                    x_fit: np.ndarray | None = None) -> np.ndarray:
    """Classical non-deep harmonizer: quantile-map brain intensities to the
    reference site, separately for each slice position.

    per_image=False (default): ONE monotone map per slice position, learned from
        pooled source-site scans (x_fit, default x_src) -> pooled reference scans.
        This is the fair classical baseline; under site-age confounding the map
        itself absorbs part of the age difference, just like a deep harmonizer.
    per_image=True: every image is forced onto the reference histogram. This
        erases real tissue-proportion differences (atrophy), so it is a useful
        worst case.
    """
    out = x_src.copy()
    qs = np.linspace(0, 1, n_q)
    x_fit = x_src if x_fit is None else x_fit
    pooled = lambda arr, s: np.concatenate([im[brain_mask(im)] for im in arr[:, s]])
    for s in range(x_src.shape[1]):
        ref_q = np.quantile(pooled(x_ref, s), qs)
        site_q = None if per_image else np.quantile(pooled(x_fit, s), qs)
        for i in range(len(x_src)):
            im = x_src[i, s]
            m = brain_mask(im)
            src_q = np.quantile(im[m], qs) if per_image else site_q
            out[i, s][m] = np.interp(im[m], src_q, ref_q)
    return out


# ---------------------------------------------------------------- all together
def evaluate(harm_a: np.ndarray, age_a: np.ndarray, real_b: np.ndarray, age_b: np.ndarray,
             probe, truth: dict) -> dict:
    """All metrics for one harmonizer on the test set.

    harm_a: site-A test scans after mapping to site B (use the raw A scans for
            the 'no harmonization' baseline). real_b: site-B test scans.
    truth:  contents of eval/ground_truth.json (written by 05_ground_truth.py).
    """
    tis = tissue_table(harm_a)
    tis_b = tissue_table(real_b)
    out = {}
    for k, name in ((0, "csf"), (1, "gm")):
        b, se = slope(tis[:, k], age_a)
        out[f"{name}_slope"], out[f"{name}_slope_se"] = b, se
        out[f"{name}_slope_retention"] = b / truth[f"{name}_slope"]
        # Level shift: the test set is age-matched, so harmonized-A and real-B
        # should have the same mean; expressed in years of normal aging.
        out[f"{name}_age_shift_years"] = float((tis[:, k].mean() - tis_b[:, k].mean()) / truth[f"{name}_slope"])
    out.update(age_probe_metrics(probe, harm_a, age_a))
    out["probe_slope_retention"] = out["probe_slope"] / truth["probe_slope"]
    pred_b = probe.predict(_flat(real_b))
    out["probe_age_shift_years"] = float((probe.predict(_flat(harm_a)).mean() - pred_b.mean()) / truth["probe_slope"])
    out["site_auc"], out["site_auc_std"] = site_auc(harm_a, real_b)
    out["intensity_w1"] = intensity_w1(harm_a, real_b)
    return out
