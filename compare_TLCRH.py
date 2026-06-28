#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
compare_original_kmeans_vs_adaptive_kmeanspp_TLCRH.py

Purpose
-------
Compare the proposed adaptive KMeans++ TLCRH method with the original fixed-K
K-means method on NPC T1WI images.

Main comparison:
1) Original K-means baseline:
   - fixed K, default K=6
   - random initialization
   - repeated runs for stability estimation
   - final representative run selected by mean ARI + inverse inertia

2) Fixed-K KMeans++ baseline:
   - fixed K, default K=6
   - KMeans++ initialization
   - useful to isolate the effect of initialization from adaptive K selection

3) Proposed adaptive KMeans++:
   - candidate K from k_min to k_max
   - KMeans++ initialization
   - adaptive K selected by a composite score:
       0.35 * Silhouette_norm
     + 0.20 * Calinski-Harabasz_norm
     + 0.20 * inverse_Davies-Bouldin_norm
     + 0.25 * Stability_ARI_norm
   - final representative run selected by mean ARI + inverse inertia

Outputs
-------
outdir/
├── method_comparison_patient_level.csv
├── method_comparison_summary.csv
├── paired_adaptive_vs_original_kmeans.csv
├── adaptive_k_selection_tables/
├── label_maps/
├── qc_selected_slice/
├── figures/
└── method_comparison_partial.csv

Notes
-----
This script recomputes local Radiomics features from the original image data.
The previous feature.zip only contains final TLCRH/K-selection outputs and does
not contain the local Radiomics feature matrix, so other clustering methods
cannot be compared fairly without recomputing or saving those matrices.

Author: generated for NPC TLCRH adaptive KMeans++ comparison
"""

import argparse
import json
import math
import os
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image

from scipy import ndimage
from scipy.stats import wilcoxon

from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import MinMaxScaler

import SimpleITK as sitk
from radiomics import featureextractor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =========================================================
# Constants
# =========================================================

FEATURE_GROUP_PREFIXES = {
    "first": "original_firstorder",
    "glcm": "original_glcm",
    "gldm": "original_gldm",
    "glrlm": "original_glrlm",
    "glszm": "original_glszm",
    "ngtdm": "original_ngtdm",
}

PYRADIOMICS_CLASS_NAME = {
    "first": "firstorder",
    "glcm": "glcm",
    "gldm": "gldm",
    "glrlm": "glrlm",
    "glszm": "glszm",
    "ngtdm": "ngtdm",
}

DEFAULT_GROUPS_2D = ("first", "glcm", "gldm", "glrlm", "glszm", "ngtdm")

# Main columns saved in the final patient-level result table.
RESULT_COLUMNS = [
    "patient_id",
    "status",
    "error",
    "selected_slice_id",
    "selected_mask_area",
    "n_tumor_pixels_roi",
    "n_local_features_after_cleaning",

    "adaptive_TLCRH",
    "adaptive_best_k",
    "adaptive_silhouette",
    "adaptive_calinski_harabasz",
    "adaptive_davies_bouldin",
    "adaptive_stability_ari",
    "adaptive_composite_score",
    "adaptive_final_mean_ari",
    "adaptive_inertia",

    "original_kmeans_TLCRH",
    "original_kmeans_k",
    "original_kmeans_silhouette",
    "original_kmeans_calinski_harabasz",
    "original_kmeans_davies_bouldin",
    "original_kmeans_final_mean_ari",
    "original_kmeans_inertia",

    "fixed_kmeanspp_TLCRH",
    "fixed_kmeanspp_k",
    "fixed_kmeanspp_silhouette",
    "fixed_kmeanspp_calinski_harabasz",
    "fixed_kmeanspp_davies_bouldin",
    "fixed_kmeanspp_final_mean_ari",
    "fixed_kmeanspp_inertia",

    "delta_silhouette_adaptive_minus_original",
    "delta_ch_adaptive_minus_original",
    "delta_dbi_original_minus_adaptive",
    "delta_ari_adaptive_minus_original",
    "delta_TLCRH_adaptive_minus_original",

    "image_path",
    "mask_path",
]


# =========================================================
# Image and mask utilities
# =========================================================

def read_tif_grayscale(path: Path) -> np.ndarray:
    """Read a TIF image and convert it to a 2D float32 array."""
    img = Image.open(path)
    arr = np.asarray(img)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr.astype(np.float32)


def read_tif_mask(path: Path, threshold: float = 0.0) -> np.ndarray:
    """Read a TIF mask and convert it to a 2D uint8 binary mask."""
    img = Image.open(path)
    arr = np.asarray(img)
    if arr.ndim == 3:
        arr = arr[..., 0]
    mask = (arr > threshold).astype(np.uint8)
    return mask


def resize_mask_to_image_shape(mask: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
    """Resize binary mask to image shape using nearest-neighbor interpolation."""
    if mask.shape == target_shape:
        return mask.astype(np.uint8)
    pil = Image.fromarray(mask.astype(np.uint8))
    # PIL expects size as (width, height).
    pil = pil.resize((target_shape[1], target_shape[0]), resample=Image.NEAREST)
    out = np.asarray(pil).astype(np.uint8)
    out = (out > 0).astype(np.uint8)
    return out


def find_sequence_pairs(patient_dir: Path, sequence: str = "T1WI") -> List[Tuple[Path, Path, str]]:
    """
    Find image-mask pairs for a given sequence.

    Expected naming:
        T1WI_000.tif
        T1WI_000_mask.tif
    """
    pairs = []
    image_files = sorted(patient_dir.glob(f"{sequence}_*.tif"))
    image_files += sorted(patient_dir.glob(f"{sequence}_*.tiff"))
    image_files = [p for p in image_files if "_mask" not in p.stem.lower()]

    for img_path in image_files:
        stem = img_path.stem
        sid = stem.replace(f"{sequence}_", "")
        mask_candidates = [
            img_path.with_name(f"{stem}_mask.tif"),
            img_path.with_name(f"{stem}_mask.tiff"),
            img_path.with_name(f"{sequence}_{sid}_mask.tif"),
            img_path.with_name(f"{sequence}_{sid}_mask.tiff"),
        ]
        mask_path = None
        for cand in mask_candidates:
            if cand.exists():
                mask_path = cand
                break
        if mask_path is not None:
            pairs.append((img_path, mask_path, sid))
    return pairs


def select_largest_mask_slice(
    patient_dir: Path,
    sequence: str = "T1WI",
    mask_threshold: float = 0.0,
) -> Dict:
    """Select the 2D slice with the largest tumor mask area."""
    pairs = find_sequence_pairs(patient_dir, sequence=sequence)
    if len(pairs) == 0:
        raise FileNotFoundError(f"No image-mask pairs found in {patient_dir} for sequence={sequence}")

    best = None
    for img_path, mask_path, sid in pairs:
        img = read_tif_grayscale(img_path)
        mask = read_tif_mask(mask_path, threshold=mask_threshold)
        original_mask_shape = mask.shape
        shape_mismatch = img.shape != mask.shape
        if shape_mismatch:
            mask = resize_mask_to_image_shape(mask, img.shape)
        area = int(mask.sum())
        item = {
            "image": img,
            "mask": mask,
            "image_path": img_path,
            "mask_path": mask_path,
            "slice_id": sid,
            "mask_area": area,
            "image_shape": img.shape,
            "original_mask_shape": original_mask_shape,
            "shape_mismatch_resized": bool(shape_mismatch),
        }
        if best is None or area > best["mask_area"]:
            best = item

    if best is None or best["mask_area"] <= 0:
        raise ValueError(f"No non-empty tumor mask found in {patient_dir}")

    return best


def locate_roi_2d(
    image2d: np.ndarray,
    mask2d: np.ndarray,
    padding: int = 2,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]]:
    """Crop a bounding-box ROI around the tumor mask with padding."""
    coords = np.argwhere(mask2d > 0)
    if coords.size == 0:
        raise ValueError("Empty mask for ROI location.")
    rmin, cmin = coords.min(axis=0)
    rmax, cmax = coords.max(axis=0)

    r0 = max(0, int(rmin) - padding)
    c0 = max(0, int(cmin) - padding)
    r1 = min(image2d.shape[0], int(rmax) + padding + 1)
    c1 = min(image2d.shape[1], int(cmax) + padding + 1)

    sub_image = image2d[r0:r1, c0:c1].astype(np.float32)
    sub_mask = mask2d[r0:r1, c0:c1].astype(np.uint8)
    return sub_image, sub_mask, (r0, r1, c0, c1)


# =========================================================
# Radiomics feature extraction
# =========================================================

def build_extractor_2d(
    groups: Sequence[str] = DEFAULT_GROUPS_2D,
    bin_width: float = 25.0,
) -> featureextractor.RadiomicsFeatureExtractor:
    """Build a 2D PyRadiomics extractor without shape features."""
    settings = {
        "binWidth": bin_width,
        "force2D": True,
        "force2Ddimension": 0,
        "normalize": False,
        "removeOutliers": None,
        "geometryTolerance": 1e-3,
        "label": 1,
    }
    extractor = featureextractor.RadiomicsFeatureExtractor(**settings)
    extractor.disableAllImageTypes()
    extractor.enableImageTypeByName("Original")
    extractor.disableAllFeatures()

    for g in groups:
        cls = PYRADIOMICS_CLASS_NAME[g]
        extractor.enableFeatureClassByName(cls)
    return extractor


def collect_grouped_features(
    result_dict: Dict,
    groups: Sequence[str] = DEFAULT_GROUPS_2D,
) -> Dict[str, float]:
    """Collect original first-order and texture features from a PyRadiomics output dict."""
    output = {}
    for key, value in result_dict.items():
        if not isinstance(key, str):
            continue
        if key.startswith("diagnostics_"):
            continue
        keep = False
        for g in groups:
            if key.startswith(FEATURE_GROUP_PREFIXES[g]):
                keep = True
                break
        if not keep:
            continue
        try:
            output[key] = float(value)
        except Exception:
            try:
                output[key] = float(np.asarray(value).ravel()[0])
            except Exception:
                output[key] = np.nan
    return output


def build_local_mask_2d(shape: Tuple[int, int], center_rc: Tuple[int, int], radius: int) -> np.ndarray:
    """Build a square local patch mask centered at a tumor pixel."""
    r, c = center_rc
    h, w = shape
    r0 = max(0, r - radius)
    r1 = min(h, r + radius + 1)
    c0 = max(0, c - radius)
    c1 = min(w, c + radius + 1)
    local_mask = np.zeros(shape, dtype=np.uint8)
    local_mask[r0:r1, c0:c1] = 1
    return local_mask


def single_patch_features_2d(
    sub_image: np.ndarray,
    center_rc: Tuple[int, int],
    radius: int,
    extractor: featureextractor.RadiomicsFeatureExtractor,
    groups: Sequence[str] = DEFAULT_GROUPS_2D,
) -> Dict[str, float]:
    """Extract radiomics features from one local patch."""
    local_mask = build_local_mask_2d(sub_image.shape, center_rc, radius)
    if local_mask.sum() < 2:
        return {}

    img_sitk = sitk.GetImageFromArray(sub_image.astype(np.float32))
    mask_sitk = sitk.GetImageFromArray(local_mask.astype(np.uint8))

    try:
        result = extractor.execute(img_sitk, mask_sitk)
        feats = collect_grouped_features(result, groups=groups)
    except Exception:
        feats = {}
    return feats


def sanitize_and_scale_feature_matrix(
    feature_rows: List[Dict[str, float]],
) -> Tuple[np.ndarray, List[str]]:
    """Convert feature dictionaries to a clean Min-Max scaled feature matrix."""
    if len(feature_rows) == 0:
        raise ValueError("No feature rows extracted.")

    # Use the union of keys, then sort to ensure stable order.
    keys = sorted(set().union(*[set(r.keys()) for r in feature_rows]))
    if len(keys) == 0:
        raise ValueError("No radiomics feature keys extracted.")

    X = np.empty((len(feature_rows), len(keys)), dtype=np.float64)
    X[:] = np.nan
    for i, row in enumerate(feature_rows):
        for j, k in enumerate(keys):
            X[i, j] = row.get(k, np.nan)

    X[~np.isfinite(X)] = np.nan

    # Remove all-NaN columns before imputation.
    not_all_nan = ~np.all(np.isnan(X), axis=0)
    X = X[:, not_all_nan]
    keys = [k for k, keep in zip(keys, not_all_nan) if keep]

    if X.shape[1] == 0:
        raise ValueError("All radiomics feature columns are NaN.")

    imputer = SimpleImputer(strategy="median")
    X = imputer.fit_transform(X)

    # Remove constant columns.
    std = np.nanstd(X, axis=0)
    keep_cols = std > 1e-12
    X = X[:, keep_cols]
    keys = [k for k, keep in zip(keys, keep_cols) if keep]

    if X.shape[1] == 0:
        raise ValueError("All radiomics feature columns are constant after cleaning.")

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X).astype(np.float32)

    return X_scaled, keys


def extract_local_radiomics_matrix_2d(
    image2d: np.ndarray,
    mask2d: np.ndarray,
    radius: int,
    extractor: featureextractor.RadiomicsFeatureExtractor,
    groups: Sequence[str] = DEFAULT_GROUPS_2D,
    roi_padding: Optional[int] = None,
    verbose: bool = False,
) -> Dict:
    """Extract local radiomics feature matrix from tumor pixels on one 2D slice."""
    if roi_padding is None:
        roi_padding = radius

    sub_image, sub_mask, bbox = locate_roi_2d(image2d, mask2d, padding=roi_padding)
    coords = np.argwhere(sub_mask > 0)
    if coords.shape[0] < 5:
        raise ValueError(f"Too few tumor pixels in selected ROI: {coords.shape[0]}")

    feature_rows = []
    valid_coords = []

    for idx, (r, c) in enumerate(coords):
        feats = single_patch_features_2d(
            sub_image=sub_image,
            center_rc=(int(r), int(c)),
            radius=radius,
            extractor=extractor,
            groups=groups,
        )
        if len(feats) > 0:
            feature_rows.append(feats)
            valid_coords.append((int(r), int(c)))

        if verbose and (idx + 1) % 500 == 0:
            print(f"    extracted local patches: {idx + 1}/{coords.shape[0]}")

    if len(feature_rows) < 5:
        raise ValueError(f"Too few valid local radiomics patches: {len(feature_rows)}")

    X_scaled, feature_names = sanitize_and_scale_feature_matrix(feature_rows)

    return {
        "X": X_scaled,
        "coords": np.asarray(valid_coords, dtype=np.int32),
        "sub_image": sub_image,
        "sub_mask": sub_mask,
        "bbox": bbox,
        "feature_names": feature_names,
    }


# =========================================================
# Clustering and metrics
# =========================================================

def safe_candidate_ks(
    n_samples: int,
    k_min: int,
    k_max: int,
    min_cluster_size: int = 5,
) -> List[int]:
    """Return candidate K values feasible for the number of samples."""
    upper = min(k_max, max(1, n_samples // max(1, min_cluster_size)))
    ks = [k for k in range(k_min, upper + 1) if k >= 2 and k < n_samples]
    return ks


def run_kmeans(
    X: np.ndarray,
    k: int,
    init: str,
    random_state: int,
    n_init: int,
    max_iter: int = 300,
) -> KMeans:
    """Run sklearn KMeans with given initialization."""
    km = KMeans(
        n_clusters=int(k),
        init=init,
        n_init=int(n_init),
        max_iter=int(max_iter),
        random_state=int(random_state),
        algorithm="lloyd",
    )
    km.fit(X)
    return km


def compute_cluster_metrics(X: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """Compute internal clustering metrics for a single label vector."""
    unique = np.unique(labels)
    out = {
        "silhouette": np.nan,
        "calinski_harabasz": np.nan,
        "davies_bouldin": np.nan,
    }
    if len(unique) < 2 or len(unique) >= X.shape[0]:
        return out

    try:
        out["silhouette"] = float(silhouette_score(X, labels))
    except Exception:
        out["silhouette"] = np.nan

    try:
        out["calinski_harabasz"] = float(calinski_harabasz_score(X, labels))
    except Exception:
        out["calinski_harabasz"] = np.nan

    try:
        out["davies_bouldin"] = float(davies_bouldin_score(X, labels))
    except Exception:
        out["davies_bouldin"] = np.nan

    return out


def pairwise_ari_matrix(label_list: List[np.ndarray]) -> np.ndarray:
    """Compute a pairwise ARI matrix for repeated clustering labels."""
    R = len(label_list)
    mat = np.eye(R, dtype=np.float64)
    for i in range(R):
        for j in range(i + 1, R):
            val = adjusted_rand_score(label_list[i], label_list[j])
            mat[i, j] = val
            mat[j, i] = val
    return mat


def mean_offdiag_ari(ari_mat: np.ndarray) -> float:
    """Mean ARI excluding diagonal."""
    R = ari_mat.shape[0]
    if R <= 1:
        return 1.0
    return float((ari_mat.sum() - R) / (R * (R - 1)))


def normalize_values(values: np.ndarray, higher_is_better: bool = True) -> np.ndarray:
    """Normalize values to [0, 1], with optional inverse direction."""
    v = np.asarray(values, dtype=np.float64)
    out = np.zeros_like(v, dtype=np.float64)
    finite = np.isfinite(v)
    if finite.sum() == 0:
        return out
    vv = v[finite]
    vmin = np.min(vv)
    vmax = np.max(vv)
    if abs(vmax - vmin) < 1e-12:
        out[finite] = 1.0
    else:
        if higher_is_better:
            out[finite] = (vv - vmin) / (vmax - vmin)
        else:
            out[finite] = (vmax - vv) / (vmax - vmin)
    return out


def estimate_stability_for_k(
    X: np.ndarray,
    k: int,
    init: str,
    repeats: int,
    base_seed: int,
    n_init_per_run: int,
) -> Tuple[float, List[np.ndarray], List[float]]:
    """Repeat KMeans to estimate stability for a candidate K."""
    labels_list = []
    inertia_list = []
    for r in range(int(repeats)):
        seed = int(base_seed + 1009 * r + 17 * k)
        km = run_kmeans(X, k=k, init=init, random_state=seed, n_init=n_init_per_run)
        labels_list.append(km.labels_.astype(np.int32))
        inertia_list.append(float(km.inertia_))

    ari_mat = pairwise_ari_matrix(labels_list)
    stability = mean_offdiag_ari(ari_mat)
    return stability, labels_list, inertia_list


def adaptive_k_selection_kmeanspp(
    X: np.ndarray,
    k_min: int,
    k_max: int,
    stability_repeats: int,
    random_state: int,
    min_cluster_size: int = 5,
    n_init_per_run: int = 20,
    out_csv: Optional[Path] = None,
) -> pd.DataFrame:
    """Select K using KMeans++ and composite internal/stability score."""
    ks = safe_candidate_ks(
        n_samples=X.shape[0],
        k_min=k_min,
        k_max=k_max,
        min_cluster_size=min_cluster_size,
    )
    if len(ks) == 0:
        raise ValueError(
            f"No feasible K found: n_samples={X.shape[0]}, "
            f"k_min={k_min}, k_max={k_max}, min_cluster_size={min_cluster_size}"
        )

    rows = []
    for k in ks:
        # Main run for internal metrics
        km = run_kmeans(
            X, k=k, init="k-means++",
            random_state=random_state + 13 * k,
            n_init=n_init_per_run,
        )
        labels = km.labels_.astype(np.int32)
        metrics = compute_cluster_metrics(X, labels)
        stability, _, _ = estimate_stability_for_k(
            X,
            k=k,
            init="k-means++",
            repeats=stability_repeats,
            base_seed=random_state + 5000,
            n_init_per_run=n_init_per_run,
        )

        counts = np.bincount(labels, minlength=k)
        min_count = int(counts.min()) if counts.size > 0 else 0

        rows.append({
            "k": int(k),
            "silhouette": metrics["silhouette"],
            "calinski_harabasz": metrics["calinski_harabasz"],
            "davies_bouldin": metrics["davies_bouldin"],
            "stability_ari": float(stability),
            "inertia": float(km.inertia_),
            "min_cluster_size_observed": min_count,
        })

    df = pd.DataFrame(rows)
    df["silhouette_norm"] = normalize_values(df["silhouette"].values, higher_is_better=True)
    df["calinski_harabasz_norm"] = normalize_values(df["calinski_harabasz"].values, higher_is_better=True)
    df["davies_bouldin_norm_inv"] = normalize_values(df["davies_bouldin"].values, higher_is_better=False)
    df["stability_ari_norm"] = normalize_values(df["stability_ari"].values, higher_is_better=True)

    df["small_cluster_penalty"] = 0.0
    df.loc[df["min_cluster_size_observed"] < min_cluster_size, "small_cluster_penalty"] = 1.0

    df["composite_score"] = (
        0.35 * df["silhouette_norm"]
        + 0.20 * df["calinski_harabasz_norm"]
        + 0.20 * df["davies_bouldin_norm_inv"]
        + 0.25 * df["stability_ari_norm"]
        - df["small_cluster_penalty"]
    )

    df["is_best"] = False
    best_idx = int(df["composite_score"].idxmax())
    df.loc[best_idx, "is_best"] = True

    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)

    return df


def stable_final_clustering(
    X: np.ndarray,
    k: int,
    init: str,
    repeats: int,
    random_state: int,
    n_init_per_run: int,
) -> Dict:
    """
    Select a representative clustering run among repeated KMeans runs.

    Selection score:
        0.70 * mean ARI with other runs + 0.30 * inverse normalized inertia
    """
    labels_list = []
    inertia_list = []
    centers_list = []

    for r in range(int(repeats)):
        seed = int(random_state + 2027 * r + 31 * k)
        km = run_kmeans(X, k=k, init=init, random_state=seed, n_init=n_init_per_run)
        labels_list.append(km.labels_.astype(np.int32))
        inertia_list.append(float(km.inertia_))
        centers_list.append(km.cluster_centers_.copy())

    ari_mat = pairwise_ari_matrix(labels_list)
    R = len(labels_list)
    if R <= 1:
        mean_ari_each = np.ones(R, dtype=np.float64)
    else:
        mean_ari_each = (ari_mat.sum(axis=1) - 1.0) / (R - 1)

    inertia_arr = np.asarray(inertia_list, dtype=np.float64)
    inertia_inv = normalize_values(inertia_arr, higher_is_better=False)
    final_score = 0.70 * mean_ari_each + 0.30 * inertia_inv
    best_r = int(np.argmax(final_score))

    labels = labels_list[best_r]
    metrics = compute_cluster_metrics(X, labels)

    return {
        "labels": labels,
        "centers": centers_list[best_r],
        "selected_run": best_r,
        "final_mean_ari": float(mean_ari_each[best_r]),
        "global_mean_ari": mean_offdiag_ari(ari_mat),
        "inertia": float(inertia_arr[best_r]),
        "silhouette": metrics["silhouette"],
        "calinski_harabasz": metrics["calinski_harabasz"],
        "davies_bouldin": metrics["davies_bouldin"],
    }


# =========================================================
# TLCRH and visualization
# =========================================================

def make_label_map(
    sub_mask: np.ndarray,
    coords: np.ndarray,
    labels0: np.ndarray,
) -> np.ndarray:
    """Map 0-based labels back to the 2D ROI. Background is 0, clusters are 1..K."""
    label_map = np.zeros(sub_mask.shape, dtype=np.int32)
    for (r, c), lab in zip(coords, labels0):
        label_map[int(r), int(c)] = int(lab) + 1
    return label_map


def calculate_tlcrh_connectivity(
    label_map: np.ndarray,
    min_total_size: int = 1,
    small_region_thresh: int = 1,
    connectivity: int = 2,
) -> float:
    """
    Calculate TLCRH from a 2D habitat label map.

    TLCRH = 1 - (1/N) * sum_k M_k / Q_k

    N   : total tumor pixels
    M_k : size of the largest connected component in habitat k
    Q_k : number of effective connected components in habitat k
    """
    tumor = label_map > 0
    N = int(tumor.sum())
    if N < min_total_size:
        return np.nan

    structure = ndimage.generate_binary_structure(rank=2, connectivity=connectivity)
    labels_unique = sorted([int(x) for x in np.unique(label_map) if x > 0])

    total = 0.0
    for k in labels_unique:
        binary = (label_map == k)
        cc, n_cc = ndimage.label(binary, structure=structure)
        if n_cc <= 0:
            continue

        sizes = np.bincount(cc.ravel())[1:]
        sizes = sizes[sizes >= small_region_thresh]
        if sizes.size == 0:
            continue

        qk = int(sizes.size)
        mk = int(sizes.max())
        total += mk / max(qk, 1)

    tlcrh = 1.0 - total / float(N)
    return float(tlcrh)


def save_label_map_png(label_map: np.ndarray, out_png: Path, title: str = "") -> None:
    """Save label map visualization."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(5, 5))
    plt.imshow(label_map, interpolation="nearest")
    plt.axis("off")
    if title:
        plt.title(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()


def save_mask_qc_png(image2d: np.ndarray, mask2d: np.ndarray, out_png: Path, title: str = "") -> None:
    """Save selected slice QC image with mask contour overlay."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(5, 5))
    plt.imshow(image2d, cmap="gray")
    try:
        plt.contour(mask2d, levels=[0.5], linewidths=1.0)
    except Exception:
        pass
    plt.axis("off")
    if title:
        plt.title(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()


# =========================================================
# Patient-level processing
# =========================================================

def process_one_patient(
    patient_dir: Path,
    patient_id: str,
    args: argparse.Namespace,
    extractor: featureextractor.RadiomicsFeatureExtractor,
) -> Dict:
    """Compute proposed and baseline TLCRH for one patient."""
    result = {col: np.nan for col in RESULT_COLUMNS}
    result["patient_id"] = patient_id
    result["status"] = "failed"
    result["error"] = ""

    try:
        selected = select_largest_mask_slice(
            patient_dir=patient_dir,
            sequence=args.sequence,
            mask_threshold=args.mask_threshold,
        )
        image2d = selected["image"]
        mask2d = selected["mask"]
        result["selected_slice_id"] = selected["slice_id"]
        result["selected_mask_area"] = int(selected["mask_area"])
        result["image_path"] = str(selected["image_path"])
        result["mask_path"] = str(selected["mask_path"])

        # Save QC image once
        if args.save_qc:
            qc_png = Path(args.outdir) / "qc_selected_slice" / f"{patient_id}_{args.sequence}_selected_slice_qc.png"
            save_mask_qc_png(
                image2d=image2d,
                mask2d=mask2d,
                out_png=qc_png,
                title=f"{patient_id} {args.sequence} selected slice",
            )

        feat = extract_local_radiomics_matrix_2d(
            image2d=image2d,
            mask2d=mask2d,
            radius=args.radius,
            extractor=extractor,
            groups=DEFAULT_GROUPS_2D,
            roi_padding=args.radius,
            verbose=args.verbose,
        )
        X = feat["X"]
        coords = feat["coords"]
        sub_mask = feat["sub_mask"]

        result["n_tumor_pixels_roi"] = int(coords.shape[0])
        result["n_local_features_after_cleaning"] = int(X.shape[1])

        # -------------------------
        # Proposed adaptive KMeans++
        # -------------------------
        k_table_path = Path(args.outdir) / "adaptive_k_selection_tables" / f"{patient_id}_{args.sequence}_adaptive_kmeanspp_k_selection.csv"
        kdf = adaptive_k_selection_kmeanspp(
            X=X,
            k_min=args.k_min,
            k_max=args.k_max,
            stability_repeats=args.stability_repeats,
            random_state=args.random_state,
            min_cluster_size=args.min_cluster_size,
            n_init_per_run=args.kmeanspp_n_init,
            out_csv=k_table_path,
        )
        best_row = kdf.loc[kdf["is_best"]].iloc[0]
        best_k = int(best_row["k"])
        adaptive_final = stable_final_clustering(
            X=X,
            k=best_k,
            init="k-means++",
            repeats=args.final_repeats,
            random_state=args.random_state + 10000,
            n_init_per_run=args.kmeanspp_n_init,
        )
        adaptive_map = make_label_map(sub_mask, coords, adaptive_final["labels"])
        adaptive_tlcrh = calculate_tlcrh_connectivity(
            adaptive_map,
            min_total_size=args.min_total_size,
            small_region_thresh=args.small_region_thresh,
            connectivity=2,
        )

        result["adaptive_TLCRH"] = adaptive_tlcrh
        result["adaptive_best_k"] = best_k
        result["adaptive_silhouette"] = adaptive_final["silhouette"]
        result["adaptive_calinski_harabasz"] = adaptive_final["calinski_harabasz"]
        result["adaptive_davies_bouldin"] = adaptive_final["davies_bouldin"]
        result["adaptive_stability_ari"] = float(best_row["stability_ari"])
        result["adaptive_composite_score"] = float(best_row["composite_score"])
        result["adaptive_final_mean_ari"] = adaptive_final["final_mean_ari"]
        result["adaptive_inertia"] = adaptive_final["inertia"]

        # -------------------------
        # Original fixed-K random K-means baseline
        # -------------------------
        baseline_k = min(int(args.baseline_k), X.shape[0] - 1)
        baseline_k = max(2, baseline_k)

        original_final = stable_final_clustering(
            X=X,
            k=baseline_k,
            init="random",
            repeats=args.baseline_repeats,
            random_state=args.random_state + 20000,
            n_init_per_run=args.original_n_init,
        )
        original_map = make_label_map(sub_mask, coords, original_final["labels"])
        original_tlcrh = calculate_tlcrh_connectivity(
            original_map,
            min_total_size=args.min_total_size,
            small_region_thresh=args.small_region_thresh,
            connectivity=2,
        )

        result["original_kmeans_TLCRH"] = original_tlcrh
        result["original_kmeans_k"] = baseline_k
        result["original_kmeans_silhouette"] = original_final["silhouette"]
        result["original_kmeans_calinski_harabasz"] = original_final["calinski_harabasz"]
        result["original_kmeans_davies_bouldin"] = original_final["davies_bouldin"]
        result["original_kmeans_final_mean_ari"] = original_final["final_mean_ari"]
        result["original_kmeans_inertia"] = original_final["inertia"]

        # -------------------------
        # Fixed-K KMeans++ baseline
        # -------------------------
        fixedpp_final = stable_final_clustering(
            X=X,
            k=baseline_k,
            init="k-means++",
            repeats=args.baseline_repeats,
            random_state=args.random_state + 30000,
            n_init_per_run=args.kmeanspp_n_init,
        )
        fixedpp_map = make_label_map(sub_mask, coords, fixedpp_final["labels"])
        fixedpp_tlcrh = calculate_tlcrh_connectivity(
            fixedpp_map,
            min_total_size=args.min_total_size,
            small_region_thresh=args.small_region_thresh,
            connectivity=2,
        )

        result["fixed_kmeanspp_TLCRH"] = fixedpp_tlcrh
        result["fixed_kmeanspp_k"] = baseline_k
        result["fixed_kmeanspp_silhouette"] = fixedpp_final["silhouette"]
        result["fixed_kmeanspp_calinski_harabasz"] = fixedpp_final["calinski_harabasz"]
        result["fixed_kmeanspp_davies_bouldin"] = fixedpp_final["davies_bouldin"]
        result["fixed_kmeanspp_final_mean_ari"] = fixedpp_final["final_mean_ari"]
        result["fixed_kmeanspp_inertia"] = fixedpp_final["inertia"]

        # Deltas: positive means proposed is better for these directions.
        result["delta_silhouette_adaptive_minus_original"] = result["adaptive_silhouette"] - result["original_kmeans_silhouette"]
        result["delta_ch_adaptive_minus_original"] = result["adaptive_calinski_harabasz"] - result["original_kmeans_calinski_harabasz"]
        result["delta_dbi_original_minus_adaptive"] = result["original_kmeans_davies_bouldin"] - result["adaptive_davies_bouldin"]
        result["delta_ari_adaptive_minus_original"] = result["adaptive_final_mean_ari"] - result["original_kmeans_final_mean_ari"]
        result["delta_TLCRH_adaptive_minus_original"] = result["adaptive_TLCRH"] - result["original_kmeans_TLCRH"]

        # Save label maps if requested
        if args.save_label_maps:
            label_dir = Path(args.outdir) / "label_maps"
            save_label_map_png(
                adaptive_map,
                label_dir / f"{patient_id}_{args.sequence}_adaptive_kmeanspp_label_map.png",
                title=f"{patient_id} adaptive KMeans++ K={best_k}",
            )
            save_label_map_png(
                original_map,
                label_dir / f"{patient_id}_{args.sequence}_original_kmeans_fixedK{baseline_k}_label_map.png",
                title=f"{patient_id} original KMeans K={baseline_k}",
            )
            save_label_map_png(
                fixedpp_map,
                label_dir / f"{patient_id}_{args.sequence}_fixed_kmeanspp_fixedK{baseline_k}_label_map.png",
                title=f"{patient_id} fixed KMeans++ K={baseline_k}",
            )

        result["status"] = "success"
        result["error"] = ""

    except Exception as e:
        result["status"] = "failed"
        result["error"] = f"{type(e).__name__}: {e}"
        if args.verbose:
            traceback.print_exc()

    return result


# =========================================================
# Summary and plotting
# =========================================================

def make_result_dataframe(rows: List[Dict]) -> pd.DataFrame:
    """Make a result DataFrame with stable columns."""
    df = pd.DataFrame(rows)
    for col in RESULT_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    return df[RESULT_COLUMNS]


def safe_wilcoxon_p(x: np.ndarray, y: np.ndarray, alternative: str = "greater") -> float:
    """Wilcoxon paired test p value with robust error handling."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x = x[ok]
    y = y[ok]
    if len(x) < 3:
        return np.nan
    try:
        stat, p = wilcoxon(x, y, alternative=alternative, zero_method="wilcox")
        return float(p)
    except Exception:
        return np.nan


def summarize_methods(df: pd.DataFrame, outdir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Create method-level and paired comparison summaries."""
    success = df[df["status"] == "success"].copy()

    methods = [
        ("Adaptive KMeans++", "adaptive", "adaptive_TLCRH", "adaptive_best_k",
         "adaptive_silhouette", "adaptive_calinski_harabasz", "adaptive_davies_bouldin",
         "adaptive_final_mean_ari", "adaptive_inertia"),
        ("Original K-means fixed K", "original", "original_kmeans_TLCRH", "original_kmeans_k",
         "original_kmeans_silhouette", "original_kmeans_calinski_harabasz", "original_kmeans_davies_bouldin",
         "original_kmeans_final_mean_ari", "original_kmeans_inertia"),
        ("Fixed KMeans++ fixed K", "fixedpp", "fixed_kmeanspp_TLCRH", "fixed_kmeanspp_k",
         "fixed_kmeanspp_silhouette", "fixed_kmeanspp_calinski_harabasz", "fixed_kmeanspp_davies_bouldin",
         "fixed_kmeanspp_final_mean_ari", "fixed_kmeanspp_inertia"),
    ]

    rows = []
    for method_name, _, tlcrh_col, k_col, sil_col, ch_col, dbi_col, ari_col, inertia_col in methods:
        rows.append({
            "method": method_name,
            "n": int(success[tlcrh_col].notna().sum()),
            "K_mean": float(success[k_col].mean()),
            "TLCRH_mean": float(success[tlcrh_col].mean()),
            "TLCRH_sd": float(success[tlcrh_col].std()),
            "silhouette_mean": float(success[sil_col].mean()),
            "calinski_harabasz_mean": float(success[ch_col].mean()),
            "davies_bouldin_mean": float(success[dbi_col].mean()),
            "final_mean_ari_mean": float(success[ari_col].mean()),
            "inertia_mean": float(success[inertia_col].mean()),
        })
    method_summary = pd.DataFrame(rows)

    paired_rows = []

    comparisons = [
        ("Adaptive KMeans++ vs Original K-means", "adaptive", "original_kmeans"),
        ("Adaptive KMeans++ vs Fixed KMeans++", "adaptive", "fixed_kmeanspp"),
    ]

    metric_defs = [
        ("TLCRH", "TLCRH", None),
        ("Silhouette", "silhouette", "higher"),
        ("Calinski-Harabasz", "calinski_harabasz", "higher"),
        ("Davies-Bouldin", "davies_bouldin", "lower"),
        ("Final mean ARI", "final_mean_ari", "higher"),
        ("Inertia", "inertia", "context"),
    ]

    def col(prefix, metric):
        if prefix == "adaptive":
            if metric == "TLCRH":
                return "adaptive_TLCRH"
            if metric == "final_mean_ari":
                return "adaptive_final_mean_ari"
            return f"adaptive_{metric}"
        if prefix == "original_kmeans":
            if metric == "TLCRH":
                return "original_kmeans_TLCRH"
            if metric == "final_mean_ari":
                return "original_kmeans_final_mean_ari"
            return f"original_kmeans_{metric}"
        if prefix == "fixed_kmeanspp":
            if metric == "TLCRH":
                return "fixed_kmeanspp_TLCRH"
            if metric == "final_mean_ari":
                return "fixed_kmeanspp_final_mean_ari"
            return f"fixed_kmeanspp_{metric}"
        raise ValueError(prefix)

    for comp_name, p1, p2 in comparisons:
        for metric_name, metric, direction in metric_defs:
            c1 = col(p1, metric)
            c2 = col(p2, metric)
            x = success[c1].astype(float)
            y = success[c2].astype(float)
            ok = np.isfinite(x) & np.isfinite(y)
            x = x[ok]
            y = y[ok]
            if len(x) == 0:
                continue

            if direction == "higher":
                improved = float((x > y).mean() * 100.0)
                p_value = safe_wilcoxon_p(x.values, y.values, alternative="greater")
                better_direction = "higher is better"
            elif direction == "lower":
                improved = float((x < y).mean() * 100.0)
                p_value = safe_wilcoxon_p(y.values, x.values, alternative="greater")
                better_direction = "lower is better"
            elif direction == "context":
                improved = np.nan
                p_value = np.nan
                better_direction = "context-dependent"
            else:
                improved = np.nan
                p_value = np.nan
                better_direction = "not a quality metric"

            paired_rows.append({
                "comparison": comp_name,
                "metric": metric_name,
                "adaptive_or_method1_mean": float(x.mean()),
                "baseline_or_method2_mean": float(y.mean()),
                "mean_difference_method1_minus_method2": float((x - y).mean()),
                "patients_improved_percent": improved,
                "better_direction": better_direction,
                "wilcoxon_p_value": p_value,
            })

    paired_summary = pd.DataFrame(paired_rows)

    outdir.mkdir(parents=True, exist_ok=True)
    method_summary.to_csv(outdir / "method_comparison_summary.csv", index=False)
    paired_summary.to_csv(outdir / "paired_method_comparison_summary.csv", index=False)
    return method_summary, paired_summary


def plot_summary_figures(df: pd.DataFrame, outdir: Path) -> None:
    """Generate simple comparison figures."""
    fig_dir = outdir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    success = df[df["status"] == "success"].copy()
    if success.empty:
        return

    # Best K distribution
    plt.figure(figsize=(6.5, 4.5))
    counts = success["adaptive_best_k"].value_counts().sort_index()
    plt.bar([str(int(k)) for k in counts.index], counts.values)
    plt.xlabel("Adaptive best K")
    plt.ylabel("Number of patients")
    plt.title("Distribution of adaptive best K")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_best_k_distribution.png", dpi=300)
    plt.close()

    # Silhouette comparison
    plt.figure(figsize=(7.0, 4.8))
    data = [
        success["adaptive_silhouette"].astype(float).dropna(),
        success["original_kmeans_silhouette"].astype(float).dropna(),
        success["fixed_kmeanspp_silhouette"].astype(float).dropna(),
    ]
    plt.boxplot(data, labels=["Adaptive\nKMeans++", "Original\nK-means", "Fixed\nKMeans++"])
    plt.ylabel("Silhouette coefficient")
    plt.title("Silhouette comparison")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_silhouette_comparison.png", dpi=300)
    plt.close()

    # DBI comparison
    plt.figure(figsize=(7.0, 4.8))
    data = [
        success["adaptive_davies_bouldin"].astype(float).dropna(),
        success["original_kmeans_davies_bouldin"].astype(float).dropna(),
        success["fixed_kmeanspp_davies_bouldin"].astype(float).dropna(),
    ]
    plt.boxplot(data, labels=["Adaptive\nKMeans++", "Original\nK-means", "Fixed\nKMeans++"])
    plt.ylabel("Davies-Bouldin index")
    plt.title("Davies-Bouldin comparison")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_dbi_comparison.png", dpi=300)
    plt.close()

    # Stability comparison
    plt.figure(figsize=(7.0, 4.8))
    data = [
        success["adaptive_final_mean_ari"].astype(float).dropna(),
        success["original_kmeans_final_mean_ari"].astype(float).dropna(),
        success["fixed_kmeanspp_final_mean_ari"].astype(float).dropna(),
    ]
    plt.boxplot(data, labels=["Adaptive\nKMeans++", "Original\nK-means", "Fixed\nKMeans++"])
    plt.ylabel("Final mean ARI")
    plt.title("Stability comparison")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_stability_ari_comparison.png", dpi=300)
    plt.close()

    # TLCRH distribution comparison
    plt.figure(figsize=(7.0, 4.8))
    data = [
        success["adaptive_TLCRH"].astype(float).dropna(),
        success["original_kmeans_TLCRH"].astype(float).dropna(),
        success["fixed_kmeanspp_TLCRH"].astype(float).dropna(),
    ]
    plt.boxplot(data, labels=["Adaptive\nKMeans++", "Original\nK-means", "Fixed\nKMeans++"])
    plt.ylabel("TLCRH")
    plt.title("TLCRH distribution comparison")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_TLCRH_comparison.png", dpi=300)
    plt.close()

    # Mean metrics bar chart
    metrics = [
        ("Silhouette", "adaptive_silhouette", "original_kmeans_silhouette", "fixed_kmeanspp_silhouette"),
        ("DBI", "adaptive_davies_bouldin", "original_kmeans_davies_bouldin", "fixed_kmeanspp_davies_bouldin"),
        ("Final ARI", "adaptive_final_mean_ari", "original_kmeans_final_mean_ari", "fixed_kmeanspp_final_mean_ari"),
    ]
    labels = [m[0] for m in metrics]
    adaptive_means = [success[m[1]].mean() for m in metrics]
    original_means = [success[m[2]].mean() for m in metrics]
    fixedpp_means = [success[m[3]].mean() for m in metrics]

    x = np.arange(len(labels))
    width = 0.25
    plt.figure(figsize=(8.0, 4.8))
    plt.bar(x - width, adaptive_means, width, label="Adaptive KMeans++")
    plt.bar(x, original_means, width, label="Original K-means")
    plt.bar(x + width, fixedpp_means, width, label="Fixed KMeans++")
    plt.xticks(x, labels)
    plt.ylabel("Mean value")
    plt.title("Mean metric comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_mean_metric_comparison.png", dpi=300)
    plt.close()


# =========================================================
# Main
# =========================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare original fixed-K K-means with adaptive KMeans++ TLCRH."
    )

    parser.add_argument("--data_root", type=str, default="/chenyun10/wal2/dataset/NPC/foshan")
    parser.add_argument("--outdir", type=str, default="/chenyun10/wal2/NPC/feature_compare_kmeans")
    parser.add_argument("--sequence", type=str, default="T1WI")

    parser.add_argument("--start", type=int, default=None, help="Optional starting patient ID.")
    parser.add_argument("--end", type=int, default=None, help="Optional ending patient ID.")
    parser.add_argument("--patient_ids", type=str, default=None,
                        help="Optional comma-separated patient IDs, e.g., 001,002,003.")

    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--mask_threshold", type=float, default=0.0)

    parser.add_argument("--k_min", type=int, default=2)
    parser.add_argument("--k_max", type=int, default=6)
    parser.add_argument("--baseline_k", type=int, default=6,
                        help="Fixed K for the original K-means baseline and fixed KMeans++ baseline.")

    parser.add_argument("--stability_repeats", type=int, default=20)
    parser.add_argument("--final_repeats", type=int, default=50)
    parser.add_argument("--baseline_repeats", type=int, default=50)

    parser.add_argument("--kmeanspp_n_init", type=int, default=20,
                        help="n_init used in each KMeans++ run.")
    parser.add_argument("--original_n_init", type=int, default=1,
                        help="n_init used in each original random-initialized K-means run. "
                             "Use 1 to reflect classical random initialization.")

    parser.add_argument("--min_cluster_size", type=int, default=5)
    parser.add_argument("--min_total_size", type=int, default=1)
    parser.add_argument("--small_region_thresh", type=int, default=1)

    parser.add_argument("--bin_width", type=float, default=25.0)
    parser.add_argument("--random_state", type=int, default=42)

    parser.add_argument("--save_label_maps", action="store_true", default=True)
    parser.add_argument("--save_qc", action="store_true", default=True)
    parser.add_argument("--no_save_label_maps", action="store_false", dest="save_label_maps")
    parser.add_argument("--no_save_qc", action="store_false", dest="save_qc")

    parser.add_argument("--partial_every", type=int, default=5)
    parser.add_argument("--verbose", action="store_true")

    return parser.parse_args()


def resolve_patient_dirs(data_root: Path, args: argparse.Namespace) -> List[Tuple[str, Path]]:
    """Resolve patient folders from arguments."""
    all_dirs = sorted([p for p in data_root.iterdir() if p.is_dir()])

    if args.patient_ids:
        wanted = [x.strip() for x in args.patient_ids.split(",") if x.strip()]
        out = []
        for pid in wanted:
            pid_z = str(pid).zfill(3)
            cand = data_root / pid_z
            if not cand.exists():
                cand = data_root / str(pid)
            if cand.exists():
                out.append((pid_z, cand))
        return out

    out = []
    for p in all_dirs:
        name = p.name
        try:
            num = int(name)
        except Exception:
            # For non-numeric folder names, keep only if no start/end constraint.
            if args.start is None and args.end is None:
                out.append((name, p))
            continue

        if args.start is not None and num < args.start:
            continue
        if args.end is not None and num > args.end:
            continue
        out.append((str(num).zfill(3), p))
    return out


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if not data_root.exists():
        raise FileNotFoundError(f"data_root does not exist: {data_root}")

    patient_dirs = resolve_patient_dirs(data_root, args)
    if len(patient_dirs) == 0:
        raise ValueError(f"No patient directories found under {data_root}")

    print("=" * 80)
    print("Compare original K-means vs adaptive KMeans++ TLCRH")
    print("=" * 80)
    print(f"Data root          : {data_root}")
    print(f"Output directory   : {outdir}")
    print(f"Sequence           : {args.sequence}")
    print(f"Number of patients : {len(patient_dirs)}")
    print(f"Adaptive K range   : {args.k_min} - {args.k_max}")
    print(f"Baseline fixed K   : {args.baseline_k}")
    print(f"Patch radius       : {args.radius}")
    print("=" * 80)

    extractor = build_extractor_2d(groups=DEFAULT_GROUPS_2D, bin_width=args.bin_width)

    rows = []
    for idx, (pid, pdir) in enumerate(patient_dirs, start=1):
        print(f"[{idx}/{len(patient_dirs)}] Processing patient {pid}: {pdir}")
        row = process_one_patient(
            patient_dir=pdir,
            patient_id=pid,
            args=args,
            extractor=extractor,
        )
        rows.append(row)
        print(f"    status={row['status']}, "
              f"adaptive_K={row.get('adaptive_best_k')}, "
              f"adaptive_TLCRH={row.get('adaptive_TLCRH')}, "
              f"original_TLCRH={row.get('original_kmeans_TLCRH')}")

        if args.partial_every > 0 and idx % args.partial_every == 0:
            partial_df = make_result_dataframe(rows)
            partial_df.to_csv(outdir / "method_comparison_partial.csv", index=False)

    df = make_result_dataframe(rows)
    df.to_csv(outdir / "method_comparison_patient_level.csv", index=False)

    method_summary, paired_summary = summarize_methods(df, outdir=outdir)
    plot_summary_figures(df, outdir=outdir)

    # Save args
    with open(outdir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    print("\nCompleted.")
    print(f"Patient-level results : {outdir / 'method_comparison_patient_level.csv'}")
    print(f"Method summary        : {outdir / 'method_comparison_summary.csv'}")
    print(f"Paired summary        : {outdir / 'paired_method_comparison_summary.csv'}")
    print(f"Figures               : {outdir / 'figures'}")
    print("\nMethod summary:")
    print(method_summary.to_string(index=False))
    print("\nPaired comparison summary:")
    print(paired_summary.to_string(index=False))


if __name__ == "__main__":
    main()
