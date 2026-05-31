"""Agreement split and per-layer cosine similarity statistics for agree/disagree groups."""
from __future__ import annotations

import json
import os
import sys
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def load_predicted_labels(model_key: str, fmt: str) -> Dict[str, str]:
    baselines_dir = os.path.join(RESULTS_DIR, "baselines")
    fname = os.path.join(baselines_dir, f"{model_key}_baselines.json")
    if not os.path.exists(fname):
        return {}
    with open(fname) as f:
        data = json.load(f)
    preds = {}
    for entry in data:
        if entry["format"] != fmt:
            continue
        for inst in entry.get("per_instance", []):
            preds[inst["claim_id"]] = inst["predicted_label"]
    return preds


def split_agree_disagree(
    claim_ids: List[str],
    preds_a: Dict[str, str],
    preds_b: Dict[str, str],
) -> Tuple[List[int], List[int]]:
    agree, disagree = [], []
    for i, cid in enumerate(claim_ids):
        pa = preds_a.get(cid, "").lower()
        pb = preds_b.get(cid, "").lower()
        if pa and pb:
            if pa == pb:
                agree.append(i)
            else:
                disagree.append(i)
    return agree, disagree


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    pooled_std = np.sqrt(((na - 1) * a.std(ddof=1) ** 2 + (nb - 1) * b.std(ddof=1) ** 2)
                         / (na + nb - 2))
    if pooled_std < 1e-12:
        return float("nan")
    return float((a.mean() - b.mean()) / pooled_std)


def mann_whitney_p(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import mannwhitneyu
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return float("nan")
    try:
        _, p = mannwhitneyu(a, b, alternative="two-sided")
        return float(p)
    except Exception:
        return float("nan")


def auroc_cosine_separator(cosines: np.ndarray, agree_indices: List[int],
                            disagree_indices: List[int]) -> float:
    from sklearn.metrics import roc_auc_score
    labels = np.zeros(len(cosines), dtype=int)
    labels[agree_indices] = 1
    valid = [i for i in agree_indices + disagree_indices if np.isfinite(cosines[i])]
    if len(valid) < 2 or len(np.unique(labels[valid])) < 2:
        return float("nan")
    try:
        return float(roc_auc_score(labels[valid], cosines[valid]))
    except Exception:
        return float("nan")


def compute_agreement_stats(
    cosines: np.ndarray,
    agree_indices: List[int],
    disagree_indices: List[int],
) -> List[Dict]:
    n_claims, n_layers = cosines.shape

    def _r(x, n=4):
        return round(x, n) if np.isfinite(x) else None

    results = []
    for li in range(n_layers):
        layer_cos = cosines[:, li]
        ag  = layer_cos[agree_indices]    if agree_indices    else np.array([])
        dis = layer_cos[disagree_indices] if disagree_indices else np.array([])
        mean_all = float(np.nanmean(layer_cos))
        mean_ag  = float(np.nanmean(ag))  if len(ag)  else float("nan")
        mean_dis = float(np.nanmean(dis)) if len(dis) else float("nan")
        gap = (mean_ag - mean_dis) if not (np.isnan(mean_ag) or np.isnan(mean_dis)) else float("nan")
        d   = cohens_d(ag, dis) if len(ag) >= 2 and len(dis) >= 2 else float("nan")
        p   = mann_whitney_p(ag, dis)
        auc = auroc_cosine_separator(layer_cos, agree_indices, disagree_indices)
        results.append({
            "layer":                 li,
            "mean_cosine_all":       _r(mean_all),
            "mean_cosine_agree":     _r(mean_ag),
            "mean_cosine_disagree":  _r(mean_dis),
            "gap":                   _r(gap),
            "cohens_d":              _r(d),
            "mann_whitney_p":        _r(p, 6),
            "auroc_cosine":          _r(auc),
            "n_agree":               len(agree_indices),
            "n_disagree":            len(disagree_indices),
        })
    return results
