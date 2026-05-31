"""Layer-wise linear probing with leave-one-out (LOO) cross-validation."""
from __future__ import annotations

import os
import sys
from typing import Dict, List, Tuple

# Set BLAS thread limits BEFORE numpy/scipy import them — env vars must be
# present at BLAS initialisation time, not after.
_N_THREADS = str(min(int(os.environ.get("OMP_NUM_THREADS", "8")), 4))
os.environ["OMP_NUM_THREADS"]      = _N_THREADS
os.environ["OPENBLAS_NUM_THREADS"] = _N_THREADS
os.environ["MKL_NUM_THREADS"]      = _N_THREADS
os.environ["NUMEXPR_NUM_THREADS"]  = _N_THREADS
os.environ["BLAS_NUM_THREADS"]     = _N_THREADS

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
threadpool_limits(int(_N_THREADS))

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

CACHE_ROOT = os.path.join(os.path.dirname(__file__), "..", "cache")


def load_hidden_states(
    model_key: str,
    fmt: str,
    pooling: str = "last_token",
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    cache_dir = os.path.join(CACHE_ROOT, model_key, fmt)
    if not os.path.exists(cache_dir):
        raise FileNotFoundError(f"Cache dir not found: {cache_dir}")

    files = sorted(f for f in os.listdir(cache_dir) if f.endswith("_hidden.pt"))
    if not files:
        raise FileNotFoundError(f"No cached .pt files in {cache_dir}")

    all_features = []
    all_labels = []
    all_ids = []

    for fname in files:
        data = torch.load(os.path.join(cache_dir, fname), map_location="cpu",
                          weights_only=False)
        meta = data["_meta"]
        label = 1 if meta["label"].lower() == "supported" else 0
        n_layers = meta["n_layers"]

        layer_vecs = []
        for li in range(n_layers):
            if li not in data:
                raise KeyError(f"Layer {li} missing in {fname}")
            vec = data[li][pooling].float().numpy()
            layer_vecs.append(vec)

        all_features.append(np.stack(layer_vecs, axis=0))
        all_labels.append(label)
        all_ids.append(meta["claim_id"])

    features = np.stack(all_features, axis=0)
    labels = np.array(all_labels, dtype=int)
    return features, labels, all_ids


def loo_probe(
    features: np.ndarray,
    labels: np.ndarray,
) -> Tuple[float, float, float, np.ndarray]:
    n = len(labels)
    if n < 2:
        return 0.5, 0.5, 0.0, np.full(n, 0.5)

    pred_probs = np.zeros(n, dtype=float)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        if labels[mask].sum() == 0 or (~labels[mask].astype(bool)).sum() == 0:
            pred_probs[i] = 0.5
            continue
        scaler = StandardScaler()
        X_train = scaler.fit_transform(features[mask])
        X_test = scaler.transform(features[i : i + 1])
        clf = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs")
        clf.fit(X_train, labels[mask])
        pred_probs[i] = clf.predict_proba(X_test)[:, 1][0]

    if len(np.unique(labels)) < 2:
        return 0.5, 0.5, 0.0, pred_probs

    auroc_raw = float(roc_auc_score(labels, pred_probs))
    auroc_corrected = max(auroc_raw, 1.0 - auroc_raw)
    preds_binary = (pred_probs > 0.5).astype(int)
    if auroc_raw < 0.5:
        preds_binary = 1 - preds_binary
    f1 = float(f1_score(labels, preds_binary, average="macro", zero_division=0))
    accuracy = float((preds_binary == labels).mean())
    return auroc_raw, auroc_corrected, f1, accuracy, pred_probs


def _mean_confidence(pred_probs: np.ndarray) -> float:
    return float(np.mean(np.abs(pred_probs - 0.5)) * 2)


def probe_all_layers(
    features: np.ndarray,
    labels: np.ndarray,
    verbose: bool = False,
) -> List[Dict]:
    n, n_layers, hidden_dim = features.shape
    results = []
    for li in range(n_layers):
        f_layer = features[:, li, :]
        auroc_raw, auroc_corr, f1, accuracy, pred_probs = loo_probe(f_layer, labels)
        confidence = _mean_confidence(pred_probs)
        if verbose:
            print(f"  layer {li:3d}: AUROC_raw={auroc_raw:.3f}  "
                  f"AUROC_corr={auroc_corr:.3f}  F1={f1:.3f}  "
                  f"Acc={accuracy:.3f}  conf={confidence:.3f}")
        results.append({
            "layer":            li,
            "auroc_raw":        round(auroc_raw, 4),
            "auroc_corrected":  round(auroc_corr, 4),
            "f1_macro":         round(f1, 4),
            "accuracy":         round(accuracy, 4),
            "mean_confidence":  round(confidence, 4),
        })
    return results


def probe_all_layers_gpu(
    features: np.ndarray,
    labels: np.ndarray,
    device: "torch.device",
    n_iter: int = 300,
    lr: float = 0.01,
) -> List[Dict]:
    """GPU-accelerated LOO probe: all layers in parallel per fold via batched bmm."""
    import torch.nn.functional as F

    n, n_layers, d = features.shape
    X = torch.tensor(features, dtype=torch.float32, device=device)
    y = torch.tensor(labels, dtype=torch.float32, device=device)

    all_probs = torch.zeros(n_layers, n, device=device)

    for i in range(n):
        mask = torch.ones(n, dtype=torch.bool, device=device)
        mask[i] = False

        X_tr = X[mask].permute(1, 0, 2)
        y_tr = y[mask]
        X_te = X[i]

        if y_tr.sum() == 0 or (y_tr == 0).all():
            all_probs[:, i] = 0.5
            continue

        # Near-zero-variance features are zeroed rather than divided — prevents Adam divergence.
        mean = X_tr.mean(1, keepdim=True)
        std = X_tr.std(1, keepdim=True)
        has_var = std > 1e-6
        X_tr_s = torch.where(has_var,
                             (X_tr - mean) / std.clamp(min=1e-6),
                             torch.zeros_like(X_tr))
        X_te_s = torch.where(has_var.squeeze(1),
                             (X_te - mean.squeeze(1)) / std.squeeze(1).clamp(min=1e-6),
                             torch.zeros_like(X_te))

        w = torch.zeros(n_layers, d, 1, device=device, requires_grad=True)
        b = torch.zeros(n_layers, 1, device=device, requires_grad=True)
        opt = torch.optim.Adam([w, b], lr=lr)
        y_exp = y_tr.unsqueeze(0).expand(n_layers, -1)

        for _ in range(n_iter):
            opt.zero_grad()
            logits = torch.bmm(X_tr_s, w).squeeze(2) + b
            loss = F.binary_cross_entropy_with_logits(logits, y_exp)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([w, b], max_norm=1.0)
            opt.step()

        with torch.no_grad():
            test_logits = (X_te_s * w.squeeze(2)).sum(1) + b.squeeze(1)
            probs = torch.sigmoid(test_logits)
            # Replace any NaN (diverged folds) with 0.5
            probs = torch.where(torch.isnan(probs), torch.full_like(probs, 0.5), probs)
            all_probs[:, i] = probs

    y_np = labels
    results = []
    for li in range(n_layers):
        pp = all_probs[li].cpu().numpy()
        auroc_raw = float(roc_auc_score(y_np, pp))
        auroc_corrected = max(auroc_raw, 1.0 - auroc_raw)
        preds_binary = (pp > 0.5).astype(int)
        if auroc_raw < 0.5:
            preds_binary = 1 - preds_binary
        f1 = float(f1_score(y_np, preds_binary, average="macro", zero_division=0))
        accuracy = float((preds_binary == y_np).mean())
        confidence = _mean_confidence(pp)
        results.append({
            "layer":            li,
            "auroc_raw":        round(auroc_raw, 4),
            "auroc_corrected":  round(auroc_corrected, 4),
            "f1_macro":         round(f1, 4),
            "accuracy":         round(accuracy, 4),
            "mean_confidence":  round(confidence, 4),
        })
    return results


def region_aggregate(
    layer_results: List[Dict],
    n_layers: int,
) -> Dict:
    """Compute mean corrected AUROC for shallow / mid / deep thirds."""
    third = n_layers // 3
    regions = {
        "shallow": list(range(0, third)),
        "mid": list(range(third, 2 * third)),
        "deep": list(range(2 * third, n_layers)),
    }
    out = {}
    for name, idxs in regions.items():
        vals = [layer_results[i]["auroc_corrected"] for i in idxs if i < len(layer_results)]
        out[name] = round(float(np.mean(vals)), 4) if vals else 0.0
    best = max(layer_results, key=lambda r: r["auroc_corrected"])
    out["best_layer"] = best["layer"]
    out["best_auroc_corrected"] = best["auroc_corrected"]
    out["best_accuracy"] = best["accuracy"]
    out["best_f1_macro"] = best["f1_macro"]
    return out
