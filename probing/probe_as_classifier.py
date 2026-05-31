"""Probe-as-Classifier: compare model accuracy vs. LOO probe accuracy at best layer."""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

CACHE_ROOT    = os.path.join(os.path.dirname(__file__), "..", "cache")
RESULTS_DIR   = os.path.join(os.path.dirname(__file__), "..", "results", "probing")
BASELINES_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "baselines")

ALL_MODELS = ["qwen7b", "qwen32b", "internvl8b"]
SCITAB_FORMATS = ["table", "basic_chart", "chart_symbol", "line_chart", "swapped_chart"]
POOLINGS = ["last_token", "mean_pool"]


def loo_classifier(features: np.ndarray, labels: np.ndarray):
    from sklearn.metrics import roc_auc_score
    n = len(labels)
    pred_probs = np.zeros(n)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        if labels[mask].sum() == 0 or (~labels[mask].astype(bool)).sum() == 0:
            pred_probs[i] = 0.5
            continue
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(features[mask])
        X_te = scaler.transform(features[i:i+1])
        clf = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs")
        clf.fit(X_tr, labels[mask])
        pred_probs[i] = clf.predict_proba(X_te)[:, 1][0]

    auroc_raw = float(roc_auc_score(labels, pred_probs))
    if auroc_raw < 0.5:
        pred_probs = 1.0 - pred_probs
    pred_labels = (pred_probs > 0.5).astype(int)
    return float(accuracy_score(labels, pred_labels)), pred_labels


def load_hidden_states_at_layer(model_key: str, fmt: str, pooling: str, layer: int):
    import torch
    cache_dir = os.path.join(CACHE_ROOT, model_key, fmt)
    if not os.path.exists(cache_dir):
        return None, None, None
    features, labels, claim_ids = [], [], []
    for fname in sorted(f for f in os.listdir(cache_dir) if f.endswith("_hidden.pt")):
        data = torch.load(os.path.join(cache_dir, fname), map_location="cpu",
                          weights_only=False)
        meta = data["_meta"]
        if layer not in data:
            continue
        vec = data[layer][pooling].float().numpy()
        if not np.all(np.isfinite(vec)):
            continue
        labels.append(1 if meta["label"].lower() == "supported" else 0)
        features.append(vec)
        claim_ids.append(meta["claim_id"])
    if not features:
        return None, None, None
    return np.stack(features), np.array(labels), claim_ids


def get_best_layer(model_key: str, fmt: str, pooling: str):
    path = os.path.join(RESULTS_DIR, f"{model_key}_probing.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        d = json.load(f)
    fmt_data = d.get("formats", {}).get(fmt, {}).get(pooling)
    if not fmt_data:
        return None
    return max(fmt_data["layer_results"], key=lambda r: r["auroc_corrected"])["layer"]


def get_baseline_accuracy(model_key: str, fmt: str):
    path = os.path.join(BASELINES_DIR, f"{model_key}_baselines.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        bl = json.load(f)
    for entry in bl:
        if entry["format"] == fmt and entry["dataset"] == "scitab":
            return entry["accuracy"]
    return None


def run_probe_classifier(model_key: str):
    print(f"\n{'='*60}")
    print(f"Probe-as-Classifier — {model_key}")
    rows = []
    for fmt in SCITAB_FORMATS:
        model_acc = get_baseline_accuracy(model_key, fmt)
        if model_acc is None:
            print(f"  {fmt}: no baseline — skip")
            continue
        row = {"model": model_key, "format": fmt, "model_acc": round(model_acc, 4)}

        for pooling in POOLINGS:
            best_layer = get_best_layer(model_key, fmt, pooling)
            if best_layer is None:
                row[f"{pooling}_best_layer"] = None
                row[f"{pooling}_acc"] = None
                continue
            features, labels, _ = load_hidden_states_at_layer(
                model_key, fmt, pooling, best_layer)
            if features is None:
                row[f"{pooling}_best_layer"] = best_layer
                row[f"{pooling}_acc"] = None
                continue
            acc, _ = loo_classifier(features, labels)
            row[f"{pooling}_best_layer"] = best_layer
            row[f"{pooling}_acc"] = round(acc, 4)
            delta = acc - model_acc
            sign = "+" if delta >= 0 else ""
            print(f"  {fmt:20s} {pooling:12s} layer={best_layer:3d} "
                  f"probe_acc={acc:.3f}  model_acc={model_acc:.3f}  Δ={sign}{delta:.3f}")
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=-1)
    args = parser.parse_args()

    all_rows = []
    for mk in ALL_MODELS:
        all_rows.extend(run_probe_classifier(mk))

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "probe_as_classifier.json")
    with open(out_path, "w") as f:
        json.dump(all_rows, f, indent=2)
    print(f"\nSaved: {out_path}")

    print("\n=== SUMMARY: mean_pool probe advantage (Δ = probe_mp − model) ===")
    print(f"{'model':12s} {'format':22s} {'model':>7s} {'lt_acc':>7s} {'mp_acc':>7s} {'Δ':>7s}")
    print("-" * 65)
    for r in all_rows:
        mp = r.get("mean_pool_acc")
        lt = r.get("last_token_acc")
        d  = (mp - r["model_acc"]) if mp is not None else float("nan")
        flag = " ★" if mp and mp > r["model_acc"] else ""
        print(f"{r['model']:12s} {r['format']:22s} "
              f"{r['model_acc']:7.3f} "
              f"{lt if lt else 0:7.3f} "
              f"{mp if mp else 0:7.3f} "
              f"{d:+7.3f}{flag}")


if __name__ == "__main__":
    main()
