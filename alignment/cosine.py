"""Per-layer cosine similarity between hidden states across two format conditions."""
from __future__ import annotations

import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

CACHE_ROOT = os.path.join(os.path.dirname(__file__), "..", "cache")


def load_layer_vectors(
    model_key: str,
    fmt: str,
    pooling: str = "last_token",
) -> Dict[str, np.ndarray]:
    cache_dir = os.path.join(CACHE_ROOT, model_key, fmt)
    if not os.path.exists(cache_dir):
        return {}
    result = {}
    for fname in sorted(os.listdir(cache_dir)):
        if not fname.endswith("_hidden.pt"):
            continue
        data = torch.load(os.path.join(cache_dir, fname), map_location="cpu",
                          weights_only=False)
        meta = data["_meta"]
        cid = meta["claim_id"]
        n_layers = meta["n_layers"]
        vecs = []
        ok = True
        for li in range(n_layers):
            if li not in data:
                ok = False
                break
            vecs.append(data[li][pooling].float().numpy())
        if ok:
            result[cid] = np.stack(vecs, axis=0)   # (n_layers, hidden_dim)
    return result


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if not (np.isfinite(na) and np.isfinite(nb)):
        return float("nan")
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def compute_per_layer_cosine(
    model_key: str,
    fmt_a: str,
    fmt_b: str,
    pooling: str = "last_token",
) -> Tuple[List[str], np.ndarray]:
    vecs_a = load_layer_vectors(model_key, fmt_a, pooling)
    vecs_b = load_layer_vectors(model_key, fmt_b, pooling)
    common = sorted(set(vecs_a) & set(vecs_b))
    if not common:
        return [], np.array([])
    n_layers = vecs_a[common[0]].shape[0]
    cosines = np.zeros((len(common), n_layers), dtype=float)
    for i, cid in enumerate(common):
        for li in range(n_layers):
            cosines[i, li] = cosine_sim(vecs_a[cid][li], vecs_b[cid][li])
    return common, cosines


def load_labels(model_key: str, fmt: str) -> Dict[str, str]:
    cache_dir = os.path.join(CACHE_ROOT, model_key, fmt)
    if not os.path.exists(cache_dir):
        return {}
    labels = {}
    for fname in sorted(os.listdir(cache_dir)):
        if not fname.endswith("_hidden.pt"):
            continue
        data = torch.load(os.path.join(cache_dir, fname), map_location="cpu",
                          weights_only=False)
        meta = data["_meta"]
        labels[meta["claim_id"]] = meta["label"]
    return labels
