"""Control task: probe with shuffled labels to compute selectivity."""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from probing.probe import loo_probe, probe_all_layers_gpu


def run_control(
    features: np.ndarray,
    labels: np.ndarray,
    n_shuffles: int = 10,
    seed: int = 42,
) -> Dict:
    rng = np.random.RandomState(seed)
    n, n_layers, hidden_dim = features.shape
    shuffle_results = []

    for s in range(n_shuffles):
        perm = rng.permutation(n)
        shuffled_labels = labels[perm]
        layer_aucs = []
        for li in range(n_layers):
            f_layer = features[:, li, :]
            _, auroc_corr, _, _, _ = loo_probe(f_layer, shuffled_labels)
            layer_aucs.append(round(float(auroc_corr), 4))
        shuffle_results.append(layer_aucs)

    arr = np.array(shuffle_results, dtype=float)
    mean_per_layer = arr.mean(axis=0).tolist()
    std_per_layer = arr.std(axis=0).tolist()

    return {
        "n_shuffles": n_shuffles,
        "mean_auroc_corrected_per_layer": [round(x, 4) for x in mean_per_layer],
        "std_auroc_corrected_per_layer": [round(x, 4) for x in std_per_layer],
        "all_shuffles": shuffle_results,
    }


def run_control_gpu(
    features: np.ndarray,
    labels: np.ndarray,
    device: "torch.device",
    n_shuffles: int = 10,
    seed: int = 42,
    n_iter: int = 300,
) -> Dict:
    """GPU-accelerated variant using probe_all_layers_gpu."""
    import numpy as np
    rng = np.random.RandomState(seed)
    n = len(labels)
    shuffle_results = []

    for s in range(n_shuffles):
        perm = rng.permutation(n)
        shuffled_labels = labels[perm]
        layer_results = probe_all_layers_gpu(features, shuffled_labels, device, n_iter=n_iter)
        layer_aucs = [round(r["auroc_corrected"], 4) for r in layer_results]
        shuffle_results.append(layer_aucs)

    arr = np.array(shuffle_results, dtype=float)
    mean_per_layer = arr.mean(axis=0).tolist()
    std_per_layer = arr.std(axis=0).tolist()

    return {
        "n_shuffles": n_shuffles,
        "mean_auroc_corrected_per_layer": [round(x, 4) for x in mean_per_layer],
        "std_auroc_corrected_per_layer": [round(x, 4) for x in std_per_layer],
        "all_shuffles": shuffle_results,
    }


def compute_selectivity(
    real_layer_results: List[Dict],
    control_result: Dict,
) -> List[float]:
    mean_shuffled = control_result["mean_auroc_corrected_per_layer"]
    selectivity = []
    for li, r in enumerate(real_layer_results):
        sel = r["auroc_corrected"] - mean_shuffled[li]
        selectivity.append(round(float(sel), 4))
    return selectivity
