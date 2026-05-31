"""Phase 4 — Cross-format representation similarity (table ↔ each chart type)."""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from data.loader import SCITAB_CHART_TYPES
from alignment.cosine import compute_per_layer_cosine
from alignment.agreement import load_predicted_labels, split_agree_disagree, compute_agreement_stats

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "alignment")
CACHE_ROOT  = os.path.join(os.path.dirname(__file__), "..", "cache")

ALL_MODELS      = ["qwen7b", "qwen32b", "internvl8b"]
POOLING_METHODS = ["last_token", "mean_pool"]
FORMAT_PAIRS    = [("table", ct) for ct in SCITAB_CHART_TYPES]


def _available_pairs(model_key: str) -> list:
    model_cache = os.path.join(CACHE_ROOT, model_key)
    if not os.path.exists(model_cache):
        return []
    avail = {
        fmt for fmt in os.listdir(model_cache)
        if os.path.isdir(os.path.join(model_cache, fmt))
        and any(f.endswith("_hidden.pt")
                for f in os.listdir(os.path.join(model_cache, fmt)))
    }
    return [(a, b) for a, b in FORMAT_PAIRS if a in avail and b in avail]


def run_alignment_for_model(model_key: str):
    print(f"\n{'='*60}")
    print(f"Phase 4: Cross-Format Alignment — {model_key}")

    pairs = _available_pairs(model_key)
    if not pairs:
        print(f"  No compatible cached format pairs for {model_key}.")
        return None
    print(f"  pairs = {pairs}")

    model_results = {}
    for fmt_a, fmt_b in pairs:
        pair_key = f"{fmt_a}_vs_{fmt_b}"
        model_results[pair_key] = {}

        for pooling in POOLING_METHODS:
            print(f"  [{pair_key}] [{pooling}]")
            common_ids, cosines = compute_per_layer_cosine(model_key, fmt_a, fmt_b, pooling)
            if len(common_ids) == 0:
                print(f"    No common claims between {fmt_a} and {fmt_b}")
                continue

            n_common, n_layers = cosines.shape
            print(f"    n_common={n_common}, n_layers={n_layers}")

            preds_a = load_predicted_labels(model_key, fmt_a)
            preds_b = load_predicted_labels(model_key, fmt_b)
            agree_idx, disagree_idx = split_agree_disagree(common_ids, preds_a, preds_b)
            print(f"    agree={len(agree_idx)} disagree={len(disagree_idx)}")

            stats = compute_agreement_stats(cosines, agree_idx, disagree_idx)
            mean_cos_per_layer = np.nanmean(cosines, axis=0).tolist()

            model_results[pair_key][pooling] = {
                "n_common":             n_common,
                "n_layers":             n_layers,
                "n_agree":              len(agree_idx),
                "n_disagree":           len(disagree_idx),
                "mean_cosine_per_layer": [round(x, 4) if np.isfinite(x) else None
                                          for x in mean_cos_per_layer],
                "layer_stats": stats,
            }

            mid = n_layers // 2
            for li in [0, mid, n_layers - 1]:
                s  = stats[li]
                mc = f"{s['mean_cosine_all']:.3f}" if s["mean_cosine_all"] is not None else "null"
                print(f"    layer {li:3d}: mean_cos={mc} "
                      f"agree={s['mean_cosine_agree']} "
                      f"disagree={s['mean_cosine_disagree']} "
                      f"gap={s['gap']} d={s['cohens_d']}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f"{model_key}_alignment.json")
    with open(out_path, "w") as f:
        json.dump({"model_key": model_key, "pairs": model_results}, f, indent=2)
    print(f"\n  Saved: {out_path}")

    return {"model_key": model_key, "pairs": model_results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen7b",
                        choices=ALL_MODELS + ["all"])
    args = parser.parse_args()

    models = ALL_MODELS if args.model == "all" else [args.model]
    for mk in models:
        run_alignment_for_model(mk)


if __name__ == "__main__":
    main()
