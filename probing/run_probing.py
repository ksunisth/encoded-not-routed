"""Phase 3 — Layer-wise linear probing across all models, formats, and pooling methods."""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from data.loader import SCITAB_CHART_TYPES
from probing.probe import load_hidden_states, probe_all_layers, probe_all_layers_gpu, region_aggregate
from probing.control import run_control, run_control_gpu, compute_selectivity

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "probing")
CACHE_ROOT  = os.path.join(os.path.dirname(__file__), "..", "cache")

ALL_FORMATS  = ["table"] + SCITAB_CHART_TYPES
POOLINGS     = ["last_token", "mean_pool"]
ALL_MODELS   = ["qwen7b", "qwen32b", "internvl8b"]


def _available_formats(model_key: str) -> list:
    model_cache = os.path.join(CACHE_ROOT, model_key)
    if not os.path.exists(model_cache):
        return []
    return [
        fmt for fmt in ALL_FORMATS
        if os.path.isdir(os.path.join(model_cache, fmt))
        and any(f.endswith("_hidden.pt") for f in os.listdir(os.path.join(model_cache, fmt)))
    ]


def run_probing_for_model(model_key: str, device=None):
    print(f"\n{'='*60}")
    print(f"Phase 3: Linear Probing — {model_key}")

    formats = _available_formats(model_key)
    if not formats:
        print(f"  No cached data for {model_key}. Run extraction/extract.py first.")
        return None
    print(f"  formats = {formats}")

    out_path = os.path.join(RESULTS_DIR, f"{model_key}_probing.json")
    if os.path.exists(out_path):
        with open(out_path) as f:
            existing = json.load(f)
        model_results = existing.get("formats", {})
        print(f"  Resuming — already done: {sorted(model_results.keys())}")
    else:
        model_results = {}

    for fmt in formats:
        if fmt not in model_results:
            model_results[fmt] = {}
        for pooling in POOLINGS:
            if pooling in model_results.get(fmt, {}):
                print(f"  [{fmt}] [{pooling}]  SKIP (already computed)")
                continue
            print(f"  [{fmt}] [{pooling}]")
            try:
                features, labels, claim_ids = load_hidden_states(model_key, fmt, pooling)
            except (FileNotFoundError, KeyError) as e:
                print(f"    SKIP: {e}")
                continue

            n, n_layers, hidden_dim = features.shape
            print(f"    n={n}, n_layers={n_layers}, hidden_dim={hidden_dim}")
            print(f"    label dist: Supported={labels.sum()} Refuted={(1-labels).sum()}")

            if device is not None:
                layer_results = probe_all_layers_gpu(features, labels, device)
            else:
                layer_results = probe_all_layers(features, labels, verbose=False)

            below_chance = [r["layer"] for r in layer_results if r["auroc_raw"] < 0.5]
            if below_chance:
                print(f"    NOTE: {len(below_chance)} layers with raw AUROC < 0.5 "
                      f"(direction-corrected)")

            print(f"    Running control task (10 shuffles) …")
            if device is not None:
                ctrl = run_control_gpu(features, labels, device, n_shuffles=10)
            else:
                ctrl = run_control(features, labels, n_shuffles=10)
            selectivity = compute_selectivity(layer_results, ctrl)
            regions     = region_aggregate(layer_results, n_layers)

            model_results[fmt][pooling] = {
                "n_claims":   n,
                "n_layers":   n_layers,
                "hidden_dim": hidden_dim,
                "layer_results": layer_results,
                "control": {
                    "n_shuffles": ctrl["n_shuffles"],
                    "mean_auroc_corrected_per_layer": ctrl["mean_auroc_corrected_per_layer"],
                    "std_auroc_corrected_per_layer":  ctrl["std_auroc_corrected_per_layer"],
                },
                "selectivity_per_layer": selectivity,
                "region_aggregates": regions,
            }
            print(f"    best_layer={regions['best_layer']} "
                  f"AUROC_corr={regions['best_auroc_corrected']:.3f} | "
                  f"shallow={regions['shallow']:.3f} "
                  f"mid={regions['mid']:.3f} "
                  f"deep={regions['deep']:.3f}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"model_key": model_key, "formats": model_results}, f, indent=2)
    print(f"\n  Saved: {out_path}")

    return {"model_key": model_key, "formats": model_results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen7b",
                        choices=ALL_MODELS + ["all"])
    parser.add_argument("--gpu", type=int, default=-1,
                        help="GPU id to use (-1 = CPU only)")
    args = parser.parse_args()

    import torch
    if args.gpu >= 0 and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
        print(f"Using GPU {args.gpu}: {torch.cuda.get_device_name(device)}")
    else:
        device = None
        print("Using CPU")

    models = ALL_MODELS if args.model == "all" else [args.model]
    for mk in models:
        run_probing_for_model(mk, device=device)


if __name__ == "__main__":
    main()
