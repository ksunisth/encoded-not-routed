"""Claim-only probe control: hidden states from claim text alone, no image or table."""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.loader import load_scitab_charts
from extraction.hooks import HiddenStateStore, attach_hooks

CACHE_ROOT   = os.path.join(os.path.dirname(__file__), "..", "cache")
RESULTS_DIR  = os.path.join(os.path.dirname(__file__), "..", "results", "probing")
FORMAT_KEY   = "claim_only"

MODEL_IDS = {
    "qwen7b":     "Qwen/Qwen2.5-VL-7B-Instruct",
    "qwen32b":    "Qwen/Qwen2.5-VL-32B-Instruct",
    "internvl8b": "OpenGVLab/InternVL3-8B",
}
ALL_MODELS = list(MODEL_IDS)

SYSTEM_PROMPT = "You are an expert in claim verification against scientific papers."


def _claim_only_instruction(claim: str) -> str:
    return (
        f"Predict the label for this claim: '{claim}'; "
        "the label can be Supported or Refuted. "
        "Think step by step before answering. "
        "Format your final answer as: <ans> YOUR ANSWER </ans>"
    )


def _cache_path(model_key: str, claim_id: str) -> str:
    safe_id = claim_id.replace("/", "_")
    return os.path.join(CACHE_ROOT, model_key, FORMAT_KEY,
                        f"claim_{safe_id}_hidden.pt")


def _save_cache(store: HiddenStateStore, path: str, item: dict,
                n_layers: int, input_len: int, batch_idx: int = 0):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data: dict = {}
    hidden_dim = None
    for li, tensors in store.states.items():
        lt = tensors["last_token"]
        mp = tensors["mean_pool"]
        lt_item = (lt[batch_idx] if lt.dim() == 2 else lt).clone()
        mp_item = (mp[batch_idx] if mp.dim() == 2 else mp).clone()
        data[li] = {"last_token": lt_item, "mean_pool": mp_item}
        if hidden_dim is None:
            hidden_dim = lt_item.shape[0]
    data["_meta"] = {
        "claim_id":              item["claim_id"],
        "format":                FORMAT_KEY,
        "dataset":               item["dataset"],
        "label":                 item["label"],
        "n_layers":              n_layers,
        "hidden_dim":            int(hidden_dim),
        "input_len":             input_len,
        "image_token_positions": None,
    }
    torch.save(data, path)


# ── Extraction: Qwen (batched) ────────────────────────────────────────────────

def extract_qwen(model_key: str, samples: list, batch_size: int = 4):
    from models.qwen_vl import QwenVLModel
    from tqdm import tqdm

    print(f"  Loading {MODEL_IDS[model_key]} …")
    model = QwenVLModel(MODEL_IDS[model_key])
    processor = model.processor
    hf_model  = model.model
    layers    = model.transformer_layers
    n_layers  = len(layers)
    store     = HiddenStateStore()

    todo = [s for s in samples
            if not os.path.exists(_cache_path(model_key, s["claim_id"]))]
    if not todo:
        print(f"  All {len(samples)} claims already cached.")
        return n_layers

    print(f"  {len(todo)} claims to extract (batch_size={batch_size})")
    pbar = tqdm(total=len(todo), desc=f"{model_key}/claim_only", ncols=80)

    for start in range(0, len(todo), batch_size):
        batch = todo[start:start + batch_size]
        all_messages = [
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": _claim_only_instruction(item["claim"])},
            ]
            for item in batch
        ]
        all_texts = [
            processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in all_messages
        ]
        inputs = processor(
            text=all_texts, images=None, padding=True, return_tensors="pt",
        ).to(hf_model.device)

        with torch.no_grad():
            with attach_hooks(layers, store, inputs.attention_mask):
                hf_model(**inputs)

        real_lens = inputs.attention_mask.sum(dim=1).tolist()
        for i, item in enumerate(batch):
            _save_cache(store, _cache_path(model_key, item["claim_id"]),
                        item, n_layers, int(real_lens[i]), batch_idx=i)

        pbar.update(len(batch))

    pbar.close()
    print(f"  Done — {len(samples)} claims, {n_layers} layers")
    return n_layers


# ── Extraction: InternVL (sequential) ────────────────────────────────────────

def extract_internvl(model_key: str, samples: list):
    from models.internvl import InternVLModel
    from tqdm import tqdm

    print(f"  Loading {MODEL_IDS[model_key]} …")
    model     = InternVLModel(MODEL_IDS[model_key])
    hf_model  = model.model
    tokenizer = model.tokenizer
    layers    = model.transformer_layers
    n_layers  = len(layers)
    store     = HiddenStateStore()

    todo = [s for s in samples
            if not os.path.exists(_cache_path(model_key, s["claim_id"]))]
    if not todo:
        print(f"  All {len(samples)} claims already cached.")
        return n_layers

    print(f"  {len(todo)} claims to extract")
    for item in tqdm(todo, desc=f"{model_key}/claim_only", ncols=80):
        prompt    = _claim_only_instruction(item["claim"])
        input_len = tokenizer(prompt, return_tensors="pt").input_ids.shape[1]
        gen_cfg   = dict(max_new_tokens=1, do_sample=False)

        with torch.no_grad():
            with attach_hooks(layers, store, input_len):
                hf_model.chat(tokenizer, None, prompt, gen_cfg,
                               history=None, return_history=True)

        _save_cache(store, _cache_path(model_key, item["claim_id"]),
                    item, n_layers, input_len)

    print(f"  Done — {len(samples)} claims, {n_layers} layers")
    return n_layers


# ── Probing ───────────────────────────────────────────────────────────────────

def probe_claim_only(model_key: str, device=None) -> dict:
    from probing.probe import load_hidden_states, probe_all_layers_gpu, probe_all_layers, region_aggregate
    from probing.control import run_control_gpu, run_control, compute_selectivity

    print(f"\n  Probing claim_only for {model_key} …")
    features, labels, _ = load_hidden_states(model_key, FORMAT_KEY, "last_token")
    n, n_layers, hidden_dim = features.shape
    print(f"    n={n}, n_layers={n_layers}, hidden_dim={hidden_dim}")
    print(f"    label dist: Supported={labels.sum()}  Refuted={(1-labels).sum()}")

    if device is not None:
        layer_results = probe_all_layers_gpu(features, labels, device)
        ctrl = run_control_gpu(features, labels, device, n_shuffles=10)
    else:
        layer_results = probe_all_layers(features, labels, verbose=False)
        ctrl = run_control(features, labels, n_shuffles=10)

    selectivity = compute_selectivity(layer_results, ctrl)
    regions     = region_aggregate(layer_results, n_layers)

    print(f"    claim_only best AUROC_corr={regions['best_auroc_corrected']:.3f} "
          f"@ layer {regions['best_layer']}")
    return {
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


def print_comparison(model_key: str, claim_only_regions: dict):
    main_path = os.path.join(RESULTS_DIR, f"{model_key}_probing.json")
    if not os.path.exists(main_path):
        print(f"    (no main probing results to compare for {model_key})")
        return
    with open(main_path) as f:
        main = json.load(f)

    print(f"\n  {'Format':<20}  {'best AUROC_corr':>16}  {'best layer':>10}")
    print(f"  {'-'*20}  {'-'*16}  {'-'*10}")
    for fmt, fmt_data in main["formats"].items():
        if "last_token" not in fmt_data:
            continue
        reg = fmt_data["last_token"]["region_aggregates"]
        print(f"  {fmt:<20}  {reg['best_auroc_corrected']:>16.3f}  {reg['best_layer']:>10}")

    co = claim_only_regions
    print(f"  {'claim_only  <<<':<20}  {co['best_auroc_corrected']:>16.3f}  {co['best_layer']:>10}")

    chart_auroc = (main["formats"].get("basic_chart", {})
                   .get("last_token", {})
                   .get("region_aggregates", {})
                   .get("best_auroc_corrected"))
    if chart_auroc is not None:
        gap = chart_auroc - co["best_auroc_corrected"]
        if co["best_auroc_corrected"] >= 0.80:
            verdict = "WARNING: claim-only AUROC >= 0.80 — possible label leakage"
        elif gap >= 0.10:
            verdict = f"OK: claim_only is {gap:.3f} below basic_chart — probe learns from evidence"
        else:
            verdict = f"MARGINAL: gap={gap:.3f} — interpret probing results with caution"
        print(f"\n  VERDICT ({model_key}): {verdict}")


# ── Main ──────────────────────────────────────────────────────────────────────

def run_for_model(model_key: str, samples: list, device=None,
                  batch_size: int = 4, smoke: bool = False):
    if smoke:
        samples = samples[:5]
    print(f"\n{'='*60}")
    print(f"Claim-only control — {model_key}  ({len(samples)} claims)")

    if model_key in ("qwen7b", "qwen32b"):
        extract_qwen(model_key, samples, batch_size=batch_size)
    elif model_key == "internvl8b":
        extract_internvl(model_key, samples)

    result = probe_claim_only(model_key, device=device)
    print_comparison(model_key, result["region_aggregates"])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen7b",
                        choices=ALL_MODELS + ["all"])
    parser.add_argument("--gpu",        type=int, default=-1,
                        help="GPU id (-1 = CPU)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--smoke",      action="store_true",
                        help="Only process 5 claims (quick sanity check)")
    args = parser.parse_args()

    os.environ.setdefault("OMP_NUM_THREADS", "8")
    if "CUDA_VISIBLE_DEVICES" not in os.environ and args.gpu >= 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    if args.gpu >= 0 and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
        print(f"Using GPU {args.gpu}: {torch.cuda.get_device_name(device)}")
    else:
        device = None
        print("Using CPU")

    samples = load_scitab_charts("basic_chart")
    models  = ALL_MODELS if args.model == "all" else [args.model]
    all_results: dict = {}

    for mk in models:
        result = run_for_model(mk, samples, device=device,
                               batch_size=args.batch_size, smoke=args.smoke)
        all_results[mk] = result

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "claim_only_control.json")
    existing: dict = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            existing = json.load(f)
    existing.update(all_results)
    with open(out_path, "w") as f:
        json.dump(existing, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
