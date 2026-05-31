"""Chain-of-Thought ablation: structured chart description prompt vs. baseline."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.loader import load_scitab_charts

RESULTS_DIR   = os.path.join(os.path.dirname(__file__), "..", "results", "cot")
BASELINES_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "baselines")

ALL_MODELS = ["qwen7b", "qwen32b", "internvl8b"]

COT_CONDITIONS = [
    ("scitab", "basic_chart", lambda: load_scitab_charts("basic_chart")),
]

MODEL_DISPLAY = {
    "qwen7b":     "Qwen2.5-VL-7B",
    "qwen32b":    "Qwen2.5-VL-32B",
    "internvl8b": "InternVL3-8B",
}

_MODEL_MAP = {
    "qwen7b":     ("models.qwen_vl",  "QwenVLModel",   "Qwen/Qwen2.5-VL-7B-Instruct"),
    "qwen32b":    ("models.qwen_vl",  "QwenVLModel",   "Qwen/Qwen2.5-VL-32B-Instruct"),
    "internvl8b": ("models.internvl", "InternVLModel", "OpenGVLab/InternVL3-8B"),
}

COT_INSTRUCTION = (
    "Use the provided image to verify the following scientific claim.\n\n"
    "Step 1: Carefully examine the chart. Describe the data you observe — "
    "list specific values, comparisons between groups, and any trends visible. "
    "Be precise and mention exact numbers shown on axes or labels if you can read them.\n\n"
    "Step 2: Based ONLY on what you described in Step 1, determine whether "
    "the claim is Supported or Refuted.\n\n"
    "Claim: '{claim}'\n\n"
    "Think step by step. Format your final answer as: <ans> YOUR ANSWER </ans>"
)

_MODEL_CACHE: dict = {}


def load_model(model_key: str):
    if model_key in _MODEL_CACHE:
        return
    import importlib
    module_path, cls_name, hf_id = _MODEL_MAP[model_key]
    cls = getattr(importlib.import_module(module_path), cls_name)
    _MODEL_CACHE[model_key] = cls(hf_id)


def extract_answer(text: str) -> str:
    for tag in ["<|eot_id|>", "<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>"]:
        text = text.replace(tag, "")
    raw = re.findall(r"<ans>\s*(.*?)\s*</ans>", text, re.DOTALL | re.IGNORECASE)
    for ans in raw:
        a = ans.strip()
        if a.lower() not in {"your answer", "the answer", "", "insert answer here"}:
            return a.capitalize()
    m = re.search(r"\[(Supported|Refuted|Neutral)\]", text, re.IGNORECASE)
    if m:
        return m.group(1).capitalize()
    m = re.search(
        r"\bthe claim (is|appears to be|can be considered to be)?\s*(supported|refuted|neutral)\b",
        text, re.IGNORECASE,
    )
    if m:
        return m.group(2).capitalize()
    m = re.search(r"\b(supported|refuted)\b", text, re.IGNORECASE)
    if m:
        return m.group(1).capitalize()
    return ""


def _macro_f1(per_instance):
    f1s = []
    for label in ["Supported", "Refuted"]:
        tp = sum(1 for i in per_instance if i["true_label"] == label and i["predicted_label"] == label)
        fp = sum(1 for i in per_instance if i["true_label"] != label and i["predicted_label"] == label)
        fn = sum(1 for i in per_instance if i["true_label"] == label and i["predicted_label"] != label)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0)
    return sum(f1s) / len(f1s)


# ── Qwen CoT runner ───────────────────────────────────────────────────────────

def run_cot_qwen(model_key: str, samples: list, dataset: str, fmt: str) -> dict:
    import torch
    from qwen_vl_utils import process_vision_info
    from models.qwen_vl import SYSTEM_PROMPT
    from tqdm import tqdm

    model_obj = _MODEL_CACHE[model_key]
    model     = model_obj.model
    processor = model_obj.processor

    per_instance = []
    pbar = tqdm(total=len(samples), desc=f"CoT {fmt}", ncols=80, leave=False)

    for item in samples:
        instruction = COT_INSTRUCTION.format(claim=item["claim"])
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": [
                {"type": "image", "image": item["image_path"]},
                {"type": "text",  "text": instruction},
            ]},
        ]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text], images=image_inputs, videos=video_inputs,
            padding=True, return_tensors="pt",
        ).to(model.device)

        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=1024,
                do_sample=False, temperature=None, top_p=None,
            )
        gen_ids  = out[:, inputs.input_ids.shape[1]:]
        response = processor.batch_decode(
            gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        pred = extract_answer(response)
        per_instance.append({
            "claim_id":        item["claim_id"],
            "true_label":      item["label"],
            "predicted_label": pred,
            "correct":         pred.lower() == item["label"].lower(),
            "cot_response":    response,
        })
        pbar.update(1)
    pbar.close()

    n_correct = sum(i["correct"] for i in per_instance)
    return {
        "model":        MODEL_DISPLAY[model_key],
        "model_key":    model_key,
        "dataset":      dataset,
        "format":       fmt,
        "prompt_type":  "cot",
        "n_total":      len(per_instance),
        "n_correct":    n_correct,
        "accuracy":     round(n_correct / len(per_instance), 4),
        "macro_f1":     round(_macro_f1(per_instance) * 100, 1),
        "per_instance": per_instance,
    }


# ── InternVL CoT runner ───────────────────────────────────────────────────────

def run_cot_internvl(model_key: str, samples: list, dataset: str, fmt: str) -> dict:
    import torch
    from models.internvl import load_image_pixels
    from tqdm import tqdm

    model_obj = _MODEL_CACHE[model_key]
    model     = model_obj.model
    tokenizer = model_obj.tokenizer

    per_instance = []
    pbar = tqdm(total=len(samples), desc=f"CoT {fmt}", ncols=80, leave=False)

    for item in samples:
        instruction  = COT_INSTRUCTION.format(claim=item["claim"])
        pixel_values = load_image_pixels(item["image_path"]).to(torch.bfloat16)
        device       = next(model.parameters()).device
        pixel_values = pixel_values.to(device)
        prompt       = "<image>\n" + instruction

        gen_cfg  = dict(max_new_tokens=1024, do_sample=False)
        response = model.chat(tokenizer, pixel_values, prompt, gen_cfg)
        if isinstance(response, tuple):
            response = response[0]

        pred = extract_answer(response)
        per_instance.append({
            "claim_id":        item["claim_id"],
            "true_label":      item["label"],
            "predicted_label": pred,
            "correct":         pred.lower() == item["label"].lower(),
            "cot_response":    response,
        })
        pbar.update(1)
    pbar.close()

    n_correct = sum(i["correct"] for i in per_instance)
    return {
        "model":        MODEL_DISPLAY[model_key],
        "model_key":    model_key,
        "dataset":      dataset,
        "format":       fmt,
        "prompt_type":  "cot",
        "n_total":      len(per_instance),
        "n_correct":    n_correct,
        "accuracy":     round(n_correct / len(per_instance), 4),
        "macro_f1":     round(_macro_f1(per_instance) * 100, 1),
        "per_instance": per_instance,
    }

def get_baseline_acc(model_key: str, dataset: str, fmt: str):
    path = os.path.join(BASELINES_DIR, f"{model_key}_baselines.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        bl = json.load(f)
    for entry in bl:
        if entry["format"] == fmt and entry["dataset"] == dataset:
            return entry["accuracy"]
    return None


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen7b", choices=ALL_MODELS + ["all"])
    parser.add_argument("--gpu",   type=int, default=0)
    parser.add_argument("--smoke", action="store_true",
                        help="Run on first 10 samples only")
    args = parser.parse_args()

    import torch
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("OMP_NUM_THREADS", "8")

    models = ALL_MODELS if args.model == "all" else [args.model]
    os.makedirs(RESULTS_DIR, exist_ok=True)
    all_results = []

    for mk in models:
        print(f"\n{'='*60}")
        print(f"Loading {mk}…")
        load_model(mk)

        model_results = []
        for dataset, fmt, loader_fn in COT_CONDITIONS:
            samples = loader_fn()
            if args.smoke:
                samples = samples[:10]
            print(f"\n  {dataset} / {fmt}: {len(samples)} samples")

            if mk in ("qwen7b", "qwen32b"):
                result = run_cot_qwen(mk, samples, dataset, fmt)
            else:
                result = run_cot_internvl(mk, samples, dataset, fmt)

            baseline_acc = get_baseline_acc(mk, dataset, fmt)
            delta = result["accuracy"] - (baseline_acc or 0)
            sign  = "+" if delta >= 0 else ""
            print(f"  accuracy={result['accuracy']:.4f} "
                  f"(baseline={baseline_acc:.4f}, Δ={sign}{delta:.4f})")

            model_results.append(result)
            all_results.append(result)

        out_path = os.path.join(RESULTS_DIR, f"{mk}_cot_eval.json")
        with open(out_path, "w") as f:
            json.dump(model_results, f, indent=2)
        print(f"  Saved: {out_path}")

        del _MODEL_CACHE[mk]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n=== SUMMARY ===")
    print(f"{'model':12s} {'dataset':12s} {'format':14s} {'baseline':>9s} {'cot_acc':>9s} {'Δ':>7s}")
    print("-" * 65)
    for r in all_results:
        bl   = get_baseline_acc(r["model_key"], r["dataset"], r["format"])
        d    = r["accuracy"] - (bl or 0)
        sign = "+" if d >= 0 else ""
        print(f"{r['model_key']:12s} {r['dataset']:12s} {r['format']:14s} "
              f"{bl if bl else 0:9.4f} {r['accuracy']:9.4f} {sign}{d:6.4f}")


if __name__ == "__main__":
    main()
