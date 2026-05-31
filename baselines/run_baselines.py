"""Phase 1 — Baseline task performance: inference, answer parsing, and accuracy."""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.loader import load_scitab_table, load_scitab_charts, SCITAB_CHART_TYPES

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "baselines")

MODEL_MAP = {
    "qwen7b":     ("models.qwen_vl",  "QwenVLModel",   "Qwen/Qwen2.5-VL-7B-Instruct"),
    "qwen32b":    ("models.qwen_vl",  "QwenVLModel",   "Qwen/Qwen2.5-VL-32B-Instruct"),
    "internvl8b": ("models.internvl", "InternVLModel", "OpenGVLab/InternVL3-8B"),
}
MODEL_DISPLAY = {
    "qwen7b":     "Qwen2.5-VL-7B",
    "qwen32b":    "Qwen2.5-VL-32B",
    "internvl8b": "InternVL3-8B",
}


def _load_model(model_key: str, gpus: str):
    import importlib
    os.environ["CUDA_VISIBLE_DEVICES"] = gpus
    module_path, cls_name, hf_id = MODEL_MAP[model_key]
    cls = getattr(importlib.import_module(module_path), cls_name)
    return cls(hf_id)


def _get_conditions(smoke: bool):
    conditions = []
    st_table = load_scitab_table()
    conditions.append(("scitab", "table", st_table[:20] if smoke else st_table))
    for ct in SCITAB_CHART_TYPES:
        samples = load_scitab_charts(ct)
        conditions.append(("scitab", ct, samples[:20] if smoke else samples))
    return conditions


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


def run_condition(model, model_key: str, dataset: str, fmt: str, samples: list,
                  use_table: bool = False, batch_size: int = 4):
    from tqdm import tqdm
    per_instance = []
    n_correct = 0

    pbar = tqdm(total=len(samples), desc=fmt, ncols=80, leave=False)
    for batch_start in range(0, len(samples), batch_size):
        batch = samples[batch_start:batch_start + batch_size]
        results = model.generate_batch(batch, use_table=use_table, max_new_tokens=1024)
        for item, (response, confidence) in zip(batch, results):
            pred = extract_answer(response)
            correct = pred.lower() == item["label"].lower()
            if correct:
                n_correct += 1
            per_instance.append({
                "claim_id":        item["claim_id"],
                "true_label":      item["label"],
                "predicted_label": pred,
                "raw_response":    response,
                "correct":         correct,
                "confidence":      confidence,
                "dataset":         dataset,
                "format":          fmt,
            })
        pbar.update(len(batch))
    pbar.close()

    n_total = len(samples)
    return {
        "model":       MODEL_DISPLAY[model_key],
        "model_key":   model_key,
        "format":      fmt,
        "dataset":     dataset,
        "n_total":     n_total,
        "n_correct":   n_correct,
        "accuracy":    round(n_correct / n_total, 4) if n_total > 0 else 0.0,
        "macro_f1":    round(_macro_f1(per_instance) * 100, 1),
        "per_instance": per_instance,
    }


def run_model(model_key: str, gpus: str, smoke: bool, batch_size: int = 4):
    print(f"\n{'='*60}")
    print(f"Phase 1 Baselines: {MODEL_DISPLAY[model_key]} | gpu={gpus} smoke={smoke}")

    model = _load_model(model_key, gpus)
    if hasattr(model, "print_architecture"):
        model.print_architecture()

    conditions  = _get_conditions(smoke)
    all_results = []

    for dataset, fmt, samples in conditions:
        use_table = (fmt == "table")
        print(f"\n  {dataset} / {fmt}: {len(samples)} samples | use_table={use_table}")
        result = run_condition(model, model_key, dataset, fmt, samples,
                               use_table=use_table, batch_size=batch_size)
        all_results.append(result)
        print(f"    accuracy={result['accuracy']:.4f} ({result['n_correct']}/{result['n_total']})")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    suffix   = "_smoke" if smoke else ""
    out_path = os.path.join(RESULTS_DIR, f"{model_key}_baselines{suffix}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n  Saved: {out_path}")
    return all_results


def compile_summary():
    summary = []
    for fname in sorted(os.listdir(RESULTS_DIR)):
        if "_baselines" not in fname or "summary" in fname:
            continue
        with open(os.path.join(RESULTS_DIR, fname)) as f:
            results = json.load(f)
        for r in results:
            macro_f1 = r.get("macro_f1")
            if macro_f1 is None and "per_instance" in r:
                macro_f1 = round(_macro_f1(r["per_instance"]) * 100, 1)
            summary.append({
                "model":     r["model"],
                "model_key": r["model_key"],
                "dataset":   r["dataset"],
                "format":    r["format"],
                "n_total":   r["n_total"],
                "n_correct": r["n_correct"],
                "accuracy":  r["accuracy"],
                "macro_f1":  macro_f1,
            })
    summary_path = os.path.join(RESULTS_DIR, "baseline_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary: {summary_path}")
    print(f"\n{'Model':<22} {'Dataset':<12} {'Format':<16} {'Acc':>7} {'F1':>6}")
    print("-" * 65)
    for r in summary:
        f1_str = f"{r['macro_f1']:>6.1f}" if r["macro_f1"] is not None else "   N/A"
        print(f"{r['model']:<22} {r['dataset']:<12} {r['format']:<16} {r['accuracy']:>7.4f} {f1_str}")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True,
                        choices=list(MODEL_MAP) + ["all"])
    parser.add_argument("--smoke",        action="store_true",
                        help="Smoke test: first 20 claims per condition")
    parser.add_argument("--gpus",         type=str, default="0",
                        help="Comma-separated GPU IDs, e.g. 0 or 0,1")
    parser.add_argument("--summary-only", action="store_true",
                        help="Compile summary from existing result files only")
    parser.add_argument("--batch-size",   type=int, default=4,
                        help="Items per forward pass for Qwen (InternVL loops internally)")
    args = parser.parse_args()

    if args.summary_only:
        compile_summary()
        return

    models_to_run = list(MODEL_MAP) if args.model == "all" else [args.model]
    for mk in models_to_run:
        run_model(mk, args.gpus, args.smoke, batch_size=args.batch_size)

    compile_summary()


if __name__ == "__main__":
    main()
