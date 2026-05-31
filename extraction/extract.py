"""Phase 2 — Hidden state extraction: forward pass with hooks, saved as fp16 per layer."""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from data.loader import load_scitab_table, load_scitab_charts, SCITAB_CHART_TYPES
from extraction.hooks import (
    HiddenStateStore,
    attach_hooks,
    get_image_token_mask_qwen,
    get_image_token_mask_internvl,
)

CACHE_ROOT = os.path.join(os.path.dirname(__file__), "..", "cache")

MODEL_IDS = {
    "qwen7b":     "Qwen/Qwen2.5-VL-7B-Instruct",
    "qwen32b":    "Qwen/Qwen2.5-VL-32B-Instruct",
    "internvl8b": "OpenGVLab/InternVL3-8B",
}

ALL_FORMATS = ["table"] + SCITAB_CHART_TYPES


def _load_samples(fmt: str, smoke: bool) -> list:
    if fmt == "table":
        samples = load_scitab_table()
    elif fmt in SCITAB_CHART_TYPES:
        samples = load_scitab_charts(fmt)
    else:
        raise ValueError(f"Unknown format: {fmt}")
    return samples[:5] if smoke else samples


def _cache_path(model_key: str, fmt: str, claim_id: str) -> str:
    safe_id = claim_id.replace("/", "_")
    return os.path.join(CACHE_ROOT, model_key, fmt, f"claim_{safe_id}_hidden.pt")


# ── Qwen extraction (batched) ─────────────────────────────────────────────────

def extract_qwen(model_key: str, fmt: str, samples: list, batch_size: int = 4):
    from models.qwen_vl import QwenVLModel
    from qwen_vl_utils import process_vision_info
    from tqdm import tqdm

    print(f"  Loading {MODEL_IDS[model_key]} …")
    model = QwenVLModel(MODEL_IDS[model_key])
    processor = model.processor
    hf_model = model.model

    image_pad_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    layers = model.transformer_layers
    n_layers = len(layers)
    store = HiddenStateStore()

    todo = [s for s in samples if not os.path.exists(_cache_path(model_key, fmt, s["claim_id"]))]
    if not todo:
        print(f"  All {len(samples)} claims already cached.")
        return
    print(f"  {len(todo)} claims to extract (batch_size={batch_size})")

    use_table = (fmt == "table")

    pbar = tqdm(total=len(todo), desc=f"{model_key}/{fmt}", ncols=80)
    for batch_start in range(0, len(todo), batch_size):
        batch = todo[batch_start:batch_start + batch_size]

        all_messages = []
        for item in batch:
            tbl = item["table_text"] if use_table else None
            content = model.build_prompt(item["claim"], tbl, item["image_path"])
            all_messages.append([
                {"role": "system",
                 "content": "You are an expert in claim verification against scientific papers."},
                {"role": "user", "content": content},
            ])

        all_texts = [
            processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in all_messages
        ]
        flat_images = []
        for msgs in all_messages:
            imgs, _ = process_vision_info(msgs)
            if imgs:
                flat_images.extend(imgs)

        inputs = processor(
            text=all_texts,
            images=flat_images if flat_images else None,
            padding=True,
            return_tensors="pt",
        ).to(hf_model.device)

        with torch.no_grad():
            with attach_hooks(layers, store, inputs.attention_mask):
                hf_model(**inputs)

        real_lens = inputs.attention_mask.sum(dim=1).tolist()

        for i, item in enumerate(batch):
            img_positions = None
            if item["image_path"]:
                row_ids = inputs.input_ids[i].unsqueeze(0)
                mask = get_image_token_mask_qwen(row_ids, image_pad_id)
                img_positions = mask.nonzero(as_tuple=True)[0].tolist()

            _save_cache(store, _cache_path(model_key, fmt, item["claim_id"]),
                        item, fmt, n_layers, int(real_lens[i]), img_positions,
                        batch_idx=i)

        pbar.update(len(batch))
    pbar.close()
    print(f"  Done — {len(samples)} claims, {n_layers} layers")


# ── InternVL extraction (sequential) ─────────────────────────────────────────

def extract_internvl(model_key: str, fmt: str, samples: list):
    from models.internvl import InternVLModel
    from tqdm import tqdm

    print(f"  Loading {MODEL_IDS[model_key]} …")
    model = InternVLModel(MODEL_IDS[model_key])
    model.print_architecture()

    hf_model = model.model
    tokenizer = model.tokenizer
    img_ctx_id = getattr(hf_model, "img_context_token_id", None)
    layers = model.transformer_layers
    n_layers = len(layers)
    store = HiddenStateStore()

    use_table = (fmt == "table")
    todo = [s for s in samples if not os.path.exists(_cache_path(model_key, fmt, s["claim_id"]))]
    if not todo:
        print(f"  All {len(samples)} claims already cached.")
        return

    for item in tqdm(todo, desc=f"{model_key}/{fmt}", ncols=80):
        table_text = item["table_text"] if use_table else None
        pixel_values, prompt_text = model.build_prompt_text(
            item["claim"], table_text, item["image_path"]
        )

        inputs_ids = tokenizer(prompt_text, return_tensors="pt").input_ids.to(hf_model.device)
        input_len = inputs_ids.shape[1]

        img_positions = None
        if pixel_values is not None and img_ctx_id is not None:
            mask = get_image_token_mask_internvl(inputs_ids, img_ctx_id)
            img_positions = mask.nonzero(as_tuple=True)[0].tolist()

        with torch.no_grad():
            device = next(hf_model.parameters()).device
            pv = pixel_values.to(device=device, dtype=torch.bfloat16) if pixel_values is not None else None
            with attach_hooks(layers, store, input_len):
                gen_cfg = dict(max_new_tokens=1, do_sample=False)
                if pv is not None:
                    hf_model.chat(tokenizer, pv, prompt_text, gen_cfg)
                else:
                    hf_model.chat(tokenizer, None, prompt_text, gen_cfg,
                                  history=None, return_history=True)

        _save_cache(store, _cache_path(model_key, fmt, item["claim_id"]),
                    item, fmt, n_layers, input_len, img_positions)

    print(f"  Done — {len(samples)} claims, {n_layers} layers")


# ── Shared helpers ─────────────────────────────────────────────────────────────

def _save_cache(store: HiddenStateStore, cache_path: str, item: dict,
                fmt: str, n_layers: int, input_len: int, img_positions,
                batch_idx: int = 0):
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    data = {}
    hidden_dim = None
    for layer_idx, tensors in store.states.items():
        lt = tensors["last_token"]
        mp = tensors["mean_pool"]
        lt_item = (lt[batch_idx] if lt.dim() == 2 else lt).clone()
        mp_item = (mp[batch_idx] if mp.dim() == 2 else mp).clone()
        data[layer_idx] = {"last_token": lt_item, "mean_pool": mp_item}
        if hidden_dim is None:
            hidden_dim = lt_item.shape[0]

    data["_meta"] = {
        "claim_id":             item["claim_id"],
        "format":               fmt,
        "dataset":              item["dataset"],
        "label":                item["label"],
        "n_layers":             n_layers,
        "hidden_dim":           int(hidden_dim),
        "input_len":            input_len,
        "image_token_positions": img_positions,
    }
    torch.save(data, cache_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",  required=True, choices=list(MODEL_IDS) + ["all"])
    parser.add_argument("--format", required=True, choices=ALL_FORMATS + ["all"])
    parser.add_argument("--smoke",  action="store_true",
                        help="Only process 5 claims (quick sanity check)")
    parser.add_argument("--gpu",    type=str, default="0",
                        help="Comma-separated GPU IDs, e.g. 0 or 0,1")
    parser.add_argument("--batch-size", type=int, default=4,
                        help="Batch size for Qwen (InternVL is always 1 via chat())")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    import shutil
    free_gb = shutil.disk_usage("/").free / 1e9
    print(f"Disk free: {free_gb:.1f} GB")
    if free_gb < 20:
        print("WARNING: < 20 GB free — check disk space before full extraction.")

    models  = list(MODEL_IDS) if args.model  == "all" else [args.model]
    formats = ALL_FORMATS      if args.format == "all" else [args.format]

    for model_key in models:
        for fmt in formats:
            print(f"\n[{model_key}] [{fmt}]")
            samples = _load_samples(fmt, args.smoke)
            print(f"  {len(samples)} claims")
            if model_key in ("qwen7b", "qwen32b"):
                extract_qwen(model_key, fmt, samples, args.batch_size)
            elif model_key == "internvl8b":
                extract_internvl(model_key, fmt, samples)


if __name__ == "__main__":
    main()
