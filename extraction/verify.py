"""Smoke-test for hidden state extraction: run 5 claims and print layer shapes."""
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

MODEL_IDS = {
    "qwen7b":     "Qwen/Qwen2.5-VL-7B-Instruct",
    "qwen32b":    "Qwen/Qwen2.5-VL-32B-Instruct",
    "internvl8b": "OpenGVLab/InternVL3-8B",
}


def _load_5_samples(fmt: str) -> list:
    if fmt == "table":
        return load_scitab_table()[:5]
    return load_scitab_charts(fmt)[:5]


def verify_qwen(model_key: str, fmt: str, samples: list):
    from models.qwen_vl import QwenVLModel
    from qwen_vl_utils import process_vision_info

    print(f"\nLoading {MODEL_IDS[model_key]}…")
    model = QwenVLModel(MODEL_IDS[model_key])
    processor = model.processor
    hf_model  = model.model
    layers    = model.transformer_layers
    n_layers  = len(layers)
    print(f"  Layers: {n_layers}")

    image_pad_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    store = HiddenStateStore()
    use_table = (fmt == "table")

    for item in samples[:2]:
        tbl = item["table_text"] if use_table else None
        content = model.build_prompt(item["claim"], tbl, item["image_path"])
        messages = [
            {"role": "system", "content": "You are an expert in claim verification."},
            {"role": "user",   "content": content},
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text], images=image_inputs, videos=video_inputs,
            padding=True, return_tensors="pt",
        ).to(hf_model.device)

        with torch.no_grad():
            with attach_hooks(layers, store, inputs.attention_mask):
                hf_model(**inputs)

        print(f"\n  claim_id={item['claim_id'][:8]}… "
              f"input_len={inputs.attention_mask.sum().item()}")
        if item["image_path"]:
            mask = get_image_token_mask_qwen(inputs.input_ids[:1], image_pad_id)
            print(f"  image tokens: {mask.sum().item()}")
        for li in list(store.all_layers())[:3]:
            lt = store.states[li]["last_token"]
            mp = store.states[li]["mean_pool"]
            print(f"  layer {li:3d}: last_token shape={lt.shape} norm={lt.norm():.2f} | "
                  f"mean_pool shape={mp.shape} norm={mp.norm():.2f}")

        bytes_per_claim = n_layers * 2 * lt.shape[-1] * 2 * 4  # ×2 poolings, fp16→4 for fp32
        print(f"  Estimated bytes/claim: {bytes_per_claim/1e6:.1f} MB")


def verify_internvl(model_key: str, fmt: str, samples: list):
    from models.internvl import InternVLModel

    print(f"\nLoading {MODEL_IDS[model_key]}…")
    model = InternVLModel(MODEL_IDS[model_key])
    model.print_architecture()

    hf_model  = model.model
    tokenizer = model.tokenizer
    layers    = model.transformer_layers
    n_layers  = len(layers)
    img_ctx_id = getattr(hf_model, "img_context_token_id", None)
    store = HiddenStateStore()
    use_table = (fmt == "table")

    for item in samples[:2]:
        table_text = item["table_text"] if use_table else None
        pixel_values, prompt_text = model.build_prompt_text(
            item["claim"], table_text, item["image_path"]
        )
        inputs_ids = tokenizer(prompt_text, return_tensors="pt").input_ids.to(hf_model.device)
        input_len  = inputs_ids.shape[1]

        if pixel_values is not None and img_ctx_id:
            mask = get_image_token_mask_internvl(inputs_ids, img_ctx_id)
            print(f"  image tokens: {mask.sum().item()}")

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

        print(f"\n  claim_id={item['claim_id'][:8]}… input_len={input_len}")
        for li in list(store.all_layers())[:3]:
            lt = store.states[li]["last_token"]
            mp = store.states[li]["mean_pool"]
            print(f"  layer {li:3d}: last_token={lt.shape} norm={lt.norm():.2f} | "
                  f"mean_pool={mp.shape} norm={mp.norm():.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",  required=True, choices=list(MODEL_IDS))
    parser.add_argument("--format", required=True,
                        choices=["table"] + SCITAB_CHART_TYPES)
    parser.add_argument("--gpu",    type=str, default="0")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    samples = _load_5_samples(args.format)

    if args.model in ("qwen7b", "qwen32b"):
        verify_qwen(args.model, args.format, samples)
    else:
        verify_internvl(args.model, args.format, samples)


if __name__ == "__main__":
    main()
