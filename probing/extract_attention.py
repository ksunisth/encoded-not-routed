"""Attention extraction — last-token attention weight to image vs. text token positions."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.loader import load_scitab_charts, load_scitab_table

CACHE_ROOT = os.path.join(os.path.dirname(__file__), "..", "cache", "attention")
ALL_MODELS = ["qwen7b", "qwen32b", "internvl8b"]

_MODEL_IDS = {
    "qwen7b":     "Qwen/Qwen2.5-VL-7B-Instruct",
    "qwen32b":    "Qwen/Qwen2.5-VL-32B-Instruct",
    "internvl8b": "OpenGVLab/InternVL3-8B",
}

FORMATS = [
    ("scitab", "table",       load_scitab_table),
    ("scitab", "basic_chart", lambda: load_scitab_charts("basic_chart")),
]


# ── Qwen2.5-VL ────────────────────────────────────────────────────────────────

def load_qwen_eager(model_key: str):
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    model_name = _MODEL_IDS[model_key]
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="eager",
    ).eval()
    processor = AutoProcessor.from_pretrained(model_name, use_fast=True)
    return model, processor


def extract_qwen_attention(model, processor, item: dict):
    from models.qwen_vl import SYSTEM_PROMPT
    from qwen_vl_utils import process_vision_info

    content = [
        {"type": "image", "image": item["image_path"]},
        {"type": "text",  "text": (
            f"Use the provided image, predict the label for this claim: "
            f"'{item['claim']}'; the label can be Supported or Refuted. "
            "Think step by step before answering. "
            "Format your final answer as: <ans> YOUR ANSWER </ans>"
        )},
    ]
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": content},
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text], images=image_inputs, videos=video_inputs,
        padding=True, return_tensors="pt",
    ).to(model.device)

    img_token_id = model.config.image_token_id
    input_ids    = inputs.input_ids[0]
    img_mask     = (input_ids == img_token_id).cpu().numpy()
    txt_mask     = ~img_mask

    with torch.no_grad():
        out = model(**inputs, output_attentions=True, return_dict=True)

    n_layers = len(out.attentions)
    img_attn  = np.zeros(n_layers)
    text_attn = np.zeros(n_layers)
    for l, attn in enumerate(out.attentions):
        a_mean = attn[0, :, -1, :].float().cpu().numpy().mean(axis=0)
        if img_mask.sum() > 0:
            img_attn[l]  = float(a_mean[img_mask].sum())
        if txt_mask.sum() > 0:
            text_attn[l] = float(a_mean[txt_mask].sum())

    return img_attn, text_attn, img_mask.sum(), txt_mask.sum(), img_token_id


def extract_qwen_table_attention(model, processor, item: dict):
    from models.qwen_vl import SYSTEM_PROMPT

    table_text = item.get("table_text", "")
    content_text = (
        f"Table Information:\n{table_text}\n\n"
        f"Use the provided table, predict the label for this claim: "
        f"'{item['claim']}'; the label can be Supported or Refuted. "
        "Think step by step before answering. "
        "Format your final answer as: <ans> YOUR ANSWER </ans>"
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": content_text},
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], padding=True, return_tensors="pt").to(model.device)

    with torch.no_grad():
        out = model(**inputs, output_attentions=True, return_dict=True)

    n_layers  = len(out.attentions)
    text_attn = np.zeros(n_layers)
    for l, attn in enumerate(out.attentions):
        a_mean = attn[0, :, -1, :].float().cpu().numpy().mean(axis=0)
        text_attn[l] = float(a_mean.sum())

    seq_len = inputs.input_ids.shape[1]
    return np.zeros(n_layers), text_attn, 0, seq_len, None


# ── InternVL3 ─────────────────────────────────────────────────────────────────

def load_internvl_eager(model_key: str):
    from transformers import AutoModel, AutoTokenizer
    model_id = _MODEL_IDS[model_key]
    model = AutoModel.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="eager",
    ).eval()
    if hasattr(model.language_model, "set_attn_implementation"):
        model.language_model.set_attn_implementation("eager")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, use_fast=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    img_ctx_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
    model.img_context_token_id = img_ctx_id
    return model, tokenizer


def extract_internvl_attention(model, tokenizer, item: dict):
    from models.internvl import load_image_pixels

    pixel_values = load_image_pixels(item["image_path"]).to(torch.bfloat16)
    device = next(model.parameters()).device
    pixel_values = pixel_values.to(device)

    instruction = (
        f"Use the provided image, predict the label for this claim: "
        f"'{item['claim']}'; the label can be Supported or Refuted. "
        "Think step by step before answering. "
        "Format your final answer as: <ans> YOUR ANSWER </ans>"
    )
    prompt = "<image>\n" + instruction

    n_tiles        = pixel_values.shape[0]
    num_img_tokens = n_tiles * model.num_image_token
    img_placeholder = "<IMG_CONTEXT>" * num_img_tokens

    raw_prompt = prompt.replace("<image>", img_placeholder)
    inputs = tokenizer(raw_prompt, return_tensors="pt").to(device)
    input_ids = inputs.input_ids[0]

    img_token_id = model.img_context_token_id
    img_mask = (input_ids == img_token_id).cpu().numpy()
    txt_mask = ~img_mask

    with torch.no_grad():
        vit_embeds   = model.extract_feature(pixel_values)
        input_embeds = model.language_model.get_input_embeddings()(inputs.input_ids)
        img_pos_idx  = (inputs.input_ids[0] == img_token_id).nonzero(as_tuple=True)[0]
        if len(img_pos_idx) == len(vit_embeds):
            input_embeds[0, img_pos_idx] = vit_embeds.to(input_embeds.dtype)
        out = model.language_model(inputs_embeds=input_embeds,
                                   output_attentions=True, return_dict=True)

    n_layers = len(out.attentions)
    img_attn  = np.zeros(n_layers)
    text_attn = np.zeros(n_layers)
    for l, attn in enumerate(out.attentions):
        a_mean = attn[0, :, -1, :].float().cpu().numpy().mean(axis=0)
        if img_mask.sum() > 0:
            img_attn[l]  = float(a_mean[img_mask].sum())
        if txt_mask.sum() > 0:
            text_attn[l] = float(a_mean[txt_mask].sum())

    return img_attn, text_attn, img_mask.sum(), txt_mask.sum(), img_token_id


def extract_internvl_table_attention(model, tokenizer, item: dict):
    device = next(model.parameters()).device
    table_text = item.get("table_text", "")
    instruction = (
        f"Table Information:\n{table_text}\n\n"
        f"Use the provided table, predict the label for this claim: "
        f"'{item['claim']}'; the label can be Supported or Refuted. "
        "Think step by step before answering. "
        "Format your final answer as: <ans> YOUR ANSWER </ans>"
    )
    inputs = tokenizer(instruction, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.language_model(**inputs, output_attentions=True, return_dict=True)
    n_layers  = len(out.attentions)
    text_attn = np.zeros(n_layers)
    for l, attn in enumerate(out.attentions):
        a_mean = attn[0, :, -1, :].float().cpu().numpy().mean(axis=0)
        text_attn[l] = float(a_mean.sum())
    return np.zeros(n_layers), text_attn, 0, inputs.input_ids.shape[1], None


# ── Main ──────────────────────────────────────────────────────────────────────

def run_extraction(model_key: str, smoke: bool = False):
    print(f"\nLoading {model_key} in eager mode...")
    is_qwen     = model_key in ("qwen7b", "qwen32b")
    is_internvl = model_key == "internvl8b"

    if is_qwen:
        model, proc = load_qwen_eager(model_key)
    elif is_internvl:
        model, proc = load_internvl_eager(model_key)

    for dataset, fmt, loader_fn in FORMATS:
        samples = loader_fn()
        if smoke:
            samples = samples[:5]
        print(f"\n  {dataset}/{fmt}: {len(samples)} samples")

        out_dir = os.path.join(CACHE_ROOT, model_key, fmt)
        os.makedirs(out_dir, exist_ok=True)

        from tqdm import tqdm
        pbar = tqdm(total=len(samples), desc=fmt, ncols=80, leave=False)
        token_map: dict = {}
        img_a = None

        for item in samples:
            cid      = item["claim_id"]
            out_path = os.path.join(out_dir, f"claim_{cid}_attn.npz")
            if os.path.exists(out_path):
                pbar.update(1)
                continue

            try:
                if is_qwen:
                    if fmt == "table":
                        img_a, txt_a, n_img, n_txt, img_id = \
                            extract_qwen_table_attention(model, proc, item)
                    else:
                        img_a, txt_a, n_img, n_txt, img_id = \
                            extract_qwen_attention(model, proc, item)
                elif is_internvl:
                    if fmt == "table":
                        img_a, txt_a, n_img, n_txt, img_id = \
                            extract_internvl_table_attention(model, proc, item)
                    else:
                        img_a, txt_a, n_img, n_txt, img_id = \
                            extract_internvl_attention(model, proc, item)

                np.savez_compressed(out_path,
                    img_attn=img_a,
                    text_attn=txt_a,
                    n_image_tokens=np.array(n_img),
                    n_text_tokens=np.array(n_txt),
                    label=np.array([item["label"]]),
                    claim_id=np.array([cid]),
                )
                if img_id is not None and "image_token_id" not in token_map:
                    token_map["image_token_id"] = int(img_id)

            except Exception as e:
                print(f"\n  WARNING: {cid}: {e}")

            pbar.update(1)
        pbar.close()

        if token_map and img_a is not None:
            token_map["n_layers"] = int(len(img_a))
            map_path = os.path.join(CACHE_ROOT, model_key, "token_map.json")
            with open(map_path, "w") as f:
                json.dump(token_map, f)

    print(f"\n  Done: {model_key}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen7b", choices=ALL_MODELS + ["all"])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("OMP_NUM_THREADS", "8")

    models = ALL_MODELS if args.model == "all" else [args.model]
    for mk in models:
        run_extraction(mk, smoke=args.smoke)


if __name__ == "__main__":
    main()
