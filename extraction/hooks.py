"""Forward hook infrastructure for hidden state extraction (last_token and mean_pool)."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, List, Optional, Union

import torch


class HiddenStateStore:
    """Collects (last_token, mean_pool) hidden states per layer."""

    def __init__(self):
        self.states: Dict[int, Dict[str, torch.Tensor]] = {}

    def reset(self):
        self.states.clear()

    def get(self, layer_idx: int) -> Optional[Dict[str, torch.Tensor]]:
        return self.states.get(layer_idx)

    def all_layers(self) -> List[int]:
        return sorted(self.states.keys())


def _make_hook(store: HiddenStateStore, layer_idx: int,
               attention_mask: torch.Tensor):
    captured = [False]

    def hook(module, inp, output):
        if captured[0]:
            return
        # InternVL's GradientCheckpointingLayer returns a bare tensor; standard layers return a tuple.
        h = output[0] if isinstance(output, (tuple, list)) else output
        if h is None or h.dim() < 3 or h.shape[1] == 1:
            return
        captured[0] = True

        h_fp16 = h.detach().to(torch.float16).cpu()

        # .clone() prevents serializing full seq_len storage when saving individual cache files.
        last_tok = h_fp16[:, -1, :].clone()

        # If mask length doesn't match h (InternVL chat() prepends a system prompt not in input_len),
        # fall back to all-ones over actual sequence length.
        seq_len = h_fp16.shape[1]
        if attention_mask.shape[1] != seq_len:
            mask = torch.ones(h_fp16.shape[0], seq_len, 1, dtype=torch.float32)
        else:
            mask = attention_mask.float().unsqueeze(-1)  # (B, seq_len, 1)
        # fp32 accumulation avoids fp16 overflow on long sequences.
        mean_pool = ((h_fp16.float() * mask).sum(1) / mask.sum(1).clamp(min=1.0)).to(torch.float16)

        store.states[layer_idx] = {"last_token": last_tok, "mean_pool": mean_pool}

    return hook


@contextmanager
def attach_hooks(layers: List, store: HiddenStateStore,
                 attention_mask: Union[torch.Tensor, int]):
    store.reset()
    if isinstance(attention_mask, int):
        attention_mask = torch.ones(1, attention_mask, dtype=torch.long)
    attn = attention_mask.cpu()

    handles = []
    for i, layer in enumerate(layers):
        handles.append(layer.register_forward_hook(_make_hook(store, i, attn)))
    try:
        yield store
    finally:
        for h in handles:
            h.remove()


def get_image_token_mask_qwen(input_ids: torch.Tensor,
                               image_pad_token_id: int) -> torch.Tensor:
    return (input_ids.squeeze(0) == image_pad_token_id)


def get_image_token_mask_internvl(input_ids: torch.Tensor,
                                   img_context_token_id: int) -> torch.Tensor:
    return (input_ids.squeeze(0) == img_context_token_id)


def pool_evidence_tokens(hidden_state: torch.Tensor,
                          token_positions: List[int]) -> torch.Tensor:
    if not token_positions:
        return torch.zeros(hidden_state.shape[-1], dtype=hidden_state.dtype)
    idx = torch.tensor(token_positions, dtype=torch.long)
    return hidden_state[idx].mean(dim=0)
