"""Qwen2.5-VL model wrapper for scientific claim verification."""
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

SYSTEM_PROMPT = "You are an expert in claim verification against scientific papers."


class QwenVLModel:
    def __init__(self, model_id: str, device_map: str = "auto"):
        self.model_id = model_id
        try:
            import flash_attn  # noqa: F401
            attn_impl = "flash_attention_2"
        except ImportError:
            attn_impl = "sdpa"
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map=device_map,
            attn_implementation=attn_impl,
        )
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.processor.tokenizer.padding_side = "left"
        self.model.eval()

        enc = self.processor.tokenizer
        self._sup_id = enc.encode("Supported", add_special_tokens=False)[0]
        self._ref_id = enc.encode("Refuted",   add_special_tokens=False)[0]

    def build_prompt(self, claim: str, table_text=None, image_path=None):
        parts = []
        if image_path:
            parts.append({"type": "image", "image": image_path})

        if table_text and image_path:
            modality = "table and image"
        elif table_text:
            modality = "table"
        elif image_path:
            modality = "image"
        else:
            modality = "information"

        instruction = (
            f"Use the provided {modality}, predict the label for this claim: '{claim}'; "
            "the label can be Supported or Refuted. "
            "Think step by step before answering. "
            "Please format your final answer within brackets as follows: "
            "<ans> YOUR ANSWER </ans>"
        )
        if table_text:
            instruction = f"Table Information:\n{table_text}\n\n" + instruction

        parts.append({"type": "text", "text": instruction})
        return parts

    @torch.no_grad()
    def generate(self, claim: str, table_text=None, image_path=None,
                 max_new_tokens: int = 512):
        content = self.build_prompt(claim, table_text, image_path)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": content},
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)

        out = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            return_dict_in_generate=True,
            output_scores=True,
        )
        gen_ids = out.sequences[:, inputs.input_ids.shape[1]:]
        response = self.processor.batch_decode(
            gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        confidence = 0.0
        if out.scores:
            first_logits = out.scores[0][0]
            s_logit = first_logits[self._sup_id].float()
            r_logit = first_logits[self._ref_id].float()
            probs = torch.softmax(torch.stack([s_logit, r_logit]), dim=0)
            confidence = float(probs.max())

        return response, confidence

    @torch.no_grad()
    def generate_batch(self, items: list, use_table: bool = True,
                       max_new_tokens: int = 512):
        all_messages = []
        for item in items:
            tbl = item["table_text"] if use_table else None
            content = self.build_prompt(item["claim"], tbl, item.get("image_path"))
            all_messages.append([
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": content},
            ])

        all_texts = [
            self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in all_messages
        ]
        flat_images = []
        for msgs in all_messages:
            imgs, _ = process_vision_info(msgs)
            if imgs:
                flat_images.extend(imgs)

        inputs = self.processor(
            text=all_texts,
            images=flat_images if flat_images else None,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)

        out = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            return_dict_in_generate=True,
            output_scores=True,
        )

        input_len = inputs.input_ids.shape[1]
        gen_ids = out.sequences[:, input_len:]
        responses = self.processor.batch_decode(
            gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

        confidences = []
        if out.scores:
            first_logits = out.scores[0]
            for i in range(len(items)):
                s = first_logits[i][self._sup_id].float()
                r = first_logits[i][self._ref_id].float()
                probs = torch.softmax(torch.stack([s, r]), dim=0)
                confidences.append(float(probs.max()))
        else:
            confidences = [0.0] * len(items)

        return list(zip(responses, confidences))

    @property
    def transformer_layers(self):
        return list(self.model.model.language_model.layers)
