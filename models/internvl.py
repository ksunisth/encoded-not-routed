"""InternVL3-8B model wrapper for scientific claim verification."""
import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)
SYSTEM_PROMPT = "You are an expert in claim verification against scientific papers."


def _build_transform(input_size: int = 448) -> T.Compose:
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def _find_best_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_diff = float("inf")
    best = (1, 1)
    area = width * height
    for ratio in target_ratios:
        tar = ratio[0] / ratio[1]
        diff = abs(aspect_ratio - tar)
        if diff < best_diff:
            best_diff = diff
            best = ratio
        elif diff == best_diff and area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
            best = ratio
    return best


def _dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=True):
    w, h = image.size
    aspect = w / h
    candidates = set(
        (i, j)
        for n in range(min_num, max_num + 1)
        for i in range(1, n + 1)
        for j in range(1, n + 1)
        if min_num <= i * j <= max_num
    )
    candidates = sorted(candidates, key=lambda x: x[0] * x[1])
    best = _find_best_aspect_ratio(aspect, candidates, w, h, image_size)
    tw, th = image_size * best[0], image_size * best[1]
    blocks = best[0] * best[1]
    resized = image.resize((tw, th))
    tiles = []
    for i in range(blocks):
        col = i % best[0]
        row = i // best[0]
        box = (col * image_size, row * image_size,
               (col + 1) * image_size, (row + 1) * image_size)
        tiles.append(resized.crop(box))
    if use_thumbnail and blocks != 1:
        tiles.append(image.resize((image_size, image_size)))
    return tiles


def load_image_pixels(image_path: str, input_size: int = 448,
                      max_num: int = 12) -> torch.Tensor:
    image = Image.open(image_path).convert("RGB")
    transform = _build_transform(input_size)
    tiles = _dynamic_preprocess(image, image_size=input_size, max_num=max_num)
    return torch.stack([transform(t) for t in tiles])


class InternVLModel:
    def __init__(self, model_id: str = "OpenGVLab/InternVL3-8B",
                 device_map: str = "auto"):
        self.model_id = model_id
        self.model = AutoModel.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map=device_map,
            trust_remote_code=True,
        ).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=True, use_fast=False
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        if self.model.generation_config.pad_token_id is None:
            self.model.generation_config.pad_token_id = self.tokenizer.eos_token_id
        img_ctx_id = self.tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
        if img_ctx_id != self.tokenizer.unk_token_id:
            self.model.img_context_token_id = img_ctx_id

    def build_prompt_text(self, claim: str, table_text=None, image_path=None):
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

        pixel_values = None
        if image_path:
            pixel_values = load_image_pixels(image_path).to(torch.bfloat16)
            instruction = "<image>\n" + instruction

        return pixel_values, instruction

    @torch.no_grad()
    def generate(self, claim: str, table_text=None, image_path=None,
                 max_new_tokens: int = 512):
        pixel_values, prompt = self.build_prompt_text(claim, table_text, image_path)
        gen_cfg = dict(max_new_tokens=max_new_tokens, do_sample=False)

        if pixel_values is not None:
            device = next(self.model.parameters()).device
            pixel_values = pixel_values.to(device)
            response = self.model.chat(self.tokenizer, pixel_values, prompt, gen_cfg)
        else:
            response, _ = self.model.chat(
                self.tokenizer, None, prompt, gen_cfg,
                history=None, return_history=True,
            )
        if isinstance(response, tuple):
            response = response[0]

        return response, 0.0

    @torch.no_grad()
    def generate_batch(self, items: list, use_table: bool = True,
                       max_new_tokens: int = 512):
        """Sequential loop over items (InternVL chat() does not support batching)."""
        return [
            self.generate(
                claim=item["claim"],
                table_text=item["table_text"] if use_table else None,
                image_path=item.get("image_path"),
                max_new_tokens=max_new_tokens,
            )
            for item in items
        ]

    @property
    def transformer_layers(self):
        return list(self.model.language_model.model.layers)

    def print_architecture(self):
        print(f"\n=== {self.model_id} architecture ===")
        for name, module in self.model.named_modules():
            if name.count(".") <= 2:
                print(f"  {'  ' * name.count('.')}{name}: {type(module).__name__}")
        try:
            layers = self.transformer_layers
            print(f"\n  transformer_layers OK — {len(layers)} layers")
        except AttributeError as e:
            print(f"\n  WARNING: transformer_layers failed: {e}")
