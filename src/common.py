"""Shared utilities for the RUET CSE Fest 2k27 AI Datathon solution.

Task: Bengali, culturally grounded visual multiple-choice QA.
Each sample = one image + a Bengali question + 5 Bengali options (A-E).
We score the 5 option letters with a vision-language model (VLM) and pick
the most likely one.
"""
from __future__ import annotations

import glob
import json
import math
import os
import random
from typing import Iterable

LETTERS = "ABCDE"
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"

SYSTEM_PROMPT = (
    "You are an expert on Bangladesh: its culture, history, geography, food, "
    "festivals, flora and fauna, landmarks, people and everyday life. You read "
    "Bengali (Bangla) fluently and look at images carefully, including any text "
    "written in them."
)

INSTRUCTION_BN = "ছবিটি ভালোভাবে দেখে প্রশ্নটির সঠিক উত্তরের অক্ষরটি (A, B, C, D অথবা E) লিখুন।"
INSTRUCTION_EN = "Answer with only the letter (A, B, C, D or E) of the correct option."


# --------------------------------------------------------------------------- data
def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def find_data_root(hint: str | None = None) -> str:
    """Return the folder holding train.jsonl / test.jsonl / images/.

    Works locally and on Kaggle (searches /kaggle/input recursively)."""
    candidates = []
    if hint:
        candidates.append(hint)
    candidates += [".", "..", "/kaggle/input"]
    for c in candidates:
        if os.path.isfile(os.path.join(c, "test.jsonl")):
            return os.path.abspath(c)
    for c in candidates:
        hits = glob.glob(os.path.join(c, "**", "test.jsonl"), recursive=True)
        if hits:
            return os.path.dirname(os.path.abspath(hits[0]))
    raise FileNotFoundError("Could not find test.jsonl; pass --data-root explicitly.")


def split_train_val(records: list[dict], val_frac: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Deterministic, label-stratified train/val split (same result in every script)."""
    if val_frac <= 0:
        return list(records), []
    by_label: dict[str, list[dict]] = {}
    for r in sorted(records, key=lambda r: r["id"]):
        by_label.setdefault(r.get("answer", "?"), []).append(r)
    rng = random.Random(seed)
    train, val = [], []
    for label in sorted(by_label):
        group = by_label[label]
        rng.shuffle(group)
        n_val = int(round(len(group) * val_frac))
        val += group[:n_val]
        train += group[n_val:]
    return sorted(train, key=lambda r: r["id"]), sorted(val, key=lambda r: r["id"])


def shard(items: list, shard_idx: int, num_shards: int) -> list:
    return items[shard_idx::num_shards]


# ------------------------------------------------------------------------ images
def load_image(path: str, max_pixels: int, min_pixels: int = 128 * 28 * 28):
    """Open an image as RGB and rescale it so its area lies in [min_pixels, max_pixels].

    Capping the area caps the number of visual tokens, which bounds memory and
    time on 16 GB T4 GPUs regardless of the VLM's own processor defaults."""
    from PIL import Image, ImageOps

    img = Image.open(path)
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    area = w * h
    scale = 1.0
    if area > max_pixels:
        scale = math.sqrt(max_pixels / area)
    elif area < min_pixels:
        scale = math.sqrt(min_pixels / area)
    if scale != 1.0:
        nw, nh = max(28, int(w * scale)), max(28, int(h * scale))
        img = img.resize((nw, nh), Image.BICUBIC)
    return img


# ------------------------------------------------------------------------ prompts
def permute_options(options: list[str], perm: Iterable[int]) -> list[str]:
    """perm[j] = index of the original option shown at position j."""
    return [options[p] for p in perm]


def cyclic_perm(shift: int, n: int = 5) -> list[int]:
    return [(j + shift) % n for j in range(n)]


def build_user_text(question: str, options: list[str]) -> str:
    lines = [f"প্রশ্ন: {question.strip()}", "বিকল্পসমূহ:"]
    for letter, opt in zip(LETTERS, options):
        lines.append(f"{letter}. {str(opt).strip()}")
    lines += ["", INSTRUCTION_BN, INSTRUCTION_EN]
    return "\n".join(lines)


def build_messages(question: str, options: list[str], context: str = "") -> list[dict]:
    system = SYSTEM_PROMPT
    if context:
        system += ("\n\nOptional background from Bengali Wikipedia is quoted below. "
                   "Use it only when it is relevant to the question and consistent with the image.\n"
                   "<references>\n" + context + "\n</references>")
    return [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": build_user_text(question, options)},
            ],
        },
    ]


def build_prompt(processor, question: str, options: list[str], context: str = "") -> str:
    # enable_thinking=False: Qwen3/3.5 templates otherwise open a <think> block, so the next
    # token would be reasoning instead of the answer letter. Other templates ignore the flag.
    return processor.apply_chat_template(
        build_messages(question, options, context), tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


# ------------------------------------------------------------------------- model
def _patched_processor_dir(model_id: str) -> str:
    """Work around checkpoint copies whose preprocessor_config.json predates the Qwen2.5-VL release.

    The Kaggle Models copy of Qwen2.5-VL-7B-Instruct (v2) names the image processor
    "Qwen2_5_VLImageProcessor", a class transformers never shipped (the release uses
    Qwen2VLImageProcessor). Returns a temp folder with copies of the small non-weight
    files and a fixed config, or model_id unchanged when no fix is needed."""
    cfg_path = os.path.join(model_id, "preprocessor_config.json")
    if not os.path.isfile(cfg_path):
        return model_id  # hub id or folder without the file
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    if cfg.get("image_processor_type") != "Qwen2_5_VLImageProcessor":
        return model_id
    import shutil
    import tempfile

    cfg["image_processor_type"] = "Qwen2VLImageProcessor"
    out = tempfile.mkdtemp(prefix="processor_")
    for name in os.listdir(model_id):
        if name != "preprocessor_config.json" and not name.endswith(".safetensors"):
            src = os.path.join(model_id, name)
            if os.path.isfile(src):
                shutil.copy(src, out)
    with open(os.path.join(out, "preprocessor_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    print(f"patched pre-release image_processor_type in {cfg_path}", flush=True)
    return out


def load_processor(model_id: str):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(_patched_processor_dir(model_id), trust_remote_code=True)
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    return processor


def load_model(model_id: str, quant: str = "4bit", adapter: str | None = None, device_map=None,
               dtype: str = "float16"):
    """Load the VLM for a Tesla T4 with SDPA and the selected compute precision.

    With NF4, the vision tower and lm_head use the selected floating-point dtype."""
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, BitsAndBytesConfig

    dtype_key = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
    compute_dtype = {"float16": torch.float16, "float32": torch.float32}[dtype]
    kwargs = {dtype_key: compute_dtype, "attn_implementation": "sdpa", "trust_remote_code": True}
    if quant == "4bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
            llm_int8_skip_modules=["visual", "vision_tower", "lm_head", "merger"],
        )
    kwargs["device_map"] = device_map if device_map is not None else ({"": 0} if quant == "4bit" else "auto")
    if kwargs["device_map"] == "auto" and torch.cuda.device_count() > 1:
        # leave headroom on each T4 for activations; GPU 0 also holds the vision tower inputs
        kwargs["max_memory"] = {i: ("11GiB" if i == 0 else "13GiB") for i in range(torch.cuda.device_count())}
    model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model


def letter_token_ids(tokenizer) -> list[int]:
    ids = []
    for letter in LETTERS:
        toks = tokenizer.encode(letter, add_special_tokens=False)
        ids.append(toks[0])
    assert len(set(ids)) == len(LETTERS), f"letter tokens collide: {ids}"
    return ids


def model_device(model):
    import torch

    for p in model.parameters():
        if p.device.type == "cuda":
            return p.device
    return torch.device("cpu")


def last_token_logits(model, inputs):
    """Next-token logits at the final prompt position, shape [batch, vocab].

    Uses logits_to_keep=1 so we never materialise [seq, vocab] logits."""
    try:
        out = model(**inputs, logits_to_keep=1, use_cache=False)
    except TypeError:
        out = model(**inputs, use_cache=False)
    return out.logits[:, -1, :]


def encode(processor, prompts: list[str], images: list, device):
    # Gemma 4 interprets a flat list as multiple images for a single prompt.
    if type(processor).__name__ in {"Gemma4Processor", "Gemma4UnifiedProcessor"}:
        images = [[image] for image in images]
    inputs = processor(text=prompts, images=images, padding=True, return_tensors="pt")
    return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}


def set_seed(seed: int):
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
