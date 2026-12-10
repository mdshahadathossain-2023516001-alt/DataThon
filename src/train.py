"""QLoRA fine-tuning of a VLM for Bengali visual multiple-choice QA.

Runs on ONE Tesla T4 (16 GB) inside a Kaggle notebook, as the rulebook requires.

Key choices
* 4-bit NF4 language model + LoRA on its attention/MLP projections; the vision
  tower is frozen and kept in fp16.
* Loss = 5-way cross-entropy over the logits of the letter tokens A-E at the
  answer position. This is exactly the quantity used at inference time.
* Option-permutation augmentation: every time a sample is seen its 5 options are
  shuffled (label remapped), so the model cannot learn a position prior and the
  effective training set is much larger.
* A wall-clock budget makes the run stop cleanly (and still save the adapter)
  before Kaggle's 12 h session limit.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", default=C.DEFAULT_MODEL_ID)
    p.add_argument("--data-root", default=None)
    p.add_argument("--out", default="/kaggle/working/adapter")
    p.add_argument("--init-adapter", help="start from a PEFT adapter with a compatible training split")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--max-pixels", type=int, default=512 * 28 * 28)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--full-train", action="store_true", help="also train on the validation split")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shuffle-seed", type=int, help="override the training order and option shuffle seed")
    p.add_argument("--extra-jsonl", action="append", default=[],
                   help="extra labelled records (organizer format + answer, image paths relative to the data "
                        "root), e.g. pseudo-labelled test rows; appended to the training split only (repeatable)")
    p.add_argument("--time-budget-hours", type=float, default=8.5)
    p.add_argument("--max-steps", type=int, default=0, help="debug: stop after N optimizer steps")
    p.add_argument("--log-every", type=int, default=20)
    return p.parse_args()


def load_training_data(args):
    """Training and held-out records. Extra records never touch the validation split."""
    root = C.find_data_root(args.data_root)
    records = C.load_jsonl(os.path.join(root, "train.jsonl"))
    train, val = C.split_train_val(records, args.val_frac, args.seed)
    extra_counts = {}
    held_out = {r["id"] for r in val}
    for path in args.extra_jsonl:
        rows = C.load_jsonl(path)
        for r in rows:
            assert r.get("answer") in C.LETTERS and len(r["options_bn"]) == 5, f"bad extra record {r.get('id')}"
            assert r["id"] not in held_out, f"extra record {r['id']} is in the validation split"
        train = train + rows
        extra_counts[os.path.basename(path)] = len(rows)
    return root, train, val, extra_counts


def main():
    args = parse_args()
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model

    C.set_seed(args.seed)
    t0 = time.time()
    root, train, val, extra_counts = load_training_data(args)
    if args.init_adapter and not args.full_train:
        with open(os.path.join(args.init_adapter, "train_config.json"), encoding="utf-8") as f:
            previous = json.load(f)
        if previous.get("full_train") is not False or (
            previous.get("seed"), previous.get("val_frac")
        ) != (args.seed, args.val_frac):
            raise ValueError("The initial adapter must use the same held-out validation split.")
    if args.full_train:
        train = train + val
    print(f"data root={root} train={len(train)} val={len(val)} full_train={args.full_train} extra={extra_counts}", flush=True)

    processor = C.load_processor(args.model_id)
    model = C.load_model(args.model_id, quant="4bit")
    letter_ids = C.letter_token_ids(processor.tokenizer)
    device = C.model_device(model)

    for p in model.parameters():
        p.requires_grad_(False)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        # language-model projections only (the vision tower has its own *_proj layers);
        # in_proj*/out_proj are the linear-attention (Gated DeltaNet) layers of Qwen3.5
        target_modules=r"^(?!.*(visual|vision)).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj"
        r"|in_proj\w*|out_proj)$",
    )
    if args.init_adapter:
        print(f"continuing from {args.init_adapter} with a fresh optimizer", flush=True)
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    trainable = [p for p in model.parameters() if p.requires_grad]
    for p in trainable:  # keep adapter weights in fp32 for a stable fp16-autocast run
        p.data = p.data.float()
    optim = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")

    samples_total = int(math.ceil(len(train) * args.epochs))
    total_steps = max(1, samples_total // args.grad_accum)
    warmup = max(1, int(total_steps * args.warmup_ratio))

    def lr_at(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return args.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    rng = random.Random(args.shuffle_seed if args.shuffle_seed is not None else args.seed)
    order = []
    while len(order) < samples_total:
        ep = list(range(len(train)))
        rng.shuffle(ep)
        order += ep
    order = order[:samples_total]

    model.train()
    budget = args.time_budget_hours * 3600
    step, seen, run_loss, run_acc, n_run, skipped = 0, 0, 0.0, 0.0, 0, 0
    optim.zero_grad(set_to_none=True)
    for i, idx in enumerate(order):
        rec = train[idx]
        perm = list(range(5))
        rng.shuffle(perm)
        options = C.permute_options(rec["options_bn"], perm)
        label = perm.index(C.LETTERS.index(rec["answer"]))
        try:
            img = C.load_image(os.path.join(root, rec["image"]), args.max_pixels)
        except Exception as e:  # corrupt image: skip
            print(f"skip {rec['id']}: {e}", flush=True)
            continue
        prompt = C.build_prompt(processor, rec["question_bn"], options)
        inputs = C.encode(processor, [prompt], [img], device)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = C.last_token_logits(model, inputs)[:, letter_ids].float()
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([label], device=logits.device))
        if not torch.isfinite(loss):
            skipped += 1
            continue
        scaler.scale(loss / args.grad_accum).backward()
        seen += 1
        run_loss += loss.item()
        run_acc += float(logits.argmax(-1).item() == label)
        n_run += 1

        if seen % args.grad_accum == 0:
            for g in optim.param_groups:
                g["lr"] = lr_at(step)
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optim)
            scaler.update()
            optim.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0:
                el = time.time() - t0
                print(
                    f"step {step}/{total_steps} sample {i + 1}/{samples_total} "
                    f"loss {run_loss / n_run:.4f} acc {run_acc / n_run:.3f} lr {lr_at(step):.2e} "
                    f"skipped {skipped} elapsed {el / 60:.1f}m",
                    flush=True,
                )
                run_loss, run_acc, n_run = 0.0, 0.0, 0
            if args.max_steps and step >= args.max_steps:
                print("max-steps reached", flush=True)
                break
            if time.time() - t0 > budget:
                print("time budget reached, stopping early", flush=True)
                break

    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    with open(os.path.join(args.out, "train_config.json"), "w") as f:
        json.dump(
            {**vars(args), "optimizer_steps": step, "samples_seen": seen, "skipped_nan": skipped,
             "train_size": len(train), "val_size": len(val), "extra_records": extra_counts, "minutes": (time.time() - t0) / 60},
            f, indent=2,
        )
    print(f"saved adapter to {args.out} after {step} steps ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
