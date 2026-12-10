"""Offline inference: option-letter scoring with cyclic-permutation TTA.

For every sample and every cyclic shift s of the 5 options, the model is shown
the shifted option list and we read the softmax over the letter tokens A-E at
the answer position. Probabilities are mapped back to the original option
order and averaged. Using all 5 shifts puts every option in every position
once, which cancels the model's letter/position bias.

Runs on a single GPU; launch one process per GPU with --shard k --num-shards N
(CUDA_VISIBLE_DEVICES=k) and combine with merge.py. Models too large for one T4
(e.g. 32B in 4-bit) use --device-map auto to spread one process over both GPUs.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", default=C.DEFAULT_MODEL_ID)
    p.add_argument("--adapter", default=None, help="LoRA adapter folder (omit for zero-shot)")
    p.add_argument("--quant", default="4bit", choices=["4bit", "none"])
    p.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    p.add_argument("--device-map", default=None, help="'auto' = split one model over all visible GPUs")
    p.add_argument("--data-root", default=None)
    p.add_argument("--split", default="test", choices=["test", "val", "train"])
    p.add_argument("--input-jsonl", default=None, help="custom input file (organizer format); overrides --split")
    p.add_argument("--image-root", default=None, help="folder that image paths are relative to")
    p.add_argument("--wiki-index", help="optional local Bengali Wikipedia SQLite index")
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tta", type=int, default=5, help="number of cyclic option shifts (1-5)")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-pixels", type=int, default=512 * 28 * 28)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=0, help="debug: only the first N samples")
    p.add_argument("--out-dir", default="/kaggle/working/preds")
    return p.parse_args()


def get_records(args, root):
    if args.input_jsonl:
        return C.load_jsonl(args.input_jsonl)
    if args.split == "test":
        return C.load_jsonl(os.path.join(root, "test.jsonl"))
    train, val = C.split_train_val(C.load_jsonl(os.path.join(root, "train.jsonl")), args.val_frac, args.seed)
    return val if args.split == "val" else train


def main():
    args = parse_args()
    import torch

    t0 = time.time()
    if args.input_jsonl:
        root = args.image_root or os.path.dirname(os.path.abspath(args.input_jsonl))
    else:
        root = C.find_data_root(args.data_root)
    image_root = args.image_root or root
    records = get_records(args, root)
    if args.limit:
        records = records[: args.limit]
    records = C.shard(records, args.shard, args.num_shards)
    print(f"shard {args.shard}/{args.num_shards}: {len(records)} samples, tta={args.tta}", flush=True)

    processor = C.load_processor(args.model_id)
    model = C.load_model(args.model_id, quant=args.quant, adapter=args.adapter,
                         device_map=args.device_map, dtype=args.dtype)
    letter_ids = C.letter_token_ids(processor.tokenizer)
    device = C.model_device(model)
    wiki = None
    if args.wiki_index:
        from wiki_retrieval import WikiIndex

        wiki = WikiIndex(args.wiki_index)

    shifts = list(range(max(1, min(5, args.tta))))
    # work items: (record index, shift)
    jobs = [(i, s) for i in range(len(records)) for s in shifts]
    probs = [[0.0] * 5 for _ in records]
    shift_probs: list[dict] = [{} for _ in records]  # per-shift probabilities, original option order
    counts = [0] * len(records)
    img_cache: dict[int, object] = {}
    context = ""
    n_nan = 0

    os.makedirs(args.out_dir, exist_ok=True)
    tag = "zs" if not args.adapter else "ft"
    out_path = os.path.join(args.out_dir, f"{tag}_{args.input_jsonl and 'custom' or args.split}_shard{args.shard}.jsonl")

    with torch.inference_mode():
        for b in range(0, len(jobs), args.batch_size):
            batch = jobs[b : b + args.batch_size]
            prompts, images = [], []
            for i, s in batch:
                rec = records[i]
                if i not in img_cache:
                    if wiki:
                        context = wiki.context(rec["question_bn"], rec["options_bn"])
                    try:
                        img_cache = {i: C.load_image(os.path.join(image_root, rec["image"]), args.max_pixels)}
                    except Exception as e:
                        print(f"bad image {rec['id']}: {e}", flush=True)
                        from PIL import Image

                        img_cache = {i: Image.new("RGB", (448, 448), "white")}
                perm = C.cyclic_perm(s)
                options = C.permute_options(rec["options_bn"], perm)
                prompts.append(C.build_prompt(processor, rec["question_bn"], options, context))
                images.append(img_cache[i])
            inputs = C.encode(processor, prompts, images, device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=args.dtype == "float16"):
                logits = C.last_token_logits(model, inputs)[:, letter_ids].float()
            p = torch.softmax(logits, dim=-1).cpu().tolist()
            for (i, s), row in zip(batch, p):
                if any(x != x for x in row):  # NaN guard (fp16 overflow) -> uninformative
                    n_nan += 1
                    row = [0.2] * 5
                perm = C.cyclic_perm(s)
                orig = [0.0] * 5
                for j in range(5):
                    orig[perm[j]] = row[j]
                    probs[i][perm[j]] += row[j]
                shift_probs[i][s] = [round(x, 6) for x in orig]
                counts[i] += 1
            done = b + len(batch)
            if n_nan == done and done >= min(8, len(jobs)):
                raise FloatingPointError(f"All of the first {done} predictions were non-finite ({args.dtype}).")
            if (done // args.batch_size) % 50 == 0 or done == len(jobs):
                el = time.time() - t0
                print(f"[shard {args.shard}] {done}/{len(jobs)} jobs, {el / 60:.1f} min, nan={n_nan}", flush=True)

    with open(out_path, "w", encoding="utf-8") as f:
        for rec, pr, c, sp in zip(records, probs, counts, shift_probs):
            pr = [x / max(1, c) for x in pr]
            row = {"id": rec["id"], "probs": pr, "pred": C.LETTERS[max(range(5), key=lambda k: pr[k])],
                   "shift_probs": [sp[s] for s in sorted(sp)]}
            if "answer" in rec:
                row["answer"] = rec["answer"]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {out_path} in {(time.time() - t0) / 60:.1f} min (nan rows: {n_nan})", flush=True)


if __name__ == "__main__":
    main()
