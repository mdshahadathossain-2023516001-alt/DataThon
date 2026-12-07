"""Combine per-GPU shard predictions (optionally ensembling several runs) and
write a Kaggle submission (id,answer). Reports accuracy when labels exist.

Example
  python merge.py --pred "preds/ft_test_shard*.jsonl" --order-csv sample_submission.csv --out submission.csv
  python merge.py --pred "preds/ft_val_shard*.jsonl" --pred "preds/zs_val_shard*.jsonl" --weights 0.7 0.3
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def read_run(pattern: str) -> dict[str, dict]:
    rows = {}
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(pattern)
    for fn in files:
        for r in C.load_jsonl(fn):
            rows[r["id"]] = r
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred", action="append", required=True, help="glob of shard files (repeatable)")
    p.add_argument("--weights", type=float, nargs="*", default=None)
    p.add_argument("--order-csv", default=None,
                   help="sample_submission.csv: write rows in its id order (takes precedence over --order-jsonl)")
    p.add_argument("--order-jsonl", default=None, help="write rows in this file's order (default: sorted ids)")
    p.add_argument("--out", default=None, help="submission CSV path")
    args = p.parse_args()

    runs = [read_run(g) for g in args.pred]
    weights = args.weights or [1.0] * len(runs)
    assert len(weights) == len(runs)
    ids = set(runs[0])
    for r in runs[1:]:
        assert set(r) == ids, "runs cover different ids"
    if args.order_csv:
        with open(args.order_csv, newline="", encoding="utf-8-sig") as f:
            order = [row["id"] for row in csv.DictReader(f)]
        assert set(order) == ids, "prediction ids do not match --order-csv"
    elif args.order_jsonl:
        order = [r["id"] for r in C.load_jsonl(args.order_jsonl)]
        assert set(order) == ids, "prediction ids do not match --order-jsonl"
    else:
        order = sorted(ids)

    preds, correct, labelled = {}, 0, 0
    for i in order:
        agg = [0.0] * 5
        for w, run in zip(weights, runs):
            for k, v in enumerate(run[i]["probs"]):
                agg[k] += w * v
        pred = C.LETTERS[max(range(5), key=lambda k: agg[k])]
        preds[i] = pred
        ans = runs[0][i].get("answer")
        if ans:
            labelled += 1
            correct += pred == ans
    if labelled:
        print(f"accuracy = {correct / labelled:.4f} ({correct}/{labelled})")
    if args.out:
        # submission rules: header id,answer; one row per test id, in order; uppercase A-E only
        assert len(order) == len(set(order)), "duplicate ids in the row order"
        assert all(preds[i] in C.LETTERS for i in order)
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "answer"])
            for i in order:
                w.writerow([i, preds[i]])
        print(f"wrote {args.out} ({len(order)} rows)")


if __name__ == "__main__":
    main()
