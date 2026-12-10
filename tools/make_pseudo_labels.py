"""Pseudo-label confident test rows from an equal-weight ensemble of test predictions.

The output rows are test records (id, image, question_bn, options_bn) plus the ensemble's answer, for
`train.py --extra-jsonl`. With validation predictions of the same models, the script also prints the
ensemble's validation accuracy on rows above the same threshold, i.e. the expected label precision.

Example
  python tools/make_pseudo_labels.py --data-root .. --threshold 0.85 \
      --test "../q35/ft_test_shard*.jsonl" --test "../q3/ft_test_shard*.jsonl" \
      --val "../q35/ft_val_shard*.jsonl" --val "../q3/ft_val_shard*.jsonl" --out pseudo_test.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import common as C  # noqa: E402
from merge import read_run  # noqa: E402


def ensemble(runs: list[dict]) -> dict[str, list[float]]:
    ids = set(runs[0])
    for r in runs[1:]:
        assert set(r) == ids, "runs cover different ids"
    return {i: [sum(r[i]["probs"][k] for r in runs) / len(runs) for k in range(5)] for i in ids}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default=None)
    p.add_argument("--test", action="append", required=True, help="glob of test shard files, one per model")
    p.add_argument("--val", action="append", default=[], help="glob of val shard files, same models (optional)")
    p.add_argument("--threshold", type=float, default=0.85)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    if args.val:
        assert len(args.val) == len(args.test), "give val predictions for the same models as --test"
        val_runs = [read_run(g) for g in args.val]
        probs = ensemble(val_runs)
        sel = [i for i, pr in probs.items() if max(pr) >= args.threshold]
        hit = sum(C.LETTERS[max(range(5), key=probs[i].__getitem__)] == val_runs[0][i]["answer"] for i in sel)
        print(f"val: {len(sel)}/{len(probs)} rows >= {args.threshold}, precision {hit / max(1, len(sel)):.3f}")

    root = C.find_data_root(args.data_root)
    test = {r["id"]: r for r in C.load_jsonl(os.path.join(root, "test.jsonl"))}
    probs = ensemble([read_run(g) for g in args.test])
    assert set(probs) == set(test), "test predictions do not cover test.jsonl"
    rows = []
    for i in sorted(probs):
        pr = probs[i]
        k = max(range(5), key=pr.__getitem__)
        if pr[k] >= args.threshold:
            rec = test[i]
            assert os.path.isfile(os.path.join(root, rec["image"])), rec["image"]
            rows.append({"id": i, "image": rec["image"], "question_bn": rec["question_bn"],
                         "options_bn": rec["options_bn"], "answer": C.LETTERS[k], "confidence": round(pr[k], 4)})
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"test: wrote {len(rows)}/{len(test)} pseudo-labelled rows to {args.out}; "
          f"answers {sorted(Counter(r['answer'] for r in rows).items())}")


if __name__ == "__main__":
    main()
