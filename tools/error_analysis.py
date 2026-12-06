"""Error analysis of validation predictions, for the approach paper.

Compares runs (e.g. zero-shot vs fine-tuned) per question type, plus calibration
and prediction-letter bias. Question types come from a coarse keyword tagger on
the Bengali question text. It is used only for this analysis, never for predictions.

  python -I -X utf8 tools/error_analysis.py --run zs "<dir>/zs_val_shard*.jsonl" --run ft "<dir>/ft_val_shard*.jsonl"
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys
import unicodedata

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import common as C  # noqa: E402

# first matching rule wins
TYPE_RULES = [
    ("text in image (OCR)", ["লেখা", "লিখিত", "ব্যানার", "সাইনবোর্ড", "প্ল্যাকার্ড", "ফলক", "পোস্টার", "উল্লেখ"]),
    ("counting", ["কতজন", "কয়জন", "কতটি", "কয়টি", "সংখ্যা"]),
    ("colour", ["কোন রঙ", "কী রঙ", "রঙ কী", "কোন রং", "কী রং", "রং কী"]),
    ("Bangladesh / world knowledge", [
        "জেলা", "বিভাগ", "সালে", "নদী", "উৎসব", "ঋতু", "প্রতিষ্ঠ", "ঐতিহাসিক", "মন্ত্রণালয়", "বাহিনী",
        "স্থপতি", "নকশা", "পরিচিত", "তারিখ", "বিখ্যাত", "দেশের", "বাংলাদেশ", "নৃত্য", "ধর্ম", "তাৎপর্য",
        "কতবার", "অবস্থিত", "জাতীয়", "ঐতিহ্য", "শহর", "দিবস", "প্রতীক", "সংগঠন", "দল",
    ]),
]
OTHER = "visual scene / object / action"


def _norm(s: str) -> str:
    # Bengali letters such as "য়" exist both precomposed and as base + nukta
    return unicodedata.normalize("NFC", s)


def qtype(q: str) -> str:
    q = _norm(q)
    for name, keys in TYPE_RULES:
        if any(_norm(k) in q for k in keys):
            return name
    return OTHER


def load_preds(pattern: str) -> dict:
    out = {}
    for path in sorted(glob.glob(pattern)):
        for row in C.load_jsonl(path):
            out[row["id"]] = row["probs"]
    if not out:
        raise SystemExit(f"no predictions match {pattern}")
    return out


def argmax(p):
    return max(range(len(p)), key=p.__getitem__)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--run", nargs=2, action="append", metavar=("NAME", "GLOB"), required=True)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--examples", type=int, default=0, help="print N questions the last run gets wrong")
    args = ap.parse_args()

    root = C.find_data_root(args.data_root)
    _, val = C.split_train_val(C.load_jsonl(os.path.join(root, "train.jsonl")), args.val_frac, args.seed)
    runs = [(name, load_preds(g)) for name, g in args.run]
    for name, preds in runs:
        missing = [r["id"] for r in val if r["id"] not in preds]
        if missing:
            raise SystemExit(f"run {name}: {len(missing)} val ids missing")

    gold = {r["id"]: C.LETTERS.index(r["answer"]) for r in val}
    types = {r["id"]: qtype(r["question_bn"]) for r in val}
    correct = {name: {i: argmax(p[i]) == gold[i] for i in gold} for name, p in runs}

    names = [n for n, _ in runs]
    print("### Accuracy by question type\n")
    print("| question type | n | " + " | ".join(names) + " |")
    print("|---|---|" + "---|" * len(names))
    order = [n for n, _ in TYPE_RULES] + [OTHER]
    for t in order + ["all"]:
        ids = [i for i in gold if t == "all" or types[i] == t]
        if not ids:
            continue
        cells = [f"{100 * sum(correct[n][i] for i in ids) / len(ids):.1f}%" for n in names]
        label = f"**{t}**" if t == "all" else t
        print(f"| {label} | {len(ids)} | " + " | ".join(cells) + " |")

    for name, pattern in args.run:  # TTA ablation when per-shift probabilities were saved
        rows = {r["id"]: r for path in sorted(glob.glob(pattern)) for r in C.load_jsonl(path)}
        if all(rows[i].get("shift_probs") for i in gold):
            k_max = min(len(rows[i]["shift_probs"]) for i in gold)
            accs = []
            for k in range(1, k_max + 1):
                hit = sum(argmax([sum(sp[j] for sp in rows[i]["shift_probs"][:k]) for j in range(5)]) == gold[i]
                          for i in gold)
                accs.append(f"{k}: {100 * hit / len(gold):.1f}%")
            print(f"\nTTA ablation `{name}` (number of cyclic shifts: accuracy): " + ", ".join(accs))

    if len(runs) >= 2:
        a, b = names[0], names[-1]
        fixed = sum(not correct[a][i] and correct[b][i] for i in gold)
        broke = sum(correct[a][i] and not correct[b][i] for i in gold)
        both = sum(not correct[a][i] and not correct[b][i] for i in gold)
        print(f"\n{b} vs {a}: fixed {fixed}, broke {broke}, both wrong {both} (of {len(gold)})")

    name, preds = runs[-1]
    print(f"\n### Calibration of `{name}` (top-option probability)\n")
    print("| confidence | n | accuracy |")
    print("|---|---|---|")
    bins = [(0.0, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 0.95), (0.95, 1.01)]
    for lo, hi in bins:
        ids = [i for i in gold if lo <= max(preds[i]) < hi]
        if ids:
            acc = sum(correct[name][i] for i in ids) / len(ids)
            print(f"| {lo:.2f}–{min(hi, 1.0):.2f} | {len(ids)} | {100 * acc:.1f}% |")

    print(f"\n### Predicted vs true letter counts (`{name}`)\n")
    pc = collections.Counter(C.LETTERS[argmax(preds[i])] for i in gold)
    gc = collections.Counter(C.LETTERS[gold[i]] for i in gold)
    print("| letter | " + " | ".join(C.LETTERS) + " |")
    print("|---|" + "---|" * 5)
    print("| predicted | " + " | ".join(str(pc[l]) for l in C.LETTERS) + " |")
    print("| true | " + " | ".join(str(gc[l]) for l in C.LETTERS) + " |")

    if args.examples:
        print(f"\n### Questions `{name}` gets wrong (first {args.examples})\n")
        shown = 0
        for r in val:
            if not correct[name][r["id"]]:
                p = preds[r["id"]]
                print(f"- [{types[r['id']]}] {r['question_bn']} | pred {r['options_bn'][argmax(p)]} "
                      f"({max(p):.2f}) | gold {r['options_bn'][gold[r['id']]]}")
                shown += 1
                if shown >= args.examples:
                    break


if __name__ == "__main__":
    main()
