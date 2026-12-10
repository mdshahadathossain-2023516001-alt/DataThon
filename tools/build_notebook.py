"""Build notebooks/ruet_datathon_bangla_vqa.ipynb from the scripts in src/.

The notebook is self-contained: each script is embedded with %%writefile so
src/ stays the single source of truth. Run:  python tools/build_notebook.py

Variants for a specific Kaggle run override config values without editing the
committed notebook, e.g. a training-only run:
  python tools/build_notebook.py --out run/nb.ipynb --set RUN_TEST_INFERENCE=False
"""
import argparse
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
_ap = argparse.ArgumentParser()
_ap.add_argument("--out", default=os.path.join(ROOT, "notebooks", "ruet_datathon_bangla_vqa.ipynb"))
_ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config line")
ARGS = _ap.parse_args()
OUT = ARGS.out


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n").splitlines(keepends=True),
    }


cells = [
    md(
        """
# RUET CSE Fest 2k27 AI Datathon — Bengali Visual Multiple-Choice QA

**Task.** Each sample has an image, a Bengali question and 5 Bengali options (A–E); predict the correct letter.
Many questions need Bangladesh-specific cultural knowledge (landmarks, festivals, food, flora/fauna, history)
and reading Bengali text inside images.

**Approach (all compute runs in this Kaggle notebook, 2× Tesla T4):**
1. **Backbone:** open-weight `Qwen/Qwen2.5-VL-7B-Instruct`, loaded in 4-bit NF4 (vision tower kept fp16).
2. **Scoring, not generation:** we read the next-token logits of the letter tokens `A`–`E` and softmax over them.
3. **QLoRA fine-tuning** on the provided training set with a 5-way cross-entropy on those same letter logits
   and **random option-permutation augmentation** (label re-mapped) to remove position bias.
4. **Cyclic-permutation TTA:** at inference every option is shown in every position once (5 passes);
   probabilities are mapped back to the original order and averaged.
5. **Two GPUs in parallel:** the test set is sharded, one process per T4.

No external APIs are called. Internet is only used during setup to pip-install libraries and download the
open-weight checkpoint (allowed by Section 4 of the rulebook). For offline runs, attach the checkpoint as a
Kaggle dataset/model and point `MODEL_ID` at it.
"""
    ),
    md("## 1. Configuration"),
    code(
        """
import os, sys, glob, json, subprocess, time

MODEL_ID      = "Qwen/Qwen2.5-VL-7B-Instruct"  # or a local path to an attached checkpoint (offline)
MODEL_TYPE    = "qwen2_5_vl"  # config.json model_type of MODEL_ID, used to find an attached checkpoint
DATA_ROOT     = None        # None = auto-detect the competition data under /kaggle/input
WORK          = "/kaggle/working"
SRC           = f"{WORK}/src"
ADAPTER_DIR   = f"{WORK}/adapter"   # with DO_TRAIN=False an attached adapter dataset is found automatically
ADAPTER_SOURCE = None       # exact attached dataset/kernel slug to use for inference
INIT_ADAPTER_SOURCE = None  # exact attached dataset/kernel slug to continue training from
EXTRA_TRAIN_SOURCE = None   # attached dataset with extra labelled *.jsonl (e.g. pseudo-labelled test rows)
PRED_DIR      = f"{WORK}/preds"

RUN_ZERO_SHOT_VAL = True    # baseline accuracy of the untuned model on the held-out split
DO_TRAIN          = True    # QLoRA fine-tuning (single T4)
RUN_FT_VAL        = True    # fine-tuned model on the held-out split
FULL_TRAIN        = False   # True = also train on the validation split (use for the final submission)
RUN_TEST_INFERENCE = True   # predict the test set and write submission.csv (never auto-submits)
ZERO_SHOT_TEST     = False  # run test inference without an adapter
TRAIN_EPOCHS      = 2
TRAIN_HOURS       = 6.0     # wall-clock budget for training, leaves time for test inference
TRAIN_LR          = 1e-4
TRAIN_MAX_PIXELS  = None   # None = use MAX_PIXELS for training too
SHUFFLE_SEED      = None   # None = reuse SEED for training sample order
VAL_FRAC          = 0.10
SEED              = 42
TTA               = 5       # cyclic option shifts at inference (1..5)
BATCH_SIZE        = 4
INFERENCE_DTYPE   = "float16"
WIKI_INDEX        = None    # optional path to an attached offline Wikipedia index
GPUS_PER_MODEL    = 1       # 2 = one model split over both T4s (for models too large for one GPU)
MAX_PIXELS        = 512 * 28 * 28   # caps visual tokens (~512) per image
TRANSFORMERS_SPEC = "transformers>=4.51,<5"   # Qwen3.5 needs "transformers>=5.2"
MODEL_REVISION    = None   # optional Hugging Face checkpoint revision
OFFLINE           = False  # True = require local wheels and weights
SAVE_WHEELS       = False  # bundle the installed package versions for a later offline run

# Multi-model mode: when non-empty, val/test inference runs every member and averages their probabilities
# (equal weights). Each member: model_type (config.json), model_id (hub id or local path; an attached
# checkpoint with the same model_type is preferred), adapter (name of the attached dataset / notebook output
# holding adapter_config.json) and tta (cyclic shifts for this member).
ENSEMBLE = []

os.makedirs(SRC, exist_ok=True); os.makedirs(PRED_DIR, exist_ok=True); os.makedirs(f"{WORK}/logs", exist_ok=True)
"""
    ),
    md("## 2. Environment\nT4 GPUs support fp16 but not bf16 / FlashAttention-2, so the code uses fp16 + SDPA attention."),
    code(
        """
from packaging.requirements import Requirement
from packaging.utils import parse_wheel_filename

PKGS = [TRANSFORMERS_SPEC, "peft>=0.14", "accelerate>=1.3", "bitsandbytes>=0.45"]
# offline: install from an attached wheels folder (the output of the offline-wheels notebook) if there is one
transformers_versions = Requirement(TRANSFORMERS_SPEC).specifier
wheel_dirs = sorted({
    os.path.dirname(p)
    for p in glob.glob("/kaggle/input/**/transformers-*.whl", recursive=True)
    if parse_wheel_filename(os.path.basename(p))[1] in transformers_versions
})
if wheel_dirs:
    print("offline install from", wheel_dirs[0])
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", wheel_dirs[0], *PKGS], check=True)
elif OFFLINE:
    raise FileNotFoundError("Attach a compatible package wheel bundle.")
else:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *PKGS], check=True)
if SAVE_WHEELS:
    from importlib.metadata import distribution
    from packaging.utils import canonicalize_name
    # Preserve the accelerator-specific torch stack supplied by the Kaggle image.
    pending = [Requirement(package) for package in PKGS]
    visited, pinned = set(), {}
    while pending:
        package = pending.pop()
        name = canonicalize_name(package.name)
        key = (name, frozenset(package.extras))
        if key in visited or name in {"torch", "torchvision", "torchaudio"}:
            continue
        visited.add(key)
        installed = distribution(name)
        pinned[name] = f"{name}=={installed.version}"
        for child in map(Requirement, installed.requires or ()):
            if child.marker is None or any(child.marker.evaluate({"extra": extra})
                                           for extra in ("", *package.extras)):
                pending.append(child)
    subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--only-binary=:all:",
                    "--no-deps", "-d", f"{WORK}/wheels", *sorted(pinned.values())], check=True)
if OFFLINE:
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_HUB_KERNELS="NO")
import torch, transformers, peft
print("torch", torch.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__)
print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
"""
    ),
    md("## 3. Source code\nThe same files live in `src/` of the GitHub repository."),
]

for name in ["common.py", "train.py", "infer.py", "merge.py", "wiki_retrieval.py"]:
    with open(os.path.join(SRC, name), encoding="utf-8") as f:
        body = f.read()
    # %%writefile does not expand Python variables, so the path is literal (= SRC below)
    cells.append(code(f"%%writefile /kaggle/working/src/{name}\n" + body))

cells += [
    md("## 4. Data and checkpoint"),
    code(
        """
sys.path.insert(0, SRC)
import common as C
DATA_ROOT = C.find_data_root(DATA_ROOT)
train_all = C.load_jsonl(f"{DATA_ROOT}/train.jsonl"); test = C.load_jsonl(f"{DATA_ROOT}/test.jsonl")
tr, va = C.split_train_val(train_all, VAL_FRAC, SEED)
print("data:", DATA_ROOT, "| train", len(train_all), "-> fit", len(tr), "val", len(va), "| test", len(test))
from collections import Counter
print("answer distribution:", sorted(Counter(r["answer"] for r in train_all).items()))

if WIKI_INDEX:
    import shutil
    import tempfile

    wiki_cache = tempfile.TemporaryDirectory(prefix="ruet-wiki-")
    WIKI_INDEX = shutil.copyfile(WIKI_INDEX, os.path.join(wiki_cache.name, "bangla-wiki.sqlite"))
    print("Bengali Wikipedia index copied to local storage", flush=True)

def find_checkpoint(model_id, model_type):
    # local folder for a checkpoint: as given, else one attached under /kaggle/input with the same
    # config.json model_type (offline), else download it once (online)
    if os.path.isdir(model_id):
        return model_id
    attached = sorted(os.path.dirname(p) for p in glob.glob("/kaggle/input/**/config.json", recursive=True)
                      if _model_type(p) == model_type and os.path.exists(os.path.join(os.path.dirname(p), "preprocessor_config.json")))
    if len(attached) > 1:
        raise ValueError(f"Multiple attached {model_type} checkpoints: set the exact path for {model_id}")
    if attached:
        return attached[0]
    if OFFLINE:
        raise FileNotFoundError(f"No attached checkpoint for {model_id}")
    from huggingface_hub import snapshot_download   # online fallback: pre-download so parallel workers do not race
    return snapshot_download(model_id, revision=MODEL_REVISION)

def _model_type(cfg_path):
    try:
        return json.load(open(cfg_path)).get("model_type")
    except Exception:
        return None

def find_adapter(name=None):
    # folder of an attached adapter (adapter_config.json); name = the dataset / notebook-output name
    pat = f"/kaggle/input/**/{name}/**/adapter_config.json" if name else "/kaggle/input/**/adapter_config.json"
    found = sorted(glob.glob(pat, recursive=True))
    assert found, f"no adapter found for {name or 'this run'}: attach the adapter dataset or notebook output"
    return os.path.dirname(found[0])

if ENSEMBLE:
    for m in ENSEMBLE:
        m["model_dir"] = find_checkpoint(m["model_id"], m["model_type"])
        m["adapter_dir"] = find_adapter(m["adapter"])
        print(f"ensemble member {m['name']}: model {m['model_dir']} | adapter {m['adapter_dir']} | tta {m['tta']}")
else:
    MODEL_ID = find_checkpoint(MODEL_ID, MODEL_TYPE)
    print("model at", MODEL_ID)
    if ADAPTER_SOURCE:
        ADAPTER_DIR = find_adapter(ADAPTER_SOURCE)
    elif (RUN_FT_VAL or (RUN_TEST_INFERENCE and not ZERO_SHOT_TEST)) and not DO_TRAIN and not os.path.exists(f"{ADAPTER_DIR}/adapter_config.json"):
        ADAPTER_DIR = find_adapter()
    print("adapter dir:", ADAPTER_DIR)
"""
    ),
    code(
        """
def stream(cmd, env=None, log=None):
    \"\"\"Run a command, streaming its output to the notebook (and a log file).\"\"\"
    print("$", " ".join(cmd), flush=True)
    fh = open(log, "w") if log else None
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="")
        if fh: fh.write(line)
    rc = p.wait()
    if fh: fh.close()
    if rc != 0: raise RuntimeError(f"command failed ({rc})")

def run_sharded(args, tag, model_id=None, tta=None, out_dir=None):
    \"\"\"Run infer.py on disjoint shards in parallel: one process per GPU, or per GPU group.\"\"\"
    n_gpu = max(1, torch.cuda.device_count())
    per = max(1, min(GPUS_PER_MODEL, n_gpu))
    n = n_gpu // per
    extra = ["--device-map", "auto"] if per > 1 else []
    if WIKI_INDEX:
        extra += ["--wiki-index", WIKI_INDEX]
    procs = []
    for k in range(n):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(str(k * per + j) for j in range(per)))
        log = open(f"{WORK}/logs/{tag}_{k}.log", "w")
        cmd = [sys.executable, f"{SRC}/infer.py", "--model-id", model_id or MODEL_ID, "--data-root", DATA_ROOT,
               "--out-dir", out_dir or PRED_DIR, "--tta", str(tta or TTA), "--batch-size", str(BATCH_SIZE),
               "--dtype", INFERENCE_DTYPE,
               "--max-pixels", str(MAX_PIXELS), "--val-frac", str(VAL_FRAC), "--seed", str(SEED),
               "--shard", str(k), "--num-shards", str(n), *extra, *args]
        procs.append((subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log, k))
    t0 = time.time()
    while any(p.poll() is None for p, _, _ in procs):
        time.sleep(60)
        tails = []
        for _, log, k in procs:
            log.flush()
            lines = open(f"{WORK}/logs/{tag}_{k}.log").read().strip().splitlines()
            tails.append(lines[-1] if lines else "")
        print(f"[{(time.time()-t0)/60:.0f} min]", " || ".join(tails), flush=True)
    for p, log, k in procs:
        log.close()
        if p.returncode != 0:
            print(open(f"{WORK}/logs/{tag}_{k}.log").read()[-3000:])
            raise RuntimeError(f"shard {k} failed")
"""
    ),
    md("## 5. Zero-shot baseline on the held-out validation split"),
    code(
        """
if RUN_ZERO_SHOT_VAL:
    run_sharded(["--split", "val"], "zs_val")
    stream([sys.executable, f"{SRC}/merge.py", "--pred", f"{PRED_DIR}/zs_val_shard*.jsonl"])
"""
    ),
    md("## 6. QLoRA fine-tuning (GPU 0)"),
    code(
        """
if DO_TRAIN:
    cmd = [sys.executable, f"{SRC}/train.py", "--model-id", MODEL_ID, "--data-root", DATA_ROOT,
           "--out", ADAPTER_DIR, "--epochs", str(TRAIN_EPOCHS), "--time-budget-hours", str(TRAIN_HOURS),
           "--val-frac", str(VAL_FRAC), "--seed", str(SEED), "--lr", str(TRAIN_LR),
           "--max-pixels", str(TRAIN_MAX_PIXELS or MAX_PIXELS)]
    if INIT_ADAPTER_SOURCE:
        cmd += ["--init-adapter", find_adapter(INIT_ADAPTER_SOURCE)]
    if SHUFFLE_SEED is not None:
        cmd += ["--shuffle-seed", str(SHUFFLE_SEED)]
    if EXTRA_TRAIN_SOURCE:
        extra = sorted(glob.glob(f"/kaggle/input/**/{EXTRA_TRAIN_SOURCE}/**/*.jsonl", recursive=True))
        assert extra, f"no *.jsonl found in the attached {EXTRA_TRAIN_SOURCE}"
        for path in extra:
            cmd += ["--extra-jsonl", path]
    if FULL_TRAIN: cmd.append("--full-train")
    stream(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"), log=f"{WORK}/logs/train.log")
print(open(f"{ADAPTER_DIR}/train_config.json").read() if os.path.exists(f"{ADAPTER_DIR}/train_config.json") else "no train_config.json")
"""
    ),
    md("## 7. Fine-tuned model on the validation split\n(Not meaningful when `FULL_TRAIN=True`, because the split was trained on.)"),
    code(
        """
if RUN_FT_VAL and not ENSEMBLE and not FULL_TRAIN:
    run_sharded(["--split", "val", "--adapter", ADAPTER_DIR], "ft_val")
    stream([sys.executable, f"{SRC}/merge.py", "--pred", f"{PRED_DIR}/ft_val_shard*.jsonl"])
    if RUN_ZERO_SHOT_VAL:
        print("ensemble fine-tuned + zero-shot:")
        stream([sys.executable, f"{SRC}/merge.py", "--pred", f"{PRED_DIR}/ft_val_shard*.jsonl",
                "--pred", f"{PRED_DIR}/zs_val_shard*.jsonl", "--weights", "0.7", "0.3"])
"""
    ),
    md("## 8. Test inference and submission"),
    code(
        """
if RUN_TEST_INFERENCE and not ENSEMBLE:
    tag = "zs_test" if ZERO_SHOT_TEST else "ft_test"
    adapter_args = [] if ZERO_SHOT_TEST else ["--adapter", ADAPTER_DIR]
    run_sharded(["--split", "test", *adapter_args], tag)
    # row order = sample_submission.csv when present (competition rule), else test.jsonl
    sample_csv = f"{DATA_ROOT}/sample_submission.csv"
    order_args = ["--order-csv", sample_csv] if os.path.exists(sample_csv) else ["--order-jsonl", f"{DATA_ROOT}/test.jsonl"]
    stream([sys.executable, f"{SRC}/merge.py", "--pred", f"{PRED_DIR}/{tag}_shard*.jsonl",
            *order_args, "--out", f"{WORK}/submission.csv"])
    import pandas as pd
    sub = pd.read_csv(f"{WORK}/submission.csv")
    print(sub.shape, sub.answer.value_counts().to_dict())
elif not ENSEMBLE:
    print("RUN_TEST_INFERENCE=False: skipped test inference (training-only run)")
"""
    ),
    md("## 8b. Multi-model ensemble (only when `ENSEMBLE` is set)\nEach member predicts with its own checkpoint, "
       "adapter and number of shifts; the probabilities are averaged with equal weights."),
    code(
        """
if ENSEMBLE:
    splits = (["val"] if RUN_FT_VAL else []) + (["test"] if RUN_TEST_INFERENCE else [])
    t_start = time.time()
    for split in splits:
        for m in ENSEMBLE:
            t0 = time.time()
            out = f"{PRED_DIR}/{m['name']}"
            run_sharded(["--split", split, "--adapter", m["adapter_dir"]], f"{m['name']}_{split}",
                        model_id=m["model_dir"], tta=m["tta"], out_dir=out)
            print(f"{m['name']} {split}: {(time.time() - t0) / 60:.1f} min", flush=True)
            if split == "val":
                stream([sys.executable, f"{SRC}/merge.py", "--pred", f"{out}/ft_val_shard*.jsonl"])
        preds = [a for m in ENSEMBLE for a in ("--pred", f"{PRED_DIR}/{m['name']}/ft_{split}_shard*.jsonl")]
        cmd = [sys.executable, f"{SRC}/merge.py", *preds, "--weights", *["1"] * len(ENSEMBLE)]
        if split == "test":
            sample_csv = f"{DATA_ROOT}/sample_submission.csv"
            order_args = ["--order-csv", sample_csv] if os.path.exists(sample_csv) else ["--order-jsonl", f"{DATA_ROOT}/test.jsonl"]
            cmd += [*order_args, "--out", f"{WORK}/submission.csv"]
        print(f"ensemble {split}:"); stream(cmd)
    print(f"ensemble total {(time.time() - t_start) / 3600:.2f} h")
    if "test" in splits:
        import pandas as pd
        sub = pd.read_csv(f"{WORK}/submission.csv")
        print(sub.shape, sub.answer.value_counts().to_dict())
"""
    ),
    md(
        """
## 9. Hidden-test / organizer input

The same pipeline runs on any file in the organizer format (`id`, `image`, `question_bn`, `options_bn`):

```
python src/infer.py --model-id <ckpt> --adapter <adapter> --input-jsonl <file.jsonl> --image-root <dir> --shard 0 --num-shards 2
python src/merge.py --pred "<out-dir>/ft_custom_shard*.jsonl" --order-jsonl <file.jsonl> --out predictions.csv
```
"""
    ),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
for kv in ARGS.set:  # apply config overrides to the configuration cell
    key, value = kv.split("=", 1)
    cfg = next(c for c in cells if c["cell_type"] == "code" and any(l.startswith("MODEL_ID") for l in c["source"]))
    hits = [i for i, l in enumerate(cfg["source"]) if l.split("=")[0].strip() == key]
    if not hits:
        raise SystemExit(f"unknown config key: {key}")
    cfg["source"][hits[0]] = f"{key} = {value}  # overridden at build time\n"

os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("wrote", OUT, "with", len(cells), "cells")
