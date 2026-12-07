# CLAUDE.md

Guidance for Claude Code when working in this repository.

## Project

Solution for the **RUET CSE Fest 2k27 AI Datathon**: Bengali, culturally grounded visual multiple-choice QA.
Each sample has an image, a Bengali question (`question_bn`) and 5 Bengali options (`options_bn`). The task is to
predict the letter `A`–`E`. The submission CSV has the columns `id,answer`.

Pipeline: Qwen2.5-VL-7B-Instruct (4-bit NF4 language model, fp16 vision tower) plus a QLoRA adapter. It scores
the next-token logits of the letters A–E, then averages over 5 cyclic option shifts (TTA). Inference is sharded
across 2× T4 GPUs.

## Competition rules that constrain the code (do not break these)

- **All training and fine-tuning must run in Kaggle Notebooks** (2× Tesla T4, 16 GB each). Never train
  locally, on other clouds or on personal machines. Local work is limited to editing, syntax checks and
  CPU-only logic tests.
- **No external network APIs** in training or inference: no LLM, embedding or search APIs and no synthetic
  labelling services. Internet is allowed only at setup, to `pip install` libraries and download open-weight
  checkpoints.
- Inference must work **fully offline** and finish in **one 12 h session** for up to **10,000** hidden-test
  samples.
- **No hard-coded rules or predictions keyed by sample ID**, and no exploiting leakage or scoring defects.
  Predictions must come from the model.
- **Never commit organizer data** (`images/`, `*.jsonl`, `sample_submission.csv`). Redistribution is
  forbidden, and `.gitignore` already excludes these files.
- Cite every external model, dataset or code source in the README.

## Layout

```
src/common.py      data loading, deterministic stratified split, image resize, prompt, model loading, letter scoring
src/train.py       QLoRA training on one GPU (5-way CE on letter logits, option-permutation augmentation, time budget)
src/infer.py       sharded inference with cyclic TTA -> <out-dir>/{zs|ft}_{split|custom}_shard{k}.jsonl
src/merge.py       join shards / weighted ensemble -> submission.csv; prints accuracy when labels exist
                   (the notebook's ENSEMBLE list runs several fine-tuned models in one offline session)
tools/build_notebook.py                     regenerates the Kaggle notebook from src/
tools/error_analysis.py                     val error analysis by question type (analysis only, never used for predictions)
notebooks/ruet_datathon_bangla_vqa.ipynb    GENERATED, do not hand-edit
```

The raw data sits one level up (`../train.jsonl`, `../test.jsonl`, `../images/{train,test}/`). On Kaggle it is
under `/kaggle/input/...`. `common.find_data_root()` finds it automatically.

## Workflow

- **`src/` is the single source of truth.** After editing anything in `src/`, regenerate the notebook and
  commit both:
  ```
  python tools/build_notebook.py
  ```
- Local checks (no GPU or ML libraries needed):
  ```
  python -I -X utf8 -m py_compile src/*.py tools/*.py
  python -I -X utf8 src/merge.py --pred "<dir>/x_val_shard*.jsonl"
  ```
  On Windows, use `-X utf8`, because the Bengali text fails to print under the default cp1252 console.
- Heavy imports (`torch`, `transformers`, `peft`, `PIL`) stay **inside functions** in `common.py`, so the data
  and prompt logic can be tested without them.

## Invariants to preserve

- The train/val split comes from `split_train_val(records, val_frac=0.1, seed=42)` and must stay identical in
  `train.py` and `infer.py`. Change the arguments in both places or in neither.
- `perm[j]` = the index of the original option shown at position `j`. Training remaps the label with
  `perm.index(orig)`. Inference maps the probabilities back with `probs[perm[j]] += p[j]`. Keep these consistent.
- The training loss and inference must use the **same prompt** (`build_prompt`) and the **same letter
  tokens** (`letter_token_ids`).
- The adapter folder is a PEFT `save_pretrained` output. `train_config.json` inside it records the run.
- The order of submission rows comes from `--order-csv` (`sample_submission.csv`, the competition rule) or
  `--order-jsonl` (the test file). Every test id must appear exactly once.

## T4 / hardware notes

- The T4 has **no bf16 and no FlashAttention-2**: use `torch.float16` and `attn_implementation="sdpa"`.
- Keep the vision tower and `lm_head` out of 4-bit quantization (`llm_int8_skip_modules`).
- Keep the LoRA weights in fp32 with fp16 autocast plus `GradScaler`. Non-finite losses are skipped and counted.
- `MAX_PIXELS` (default `512*28*28`) caps the number of visual tokens. It is the main time and memory lever,
  together with `--batch-size`.
- LoRA targets only the language model. The regex excludes modules whose names contain `visual` or `vision`.
- Rough budget: about 3–4 h of training (2 epochs) plus about 2 h for test inference (5× TTA, 2 GPUs).

## Conventions

- Python 3.10+, standard library plus the HF stack only (see `requirements.txt`).
- Scripts take `argparse` flags with Kaggle-friendly defaults (`/kaggle/working/...`).
- Record experiment results (validation accuracy, public LB) in the README "Results" table. They feed the
  approach paper, which needs ablations, baselines and error analysis.
