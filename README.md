# RUET CSE Fest 2k27 AI Datathon — Bengali Visual Multiple-Choice QA

Solution for the RUET CSE Fest 2k27 AI Datathon (online qualifier on Kaggle).

The current best public score is **0.767983** (submission `59629901`). The [v2 handoff](HANDOFF_V2.md)
records the ensemble settings, inputs and Kaggle runs.

## Task

Each sample is an image, a Bengali question (`question_bn`) and five Bengali options (`options_bn`, A–E).
Predict the correct letter. Submission format: `id,answer`.

| split | samples | labels |
|---|---|---|
| train | 2,976 | A 642 · B 618 · C 600 · D 604 · E 512 |
| test | 3,947 | — |

Questions mix visual recognition (what is the person doing, what colour is the bucket), OCR of Bengali text
in the image (what is written on the placard), and Bangladesh-specific knowledge (who designed this monument,
which district is known for this fruit, which full-moon festival is this procession for). About 355 test
questions share their wording with a training question, but the images and answers differ.

## Approach

```
image ─┐
       ├─► Qwen2.5-VL-7B-Instruct (4-bit NF4 LLM + fp16 vision tower) + LoRA ─► logits of "A".."E" ─► softmax
prompt ┘        (Bengali question + lettered options + instruction)
          × 5 cyclic option shifts (TTA), mapped back to original order and averaged ─► argmax
```

1. **Backbone.** Open-weight `Qwen/Qwen2.5-VL-7B-Instruct`, chosen for strong OCR and multilingual ability.
   On a T4 it is loaded in 4-bit NF4 (vision tower and `lm_head` stay fp16), fp16 compute, SDPA attention
   (T4 has no bf16 or FlashAttention-2).
2. **Letter scoring instead of generation.** One forward pass per prompt; we read the next-token logits of the
   five letter tokens and softmax over them. No parsing failures, and we get calibrated probabilities for
   ensembling.
3. **QLoRA fine-tuning** (`src/train.py`): LoRA r=16, α=32 on all language-model attention and MLP
   projections. The vision encoder is frozen. The loss is a 5-way cross-entropy over the same letter logits used
   at inference. Optimiser: AdamW at lr 1e-4 with cosine decay and 5% warm-up, effective batch 8, 2 epochs,
   fp16 autocast with gradient scaling, and gradient checkpointing.
4. **Option-permutation augmentation.** Every time a training sample is drawn its options are shuffled and the
   label is remapped. This removes the position prior (E is the rarest answer in train) and multiplies the
   effective data.
5. **Cyclic-permutation TTA** (`src/infer.py`). Each sample is scored 5 times, with every option shown once in
   every position. This cancels the model's letter bias.
6. **Two-GPU sharding.** One inference process per T4 on disjoint shards; `src/merge.py` joins them, can
   ensemble runs (for example fine-tuned plus zero-shot), and prints accuracy when labels exist.
7. **Image budget.** Images are resized to at most `512·28·28` pixels (about 512 visual tokens). This bounds
   time and memory for the 10k-sample hidden test.

Validation is a deterministic, label-stratified 10% hold-out of `train.jsonl` (seed 42), identical in every
script. `FULL_TRAIN=True` retrains on all 2,976 samples for the final submission.

## Rule compliance (Rulebook §4–§6)

- All training and inference run in a **Kaggle notebook on 2× Tesla T4**. Nothing was trained on a
  personal machine.
- **No external APIs** (no LLM, embedding or search calls) at any stage. Internet is used only during setup to
  `pip install` standard libraries and download the open-weight checkpoint from the Hugging Face Hub.
- Inference runs **fully offline** (Internet off). Attach three inputs and the notebook finds them
  automatically:
  - the checkpoint `qwen-lm/qwen2.5-vl/transformers/7b-instruct` from Kaggle Models;
  - the trained adapter, published as a private Kaggle dataset;
  - a wheels folder for `transformers`, `peft`, `accelerate` and `bitsandbytes`, built by a small CPU
    notebook with `pip download`, so the pip install step works without internet.

  Verified: a run with Internet off, using only these attached inputs, reproduces the validation score
  exactly (70.7%, 210/297). The Kaggle Models copy of the 7B checkpoint is a pre-release snapshot whose
  `preprocessor_config.json` names a class transformers never shipped (`Qwen2_5_VLImageProcessor`);
  `common.load_processor` fixes the name in a temporary copy of the small config files.
- No hand-labelling, ID-based rules or leakage exploitation. Predictions come only from the model.
- The organizer dataset is **not** committed to this repository (`.gitignore`), as §4 forbids redistribution.
- Estimated budget for one session: about 3–4 h training plus about 2 h for test inference with 5× TTA on two
  GPUs. This is under the 12 h limit, and a wall-clock guard (`--time-budget-hours`) stops training early and
  still saves the adapter.

## Repository layout

```
src/common.py      data loading, deterministic split, image resizing, prompt, model loading, letter scoring
src/train.py       QLoRA fine-tuning (single T4)
src/infer.py       sharded inference with cyclic TTA -> per-sample probabilities (jsonl)
src/merge.py       merge shards / ensemble runs -> submission.csv (+ accuracy if labelled)
src/wiki_retrieval.py    offline Bengali Wikipedia index and passage retrieval
tools/build_notebook.py   regenerates the Kaggle notebook from src/
tools/error_analysis.py   per-question-type accuracy, calibration and letter bias on validation predictions
notebooks/ruet_datathon_bangla_vqa.ipynb   end-to-end Kaggle notebook
notebooks/reproduction/                  source snapshots for the Wikipedia ensemble and calibration
```

## Reproduce on Kaggle

1. Create a Kaggle notebook and attach the competition data. Set **Accelerator: GPU T4 ×2** and turn
   **Internet on** for setup.
2. Upload `notebooks/ruet_datathon_bangla_vqa.ipynb` (File → Import Notebook) and **Run All**.
3. The notebook runs, in order: the zero-shot validation baseline, QLoRA training, fine-tuned validation, and
   test inference. It writes `/kaggle/working/submission.csv`.
4. Save the output `adapter/` folder as a Kaggle dataset. In later sessions, attach it and set
   `DO_TRAIN=False` to skip training. The notebook finds the attached adapter on its own.
5. For a fully offline run, also attach the Qwen2.5-VL-7B-Instruct Kaggle Model and the wheels folder,
   then turn **Internet off**. The notebook uses attached copies when it finds them and only falls back
   to downloading when they are missing.
6. Final offline ensemble: set `ENSEMBLE` to the three fine-tuned models (2 shifts each) and
   `TRANSFORMERS_SPEC="transformers==5.27.0"`. Attach the Qwen3-VL-8B and Qwen2.5-VL-7B Kaggle Models, the
   Qwen3.5-9B checkpoint mirror, transformers-5 wheels and the three adapters. Then turn **Internet off**.

To continue an adapter, attach a private Kaggle input containing `adapter_config.json`, adapter weights,
and `train_config.json`. Set `INIT_ADAPTER_SOURCE` to its slug and pin the backbone with `MODEL_REVISION`
or an exact attached checkpoint path. The trainer uses a fresh optimizer and checks that the starting adapter
used the same hold-out split. Adjust `TRAIN_LR`, `TRAIN_EPOCHS`, and `TRAIN_MAX_PIXELS` for the continuation.
Set `OFFLINE=True` for offline inference with attached wheels and weights.

Command-line equivalent (inside Kaggle):

```bash
python src/train.py --out /kaggle/working/adapter --epochs 2
CUDA_VISIBLE_DEVICES=0 python src/infer.py --split test --adapter /kaggle/working/adapter --shard 0 --num-shards 2 &
CUDA_VISIBLE_DEVICES=1 python src/infer.py --split test --adapter /kaggle/working/adapter --shard 1 --num-shards 2 &
wait
python src/merge.py --pred "/kaggle/working/preds/ft_test_shard*.jsonl" --order-csv <data>/sample_submission.csv --out submission.csv
```

Hidden test or any organizer-format file:

```bash
python src/infer.py --model-id <local-ckpt> --adapter <adapter> --input-jsonl hidden.jsonl --image-root <dir> --shard 0 --num-shards 1
python src/merge.py --pred "/kaggle/working/preds/ft_custom_shard*.jsonl" --order-jsonl hidden.jsonl --out predictions.csv
```

## Results

| run | val acc (297 held-out) | public LB |
|---|---|---|
| Zero-shot Qwen2.5-VL-7B + 5× TTA | 56.9% (169/297) | — |
| **QLoRA fine-tuned + 5× TTA** | **70.7% (210/297)** | **0.6854** |
| Fine-tuned + zero-shot ensemble (0.7/0.3) | 70.0% (208/297) | — |
| Fine-tuned, fully offline (Internet off, attached checkpoint) | 70.7% (210/297) | — |
| Zero-shot Qwen2.5-VL-32B (4-bit, split over 2× T4) + 3× TTA | 64.3% (191/297) | — |
| **QLoRA fine-tuned Qwen3-VL-8B + 5× TTA** | **74.1% (220/297)** | **0.7062** |
| Zero-shot Qwen3.5-9B (4-bit, thinking off) + 5× TTA | 67.7% (201/297) | — |
| **QLoRA fine-tuned Qwen3.5-9B + 5× TTA** | **76.1% (226/297)** | — |
| **Ensemble: Qwen3.5-9B FT + Qwen3-VL-8B FT + Qwen2.5-VL-7B FT, equal weights** | **77.4% (230/297)** | **0.7665** |
| **Ensemble: Qwen3-VL-8B FT 0.7 + Qwen2.5-VL-7B FT 0.3** | **75.4% (224/297)** | **0.7224** |
| Zero-shot Qwen3.8-27B, 4-bit across two T4s, two shifts | 68.7% (204/297) | — |
| Ensemble with Qwen3.8-27B in the Qwen2.5 slot, one shift for Qwen3.8 | 76.8% (228/297) | — |
| Qwen3.5-9B continued training, one epoch from the existing adapter | 72.1% (214/297) | — |
| Ensemble with the continued Qwen3.5-9B adapter | 76.8% (228/297) | — |
| Regularized ensemble calibration, evaluated with five held-out folds | 77.1% (229/297) | — |
| Ensemble with high-resolution inference on the continued Qwen3.5 adapter | 75.8% (225/297) | — |
| Ensemble with 1,024-token image budget on the original Qwen3.5 adapter, two shifts | 76.8% (228/297) | — |
| Gemma 4 12B zero-shot, NF4 weights and FP32 arithmetic | 60.3% (179/297) | — |
| Qwen3.5 with Wikipedia retrieval, two shifts | 70.0% (208/297) | — |
| Ensemble with Wikipedia Qwen3.5 in place of the original Qwen3.5 | 76.4% (227/297) | — |
| **Ensemble averaging the original and Wikipedia Qwen3.5 views at equal weight in one slot** | **77.8% (231/297)** | **0.767983** |

The initial Gemma 4 12B offline experiment produced non-finite scores on all 594 passes. Its predictions are
excluded from model comparisons. Inference can select FP32 compute and now stops early if its first predictions
are all non-finite.

The optional Wikipedia experiment indexes a pre-competition Bengali Wikipedia snapshot in SQLite FTS5 inside
Kaggle. Each prompt retrieves short passages from the question and options automatically. The same retrieved
text is used for both cyclic shifts. The indexed records retain article URLs and revision IDs for attribution.
The evaluation compares replacement and averaging against the original held-out ensemble.

Training run (Kaggle, one T4): 2 epochs on 2,679 samples, 669 optimizer steps in 339 min, no non-finite losses.
Inference on the 297 validation samples with 5× TTA takes about 15 min per shard on 2× T4 (about 1.2 s per
forward pass). Fine-tuning adds +13.8 points over zero-shot. Adding the zero-shot model to an ensemble does
not help, so the fine-tuned model alone is the default for the test set. Test inference for 3,947 samples (5× TTA, 2× T4)
took 198 min. The public leaderboard score (0.6854) is within 2.2 points of validation accuracy, so the
297-sample hold-out is a reliable proxy.

**Qwen3-VL-8B** (same recipe, `MODEL_TYPE=qwen3_vl`): the 5.5 h budget stopped training at step 631 of 669
(330 min, no non-finite losses). Validation inference took 14 min and test inference 183 min on 2× T4. It beats
Qwen2.5-VL-7B on reading text in the image (82.0% vs 76.0%) and on Bangladesh knowledge (62.1% vs 53.4%). The two
models make different mistakes (Qwen3 fixes 37 and breaks 27 of Qwen2.5's answers), so averaging their
probabilities helps: weights 0.6–0.9 on Qwen3 all score 220–224/297, best at 0.7. Averaging log-probabilities
instead scored 1–2 samples higher at every weight, which is within noise on 297 samples. On the public
leaderboard the ensemble scored 0.7224, up from 0.6854 for Qwen2.5-VL-7B alone but 3.2 points below validation.
A 297-sample validation split has a standard error of about 2.5 points, so the 0.7 weight is probably tuned to
noise. The ensemble agrees with Qwen3-VL-8B alone on 91% of test rows, yet it beats Qwen3-VL-8B alone (0.7062)
by 1.6 points on the leaderboard, so combining models of different families helps on unseen data too.

**Fitting the 12 h limit.** Scaled from the 3,947-sample test runs, 10,000 hidden-test samples at 5× TTA take
about 7.0 h (Qwen3.5-9B), 7.7 h (Qwen3-VL-8B) and 8.3 h (Qwen2.5-VL-7B), so the three-model ensemble at 5× TTA
(about 23.6 h) does not fit in one session. To choose fewer shifts we re-ran validation for Qwen3-VL-8B and
Qwen2.5-VL-7B with per-shift probabilities saved, on the Kaggle Models checkpoints and transformers 5.27 (the
version the offline run uses):

| shifts | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Qwen3.5-9B FT | 218 | 226 | 223 | 226 | 226 |
| Qwen3-VL-8B FT | 206 | 213 | 212 | 217 | 214 |
| Qwen2.5-VL-7B FT | 202 | 204 | 208 | 210 | 211 |

(correct out of 297). Under transformers 5 both older models agree with their transformers-4 runs on 272/297
questions, mostly flipping low-confidence answers: Qwen2.5-VL-7B gains one question (211 vs 210) and Qwen3-VL-8B
loses six (214 vs 220). With these runs the equal-weight ensemble at 5/5/5 shifts scores 227/297. Every
configuration that fits in 11 h scores 225–229, a spread within noise, so we use **2 shifts per model**:
227/297 (76.4%, the same as 5/5/5) in an estimated **9.8 h** for 10,000 samples, keeping all three models.
The notebook runs this with `ENSEMBLE` (section 8b): one entry per model with its checkpoint, adapter and shifts.

**Qwen3.5-9B** (transformers 5, chat template with `enable_thinking=False`) is the strongest untuned model so far:
67.7% zero-shot, 10.8 points above Qwen2.5-VL-7B zero-shot and 3.4 above the 32B, with no fp16 overflows on
the T4 and about 1.3 s per forward pass. It reads text in images (74.0%) and handles scenes (69.1%) better than
the 32B. Unlike the 32B, it still gains from TTA (1/3/5 shifts: 64.6% / 66.3% / 67.7%).

Fine-tuned with the same recipe (QLoRA r=16 on the attention, MLP and Gated DeltaNet projections, 2 epochs, 669
steps in 276 min on one T4, no non-finite losses), Qwen3.5-9B reaches **76.1%**, the best single model. It gains
most on scenes (80.6% vs 74.9% for Qwen3-VL-8B) and trails Qwen3-VL-8B on text in images (78.0% vs 82.0%) and
knowledge (58.6% vs 62.1%), so the two make different mistakes (31 vs 25 questions only one of them gets right).
At high confidence (top probability ≥ 0.95, 171 of 297 questions) it is right 93% of the time. Averaging all three
fine-tuned models with equal weights scores 77.4%. The best weights in a grid search score 231, but most weightings
with every model at 0.2 or more score 229–231, so we keep equal weights instead of fitting them to 297 samples.
Qwen3.5-9B test inference (3,947 samples, 5× TTA, 2× T4) took 167 min, about 7.0 h for 10,000 samples.
The equal-weight three-model test submission agrees with the earlier two-model ensemble on 86.7% of rows and
scored 0.7665 on the public leaderboard, only 0.8 points below validation (the tuned 0.7/0.3 two-model ensemble lost 3.2).

**Qwen2.5-VL-32B** zero-shot reaches 64.3%, 7.4 points above the 7B zero-shot but well below either fine-tuned
model. It needs both T4s for one model and runs at about 3.8 s per forward pass, so 10,000 hidden-test samples
would take about 10.6 h even without TTA, and QLoRA training of 32B does not fit on a T4. It is not used.
Its TTA ablation (1/2/3 cyclic shifts: 64.0% / 64.3% / 64.3%) shows that a large model has little position
bias left to cancel.

### Error analysis (validation, `tools/error_analysis.py`)

Question types come from a coarse keyword tagger on the Bengali question. It is used only for this analysis,
never for predictions.

| question type | n | zero-shot | fine-tuned |
|---|---|---|---|
| text in image (OCR) | 50 | 64.0% | 76.0% |
| colour | 13 | 84.6% | 84.6% |
| Bangladesh / world knowledge | 58 | 44.8% | 53.4% |
| visual scene / object / action | 175 | 56.6% | 73.7% |
| counting | 1 | 100.0% | 100.0% |
| **all** | 297 | 56.9% | 70.7% |

- Fine-tuning fixes 53 questions and breaks 12. Both models get 75 wrong.
- Gains are largest on scene and action questions (+17.1 points) and on reading text in the image (+12.0).
- Knowledge questions stay the hardest at 53.4%. Typical misses involve Bangladesh-specific facts: the
  architect of the National Memorial, which river a palace stands on, which district a fruit comes from,
  and similar local instruments, boats or farm work (দোতারা vs একতারা, ভেলা vs ডোঙ্গা, মই vs লাঙল).
- Calibration is useful. The 141 answers with top probability ≥ 0.95 are 90.8% correct; the 17 answers
  below 0.40 are 5.9% correct.
- Predicted letters are close to the true distribution (A 64/64, B 53/62, C 69/60, D 69/60, E 42/51), so
  cyclic TTA removes most of the position bias.

Ablations worth reporting for the paper: TTA 1 vs 5 shifts; with and without option-permutation augmentation;
`MAX_PIXELS` 256/512/1024 tokens; LoRA rank; 7B vs a larger or newer VLM.

## Third-party resources

- Qwen2.5-VL (Apache-2.0): https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct and
  https://huggingface.co/Qwen/Qwen2.5-VL-32B-Instruct
- Qwen3-VL (Apache-2.0): https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct
- Qwen3.5 (Apache-2.0): https://huggingface.co/Qwen/Qwen3.5-9B
- Qwen3.8 (Apache-2.0), validation only. [Pinned upstream weights](https://huggingface.co/Qwen/Qwen3.8-27B/tree/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0) and [Kaggle mirror](https://www.kaggle.com/models/dangkhoa2016/qwen-qwen3-8-27b).
- Gemma 4 12B (Apache-2.0), validation only. [Model card](https://huggingface.co/google/gemma-4-12B-it) and [official Kaggle checkpoint](https://www.kaggle.com/models/google/gemma-4/transformers/gemma-4-12b-it/2).
- Bengali Wikipedia, November 2026 snapshot, CC BY-SA 4.0, by Bengali Wikipedia contributors. [Kaggle snapshot v2](https://www.kaggle.com/datasets/hurutta/bangla-wikipedia-dataset/versions/2) and [Wikimedia license information](https://dumps.wikimedia.org/legal.html).
- Hugging Face `transformers`, `peft`, `accelerate`, `bitsandbytes`
- QLoRA: Dettmers et al., 2023. LoRA: Hu et al., 2021.
