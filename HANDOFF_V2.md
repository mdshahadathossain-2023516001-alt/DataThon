# RUET Datathon handoff v2

Updated 10 December 2026, 08:03 Bangladesh time.

## Current result

The best verified public score is **0.767983** for `submission_q35_wiki_ensemble.csv` (submission `59629901`).
Kaggle accepted it on 10 December at 08:00 Bangladesh time. The previous best was **0.766464** (submission
`59503049`). The difference is **+0.001519**, or **+0.152 percentage points**. The new ensemble scored
**231/297 (77.78%)** on held-out validation and the previous one scored **230/297 (77.44%)**. The new ensemble
fixed six validation answers and lost five. The public score remains below the team's 0.85 target.
[Kaggle submissions](https://www.kaggle.com/competitions/ruet-cse-fest-2-k-27-datathon/submissions)

The organizer test file has 3,947 rows. The merge notebook aligned the submission to the official sample
CSV and checked the ID set before writing the file. The source notebooks in this handoff contain no run outputs.

## Submitted ensemble

| Model output | Cyclic shifts | Merge weight | Kaggle output |
|---|---:|---:|---|
| Original Qwen3.5-9B adapter with Wikipedia context | 2 | 1 | [Wikipedia test run](https://www.kaggle.com/code/shashwatanandi2004/ruet-datathon-q35-wiki-test) |
| Fine-tuned Qwen3-VL-8B | 5 | 2 | [Qwen3-VL run](https://www.kaggle.com/code/riyad75/ruet-datathon-qwen3vl-finetune) |
| Fine-tuned Qwen2.5-VL-7B | 5 | 2 | [Qwen2.5 test run](https://www.kaggle.com/code/riyad75/ruet-datathon-bangla-vqa-infer) |
| Original Qwen3.5-9B adapter without Wikipedia context | 5 | 1 | [Original Qwen3.5 test run](https://www.kaggle.com/code/riyad75/ruet-datathon-qwen35-9b-test) |

The two Qwen3.5 probability vectors are averaged in one model slot. Both use the original adapter trained
on the 2,679 examples outside the seed-42 holdout. The Wikipedia run uses NF4 with FP16 compute, SDPA,
Transformers 5.26.0, a `512 * 28 * 28` image budget, batch size 2 and one worker per T4.

The Wikipedia index contains 192,691 articles from the November 2026 Bengali snapshot. SQLite FTS5
ranks articles using corpus frequencies and the current question and options. The prompt gets up to three
short excerpts, with the same context reused across both option shifts. Each indexed article keeps its original
URL and revision for attribution. [Wikipedia snapshot v2](https://www.kaggle.com/datasets/hurutta/bangla-wikipedia-dataset/versions/2) ·
[Wikimedia license information](https://dumps.wikimedia.org/legal.html)

## Reproduce the submission

Use team access for the private Kaggle inputs referenced below.

1. Reuse the [offline wheel output](https://www.kaggle.com/code/shashwatanandi2004/ruet-datathon-offline-wheels),
   or run [the wheel builder](notebooks/reproduction/offline_wheels.ipynb) in a Kaggle CPU notebook with
   Internet enabled for package downloads.
2. Reuse the [Wikipedia index output](https://www.kaggle.com/code/shashwatanandi2004/ruet-datathon-bangla-wiki-index),
   or run [the index notebook](notebooks/reproduction/bangla_wikipedia_index.ipynb) with the Bengali Wikipedia
   v2 snapshot attached and Internet disabled.
3. Run [the Wikipedia inference notebook](notebooks/reproduction/qwen35_wikipedia_test.ipynb) with two T4s
   and Internet disabled. Attach the competition data, wheel output, index output,
   [Qwen3.5-9B checkpoint mirror](https://www.kaggle.com/models/debmalya84/qwen3-5-9b/transformers/default/1)
   and [original adapter](https://www.kaggle.com/datasets/shashwatanandi2004/ruet-datathon-qwen35-starting-adapter).
   The mirror's four weights shards match upstream revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`.
   [Upstream checkpoint](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a)
4. Run [the ensemble merge notebook](notebooks/reproduction/qwen35_wikipedia_ensemble.ipynb) in Kaggle
   with Internet disabled. Attach the four test outputs in the table and the competition data. It reads shard
   timings and writes `submission_q35_wiki_ensemble.csv` in the official row order.
   [Executed merge](https://www.kaggle.com/code/shashwatanandi2004/ruet-datathon-q35-wiki-blend-merge)

The files in `notebooks/reproduction/` preserve the source used for the recorded runs. The canonical
notebook comes from `python tools/build_notebook.py` at the repository root. To reproduce validation with
the winning retrieval settings, use the test notebook config with `RUN_FT_VAL=True` and
`RUN_TEST_INFERENCE=False`. [Executed validation](https://www.kaggle.com/code/shashwatanandi2004/ruet-datathon-q35-wiki-val)

## Experiment results

All validation counts below use the same 297 held-out samples.

| Experiment | Correct | Finding |
|---|---:|---|
| Original three-model ensemble | 230 | Reference |
| Qwen3.8-27B replacing Qwen2.5 in the ensemble | 228 | Best of its one- and two-shift comparisons |
| Continued Qwen3.5-9B in the ensemble | 228 | Completed 334 optimizer steps in 201.7 minutes |
| Higher-resolution continued Qwen3.5-9B in the ensemble | 225 | Two shifts and a 768-token image budget |
| Higher-resolution original Qwen3.5-9B in the ensemble | 228 | Two shifts and a 1,024-token image budget |
| Regularized calibration with five held-out folds | 229 | [Calibration source notebook](notebooks/reproduction/ensemble_calibration.ipynb) |
| Gemma 4 12B FP32 replacing Qwen2.5 in the ensemble | 224 | FP32 resolved the FP16 non-finite scores |
| Wikipedia Qwen3.5 alone | 208 | The extra context changed which questions it got right |
| Wikipedia Qwen3.5 replacing the original Qwen3.5 | 227 | Used the same original adapter |
| Original and Wikipedia Qwen3.5 averaged in one ensemble slot | **231** | Submitted and scored 0.767983 public |

## Remaining verification

The recorded model inference passes total **663.8 minutes** on the 3,947-row qualifier test, using the
slower shard from each model run. That is about **11 hours 4 minutes** of aggregate inference.
The 12-hour hidden-test limit applies to up to 10,000 rows. Before using the ensemble for that phase,
benchmark a reduced-shift recipe on the required workload. The current Wikipedia ensemble has a public
qualifier result and its hidden-test runtime remains unverified.

Training and fine-tuning run in Kaggle. Inference and the CPU merge run offline. Keep the organizer data,
predictions, checkpoints, adapters, corpus index, downloaded wheels and credential files in their respective
private stores. The original three-model submission CSV remains in the team's local baseline artifacts.
