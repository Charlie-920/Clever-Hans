# Development Log

## 15 November 2026 - First Fashion-MNIST data handoff

Charlie delivered the clean training set, the patched training set, and the clean test set.

Codex helped write the data loader and check the images.

[Code change](https://github.com/Charlie-920/Clever-Hans/commit/63b6281f704d81aee054f6090618939280e51be5) | [Review issue](https://github.com/Charlie-920/Clever-Hans/issues/1)


## 24 November 2026 - NB1 clean-data baseline

Hugo ran the clean Fashion-MNIST baseline using a small CNN. Three learning rates were compared: 0.0003, 0.001 and 0.003. The selected learning rate was 0.003, based on validation accuracy.

The baseline used training seeds 0, 1 and 2. Mean test accuracy was 90.03%, with a sample standard deviation of 0.157 percentage points. Model checkpoints, training histories and data split indices were saved. QUICK mode completed locally in approximately 1.3 seconds. The final clean-kernel check in condaenv/dl2026 is still pending.

[NB1 notebook](https://github.com/Charlie-920/Clever-Hans/blob/NB1/NB1_baseline.ipynb) | [Cached results](https://github.com/Charlie-920/Clever-Hans/tree/NB1/results/nb1/51d47e24908a)


## 25 November 2026 - NB1 course environment check

Hugo tested NB1 with QUICK = True in the dl2026 course environment, using Python 3.13.11 and PyTorch 2.10.0+cu130. All seven code cells executed in order without errors. Cached results and model weights loaded successfully, and the small training example completed.

The notebook's internal timer reported 2.0 seconds. The notebook containing the saved course-environment outputs was uploaded to the NB1 branch.

[Code change](https://github.com/Charlie-920/Clever-Hans/commit/c698944) | [NB1 notebook](https://github.com/Charlie-920/Clever-Hans/blob/NB1/NB1_baseline.ipynb)

## 25 November 2026 - NB2 hypotheses

Chenxi wrote the NB2 research question and committed H1 and H2 before running experiments. H1 predicts higher accuracy when the white patch is in the correct class position than when it is absent. H2 predicts lower accuracy when the patch points to the wrong class, with some predictions following that false cue.

The planned comparison keeps the same Fashion-MNIST test images and original labels across clean, correct-patch and wrong-patch conditions. In the wrong-patch condition, the indicated class is `(label + 1) % 10`.

[Hypotheses commit](https://github.com/Charlie-920/Clever-Hans/commit/a7bb00f)

## 30 November 2026 - First NB2 experiment

Chenxi implemented NB2 using the small CNN from NB1 and a fixed 50,000/10,000 train/validation split. Learning rates 0.0003, 0.001 and 0.003 were compared on patched validation data separately from NB1. The model was trained with seeds 0, 1 and 2, then evaluated on 10,000 clean, correct-patch and wrong-patch test images.

An additional condition trained with 90% correctly patched and 10% clean images. The notebook also measured how often predictions followed a misleading patch. Its first results were available for planning the NB3 exercises.

[Code change](https://github.com/Charlie-920/Clever-Hans/commit/d40588f)

## 1 December 2026 - NB2 saved results

Chenxi reran NB2 in a Python 3.11 Codespace and saved the model checkpoints and `summary.json`. The selected learning rate was 0.003. Across three seeds, the 100% patched models averaged 41.10% accuracy on clean images, 100.00% with a correct patch and 4.48% with a wrong patch. Predictions followed the false patch on 88.58% of wrong-patch images.

With 90% patched / 10% clean training, mean clean accuracy was 85.44% and wrong-patch accuracy was 33.97%. These saved results replaced the earlier notebook figures and became the source for the displayed NB2 tables; they were not yet a check in the university course kernel.

[Results change](https://github.com/Charlie-920/Clever-Hans/commit/956bff6) | [Cached results](https://github.com/Charlie-920/Clever-Hans/tree/NB2/results/nb2/d938485b180f)

## 1 December 2026 - Branch review

Charlie checked the main, NB1 and NB2 branches against the course requirements. Codex ran NB1 and NB2 in fresh local kernels and checked the saved results.

[NB1](https://github.com/Charlie-920/Clever-Hans/blob/c6989441df907049bf85d61d580d9f0e645b1c03/NB1_baseline.ipynb) | [NB2](https://github.com/Charlie-920/Clever-Hans/blob/242c0e7773f37306baeaf105ff56c74bb2a9d769/NB2_experiments.ipynb)

## 2 December 2026 - NB1 improvements and course-environment verification

Hugo updated NB1 with explanations, a seed-accuracy plot, clearer error messages, relative-path output and separate training/execution provenance. The original learning-rate protocol and cached baseline results were retained.

The updated notebook was tested in the dl2026 course environment with Python 3.13.11 and PyTorch 2.10.0+cu130. All eight code cells executed in order without errors. Total elapsed time, including imports, was 4.40 seconds. The notebook and automatic execution record were uploaded to the NB1 branch.

[Code change](https://github.com/Charlie-920/Clever-Hans/commit/9afeb77) | [Execution record](https://github.com/Charlie-920/Clever-Hans/blob/NB1/results/nb1/51d47e24908a/quick_run_record.json)

## 2 December 2026 - NB2 QUICK and seed analysis

Chenxi added a `QUICK = True` entry point that loads the saved `summary.json` without downloading data or retraining. Results tables are now generated from the cache instead of being copied into fixed Markdown. The notebook displays each seed, its mean and its minimum–maximum range, and describes the 90% patched / 10% clean run as an additional condition rather than a wrong-position-patch check.

Chenxi ran QUICK in the local Python 3.11 environment: all 11 code cells executed in order without errors. Under 100% patched training, wrong-patch accuracy ranged from 0.20% to 11.15% across seeds, although correct-patch accuracy was 100% for each run. Codex assisted with the QUICK code and explanation; Chenxi inspected the output. Testing on the university `condaenv/dl2026` kernel remains pending.

[Code change](https://github.com/Charlie-920/Clever-Hans/commit/b97b82b3ac35d2469175ddd7c09efaf87df88273) | [NB2 notebook](https://github.com/Charlie-920/Clever-Hans/blob/NB2/NB2_experiments.ipynb)

## 3 December 2026 - Wiki backup and patch overlap

Charlie requested a Wiki backup and a patch overlap table for Chenxi.

Codex copied the Wiki and checked all 340 table rows against the raw training files.

## 3 December 2026 - Full data handoff

Charlie requested the full data handoff for Chenxi.

Codex wrote the data wrappers and checked 120,000 test variants in a fresh local kernel.

The team still needs to confirm the neutral patch position and run the course kernel check.

## 3 December 2026 - Sprint planning

Charlie shared the sprint plan for the remaining coursework.

The plan credits Claude for the 1 December review. Codex ran the notebook checks recorded above.

## 3 December 2026 - Data design and NB3 prompts

Charlie approved sharing the data design draft and three NB3 prediction prompts for team review.

Codex drafted both documents and checked the overlap figures against the CSV.

[Review PR](https://github.com/Charlie-920/Clever-Hans/pull/4)
