# LoRA Fine-Tuning Project

MSDS 534 group project (Team 12: Vatsal Malkari, Avi Kodali). We replicate the main claims of
LoRA (Hu et al., 2022) at small scale: fine-tuning Gemma 3 1B IT on baseball questions with LoRA,
QLoRA, full fine-tuning and FT^Top2, and measuring accuracy, memory, speed and checkpoint size.

All reported runs are on one NVIDIA L4 (24 GB) in Colab. Results, tables and figures are in
[`results/colab_L4/`](results/colab_L4/README.md).

## Headline results

* No fine-tuned model beat the 3-shot base model by a statistically reliable margin
  (best: +2 points, 95% CI [-6, +10], p = 0.81).
* Accuracy fell as trainable parameters grew: -2.0 points per 10x parameters (95% CI [-3.9, -0.2], p = 0.029).
* LoRA r=8 trained 0.075% of the weights with 3.25 GB peak memory, against 17.44 GB for full fine-tuning,
  and a 2.86 MB checkpoint against 1.9 GB. Merged, it adds no inference latency.
* QLoRA matched LoRA's accuracy and halved the memory held by the weights, but not peak training memory.

## Repository layout

| Path | What it is |
|---|---|
| `notebooks/experiments.ipynb` | the Colab notebook that runs everything (sections 0-9, below) |
| `src/build_dataset.py` | builds the train/val/test splits from Lahman and the rules questions |
| `src/rules_review.py` | round-trips the rules questions through a spreadsheet for manual verification |
| `src/scoring.py` | answer extraction and strict/lenient scoring |
| `src/lora_exp.py` | one experiment end to end: load, train, evaluate, measure, save a results JSON |
| `src/analysis.py` | report tables, paired bootstrap/permutation tests, trend, figures, subspace similarity |
| `src/export_results.py` | copies finished results from Drive into `results/` and pushes them (section 9) |
| `data/raw/rules_mc.json`, `rules_review.xlsx` | hand-written rules questions and their review sheet |
| `data/processed/` | the frozen splits; `test.sha256` is checked before every evaluation |
| `results/colab_L4/` | exported runs, predictions, tables and figures |
| `tests/` | unit tests; `pytest` runs them (the smoke test needs torch, transformers and peft; it builds a tiny random Gemma 3, no download) |

The Lahman CSVs are not committed (licence and size): download them from
[SABR](https://sabr.org/lahman-database/) into `data/raw/lahman/` to rebuild the dataset.

## Notebook sections

0. Setup (Drive, Hugging Face token, GPU check)
1. Data (frozen split check)
2. Pipeline check (20 examples, 1 epoch)
3. Base model, zero-shot and 3-shot
4. Learning-rate selection on the validation set
5. Main experiments, 3 seeds each: LoRA r=8, QLoRA r=8, full fine-tuning, FT^Top2
6. Paper Tables 5 and 6: which matrices, and what rank
7. Analysis (no GPU needed)
8. Optional memory demo on a free T4
9. Export results to GitHub

## Model and data

* Gemma 3 1B IT (`google/gemma-3-1b-it`); access requires accepting Google's Gemma terms on Hugging Face.
* 300 training, 30 validation (learning rate only) and 100 test items, split by player/fact so nothing
  appears in two splits. Three question types: multiple choice (rules and history), short factual answers,
  and stats computed from counts in the prompt.

## Settings used

| Setting | Value |
|---|---|
| Epochs, effective batch, max length | 3, 8 (micro-batch 4), 512 tokens |
| Optimizer, schedule | AdamW, no weight decay, cosine with 3% warmup |
| Learning rate (picked on validation) | LoRA/QLoRA 2e-4, full 2e-5, Top2 1e-4 |
| LoRA | targets q_proj, v_proj unless noted; alpha = 2r; dropout 0.05 |
| QLoRA | 4-bit NF4 base weights with double quantization, bf16 compute |
| Precision | bf16 (full fine-tuning: fp32 master weights with bf16 autocast) |
| Seeds | 1, 100, 1000 for the main configurations; 1 for the rank/module sweep |
| Decoding | greedy, at most 32 new tokens |

## Metrics

* Strict accuracy (primary) and lenient accuracy, overall and by question type.
* Paired 95% bootstrap CIs over test items and sign-flip permutation p-values; OLS trend of accuracy on
  log10(trainable parameters).
* Trainable parameters, peak GPU memory, training time and tokens/s, checkpoint size, and time to
  generate 64 tokens at batch size 1 (mean of 20 prompts).
* Subspace similarity between adapters (paper Section 7.2), on the input (A) and output (BA) sides.
