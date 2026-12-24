# Evaluating Low-Rank Adaptation Under Limited Training Data for Arabic Sentiment Classification

Dana Bamaga · Umm Al-Qura University · Preliminary undergraduate study

[Two-page report](report/LoRA_Research_Report.pdf) · [Colab notebook](notebooks/03_LoRA_Experiments.ipynb) · [Results CSV](results/experiment_results.csv)

Can rank-8 LoRA achieve test Macro-F1 comparable to full fine-tuning of MARBERT when only 1,475 labeled training examples are available?

With two epochs on the same 10% subset, LoRA scored **51.45%** and full fine-tuning scored **80.60%**. A separate 20-epoch LoRA run reached **81.20%** at the checkpoint selected by validation Macro-F1. That run took 5.94 times as long as two epochs of full fine-tuning on the subset. Both LoRA runs used 99.82% fewer trainable parameters than full fine-tuning.

## Results

E1–E4 are the planned two-epoch comparisons. E5 is an exploratory follow-up. All results use seed 42 and a Tesla T4.

| Run | Method | Training data | Epochs | Test Macro-F1 | Test accuracy | Trainable parameters | Time (s) | Peak GPU (GiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| E1 | Full | 100% | 2 | 81.97% | 83.04% | 162,843,651 | 409.47 | 3.061 |
| E2 | Full | 10% | 2 | 80.60% | 81.79% | 162,843,651 | 59.25 | 3.061 |
| E3 | LoRA | 100% | 2 | 82.29% | 83.36% | 297,219 | 233.88 | 1.039 |
| E4 | LoRA | 10% | 2 | 51.45% | 68.08% | 297,219 | 39.74 | 1.040 |
| E5 | LoRA | 10% | 20 | 81.20% | 82.38% | 297,219 | 351.75 | 1.040 |

Time includes validation and checkpointing for the full run. Peak GPU memory measures the maximum tensor memory allocated by PyTorch. [Download the measurements](results/experiment_results.csv) or [inspect the training histories](results/).

![Test Macro-F1 by method and training fraction](figures/01_test_macro_f1.png)

## Experimental design

- **Data.** The study reused the original project's [ArSAS](https://huggingface.co/datasets/arbml/ArSAS) splits for negative, neutral and positive sentiment. The splits contain 14,752 training, 1,844 validation and 1,845 test examples. E2, E4 and E5 shared a stratified subset of 1,475 training examples. Validation and test examples were held fixed.
- **Model.** Each run started from [pretrained MARBERT](https://huggingface.co/UBC-NLP/MARBERT) with a new three-class head. LoRA targeted query and value projections in all 12 encoder layers with rank 8, alpha 16 and dropout 0.05. The 297,219 trainable parameters comprise 294,912 adapter parameters and 2,307 classifier parameters.
- **Training.** AdamW, weight decay 0.01, effective batch size 16, maximum sequence length 128 and FP16. The learning rates were 2e-5 for full fine-tuning and 1e-4 for LoRA. The checkpoint with the highest validation Macro-F1 was used for test evaluation. Macro-F1 weights the three classes equally.

## Why extend training?

E4 had only 186 scheduled optimizer steps, compared with 1,844 for E3. E4's validation loss was still falling at the second epoch. E5 started again with the same subset and a budget of 1,860 steps. Validation Macro-F1 peaked at epoch 12 (82.39%). The runtime in the table covers all 20 epochs.

![Limited-data performance and validation history for the exploratory run](figures/04_extended_lora_analysis.png)

E5 changed both the learning-rate schedule and the number of passes over each example. The results cannot isolate the effect of step count alone. An infinite gradient norm was logged at epoch 17, after the selected checkpoint.

Only one seed, model, dataset and rank were studied. The test split had already been used in the original project, and E5 followed inspection of the initial results. Exact-text checks found no overlap across splits, but near duplicates remain possible. Small score differences need confirmation with repeated runs and independent evaluation.

## Recreate the figures

From this directory, run the following commands in a Python environment. No GPU or raw tweets are needed for plotting.

```bash
python -m pip install -r requirements-figures.txt
python scripts/create_figures.py results --output figures
python scripts/create_e5_figure.py results --output figures
```

The scripts also generate the [efficiency comparison](figures/02_computational_efficiency.png) and [training and validation loss curves](figures/03_training_validation_loss.png). The dependency versions apply to plotting only. This package reproduces the figures from saved logs. Raw tweets and model checkpoints are excluded.

## Rerun training in Google Colab

1. Upload the [notebook](notebooks/03_LoRA_Experiments.ipynb) to a fresh single-GPU Colab runtime. Use its first cell to install training dependencies. Keep this runtime separate from the Gradio application.
2. Run the setup and split checks. The original experiments used saved CSVs. A new fallback reconstructs them from the public dataset using the baseline preprocessing. To use your original splits instead, set DATA_DIR to the directory containing train.csv, validation.csv and test.csv. Each file needs text and sentiment columns.
3. Confirm all four fingerprints match before training. A mismatch means the rows, labels or order differ. Check the dataset and library versions. The original environment did not preserve every dependency version or a dataset revision.
4. Run the remaining cells in order. The verification cells expect 24 target projections and 297,219 trainable parameters for LoRA. Download the metrics archive before ending the session. Each plotting script accepts that archive in place of the results directory.

The release notebook preserves the original training function and selected recorded outputs. Its setup and export steps were edited for portability. The original training results are single runs and hardware-dependent. The public-data fallback and GPU rerun have not been independently verified.

## Research context

The experiments use [standard LoRA](https://arxiv.org/abs/2106.09685) with [MARBERT](https://aclanthology.org/2021.acl-long.551/). [RAC-LoRA](https://arxiv.org/abs/2410.08305) provides related theoretical context. It was not implemented or evaluated here.
