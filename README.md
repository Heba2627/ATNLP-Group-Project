# ATNLP Assignment 2 · BabyLM GPT-2

This project pretrains a GPT-2 model on BabyLM Strict-Small and evaluates it on BLiMP.

## Setup

From the repository root, install the dependencies and start Jupyter with the same Python environment.

```bash
python -m pip install -r requirements.txt notebook
python -m notebook
```

The first run downloads BabyLM and BLiMP from Hugging Face. A GPU is recommended for pretraining.

## Run the notebooks

1. Open [sanity_checks.ipynb](sanity_checks.ipynb) and select **Run All** to check the model's output shape, causal masking, and ability to learn a synthetic copy task.
2. Open [babylm_gpt2.ipynb](babylm_gpt2.ipynb) and select **Run All** to pretrain for 10 epochs and run both experiments. To start a new run, set `RUN_PRETRAINING = True` and choose a `RUN_DIR` that does not exist. To use a saved run, set `RUN_PRETRAINING = False` and point `RUN_DIR` to its folder. Experiment 1 reads `history.json`. Experiment 2 also needs `config.json`, `tokenizer.json`, and the epoch 1 and 10 checkpoints under `checkpoints/`.

Experiment 1 saves `loss_1_epoch.png` and `loss_10_epochs.png` in `RUN_DIR`. Experiment 2 saves `blimp_accuracy_1_and_10_epochs.png` and `blimp_token_scores.jsonl` in the repository root.
