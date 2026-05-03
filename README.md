# Team PolDeck - SemEval Task 9

## Abstract

In this paper, we address SemEval 2026 Task 9: Multilingual Online Polarization Detection. We present our hybrid ensemble framework, integrating few-shot prompting with Qwen3-30B, a native multilingual XLM-R encoder, and a translation-augmented DeBERTa encoder. To mitigate label imbalance, we implement a multi-stage augmentation pipeline leveraging LLMs for synthetic paraphrasing and cross-lingual translation. Our system ranked in the Top 10 on the English and German leaderboards, proving that integrating both high-capacity monolingual models and flexible multilingual models in a holistic system is a viable method for detecting online polarization.

![System Pipeline](docs/semeval_pipeline.svg)

## Members

- Ben Grandy (Augmentation, Translation)
- Daniel Khir (Finetuning, Prompting)

## Task Description

From the POLAR homepage:

> The task focuses on the identification of multilingual, multicultural and multievent polarization, capturing the complexity of online discourse across diverse contexts. Participants may participate in one or more of the following three sub-tasks: Polarization Detection, Polarization Type Classification and Polarization Manifestation Identification.

## Repository Structure

```sh
├── artifacts           # data sources and model outputs
│   ├── data            # train and dev sets, generated data
│   ├── models          # finetuned models
│   └── submissions     # zipfiles for codabench
├── Data_Augmentation   # scripts for data augmentation
├── docs                # documentation (presentation, paper)
├── notebooks           # prototyping, training runs
├── polardet            # core package
│   ├── finetune        # subpackage for finetuning models
│   └── prompt          # subpackage for calling LLMs
│   └── translate       # subpackage for translation
```

## Quickstart

Setup the repository as follows:
```sh
# Create directory for artifacts
mkdir -p artifacts/data artifacts/models artifacts/submissions

# Create conda environment
# Note that the environment's PyTorch is the ROCm variant, not CUDA
# Install additional packages if necessary
conda env create -f environment.yaml

# Activate environment
conda activate semeval

# Add repository to PYTHONPATH for correct module imports
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Setup weights and biases for run tracking
export WANDB_API_KEY=<your_api_key>
wandb login
```

Runs are triggered from the Makefile. Examples include:
```sh
# Finetune a model
make finetune

# Generate predictions using LLMs
make prompt

# Perform voting given multiple sets of predictions
make vote
```

Each run type has a corresponding subpackage in the `polardet` package. Use the `config.py` file in each module to configure runs.

Also see the notebooks folder for examples of how to trigger runs in code. Leaderboard submissions are created with `notebooks/run_ensemble.ipynb`

## Useful Links

- Task 9 Homepage: https://polar-semeval.github.io/
- Task 9 Leaderboards: https://github.com/Polar-SemEval/Leaderboards
