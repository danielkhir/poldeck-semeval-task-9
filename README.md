# Team PolDeck - SemEval Task 9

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
conda env create -f environment.yml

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

Also see the notebooks folder for examples of how to trigger runs in code.

## Useful Links

- Task 9 Homepage: https://polar-semeval.github.io/
- Subtask 1 on CodaBench: https://www.codabench.org/competitions/10522/
- Codabench Team: https://www.codabench.org/profiles/organization/2188/