# Team PolDeck - SemEval Task 9

## Members

- Ben Grandy
- Daniel Khir

## Task Description

From the POLAR homepage:

> The task focuses on the identification of multilingual, multicultural and multievent polarization, capturing the complexity of online discourse across diverse contexts. Participants may participate in one or more of the following three sub-tasks: Polarization Detection, Polarization Type Classification and Polarization Manifestation Identification.

## Quickstart

```sh
# Create directory for artifacts.
mkdir -p artifacts/data artifacts/models artifacts/submissions

# Create conda environment.
# Note that the environment's PyTorch is the ROCm variant, not CUDA.
# Install additional packages if necessary.
conda env create -f environment.yml

# Activate environment
conda activate semeval

# Add polardet module to PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:$(pwd)/polardet"

# TODO: WandB setup instructions.

# Start a training
make train
```

## Useful Links

- Task 9 Homepage: https://polar-semeval.github.io/
- Subtask 1 on CodaBench: https://www.codabench.org/competitions/10522/
- Codabench Team: https://www.codabench.org/profiles/organization/2188/