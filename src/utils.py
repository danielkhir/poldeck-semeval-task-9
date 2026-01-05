import csv
import os
import random
import uuid
import zipfile
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

import wandb
from config import Config


def set_deterministic(seed: int = 42):
    seed = 42
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def init_wandb(config: Config):
    os.environ["WANDB_PROJECT"] = "semeval-9"
    os.environ["WANDB_LOG_MODEL"] = "false"
    wandb.login()

    return wandb.init(config=config.asdict())


def compute_metrics(p):
    preds = np.argmax(p.predictions, axis=1)
    return {
        "accuracy": accuracy_score(p.label_ids, preds),
        "precision": precision_score(p.label_ids, preds),
        "recall": recall_score(p.label_ids, preds),
        "f1_macro": f1_score(p.label_ids, preds, average="macro"),
    }


def export_submission(
    run_name: str, artifacts_path: Path, preds: list, ids: list, lang: str
):
    # transform labels
    pred_labels = np.array([p["label"] for p in preds])
    pred_labels = np.where(pred_labels == "LABEL_1", 1, 0)

    # make run submission dir
    run_name = run_name.replace("/", ".")
    directory = Path(artifacts_path.joinpath(f"submissions/{run_name}/subtask_1"))
    directory.mkdir(parents=True, exist_ok=True)

    # export csv
    with open(directory.joinpath(f"pred_{lang}.csv"), "w", newline="\n") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "polarization"])
        for id, label in zip(ids, pred_labels):
            writer.writerow([id, label])

    # push into zip submission
    with zipfile.ZipFile(
        artifacts_path.joinpath(f"submissions/{run_name}.zip"), mode="w"
    ) as archive:
        for file_path in directory.rglob("*"):
            archive.write(file_path, arcname=file_path.relative_to(directory.parent))

    # sanity check
    with zipfile.ZipFile(
        artifacts_path.joinpath(f"submissions/{run_name}.zip"), mode="r"
    ) as archive:
        archive.printdir()


def generate_random_run_name():
    run_name = f"unlogged-{str(uuid.uuid4())[:6]}"
    return run_name
