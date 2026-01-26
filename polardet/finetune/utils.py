import os
import random
import uuid
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
import wandb
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from transformers import pipeline

from polardet.finetune.config import Config
from polardet.finetune.dataset import get_polarization_data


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


def generate_random_run_name():
    run_name = f"unlogged-{str(uuid.uuid4())[:6]}"
    return run_name


def compute_metrics_binary(p):
    preds = np.argmax(p.predictions, axis=1)
    return {
        "accuracy": accuracy_score(p.label_ids, preds),
        "precision": precision_score(p.label_ids, preds, average="macro"),
        "recall": recall_score(p.label_ids, preds, average="macro"),
        "f1_macro": f1_score(p.label_ids, preds, average="macro"),
    }


def compute_metrics_multilabel(p):
    probs = torch.sigmoid(torch.from_numpy(p.predictions))
    quantiles = np.arange(1, 10) * 0.1

    best_threshold = 0
    best_score = 0
    for q in quantiles:
        preds = (probs > q).int().numpy()
        score = f1_score(p.label_ids, preds, average="macro")

        if score > best_score:
            best_score = score
            best_threshold = q

    return {"f1_macro": best_score, "best_threshold": best_threshold}


def run_inference(config: Config, run_name: str) -> dict[str, pd.DataFrame]:
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = "cuda"

    # Load model
    pp = pipeline(
        "text-classification",
        model=config.artifact_dir.joinpath(f"models/{run_name}"),
        device=device,
        top_k=None,
    )

    result = dict()

    # Generate labels for each language
    for lang in config.languages:
        texts, _, ids = get_polarization_data(
            config.artifact_dir.joinpath(
                f"data/subtask{config.subtask}/{config.test_dataset_dir}/{lang}.csv"
            ),
            label_names=config.labels,
        )

        preds = pp(texts)
        pred_labels = np.array(
            [[label["score"] for label in sample] for sample in preds]
        )

        if config.subtask == 1:
            pred_labels = np.argmax(pred_labels, axis=1)
        else:
            pred_labels = np.where(pred_labels > config.eval_multilabel_threshold, 1, 0)

        pred_labels = pd.DataFrame(pred_labels, columns=config.labels)
        result_df = pd.DataFrame(ids, columns=["id"])
        result_df = pd.concat([result_df, pred_labels], axis=1)
        result[lang] = result_df

    return result


def export_submission(
    config: Config, run_name: str, results: dict[str, pd.DataFrame]
) -> None:
    # Make run submission dir
    run_name = run_name.replace("/", ".")
    out_dir = config.artifact_dir.joinpath(
        f"submissions/{run_name}/subtask_{config.subtask}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    # Export predicted labels
    for lang, df in results.items():
        df_path = out_dir.joinpath(f"pred_{lang}.csv")
        df.to_csv(df_path, index=False)

    # Push into zip submission
    zip_path = config.artifact_dir.joinpath(f"submissions/{run_name}.zip")
    with ZipFile(zip_path, mode="w") as archive:
        for file_path in out_dir.rglob("*"):
            archive.write(file_path, arcname=file_path.relative_to(out_dir.parent))

    # Sanity check
    with ZipFile(zip_path, mode="r") as archive:
        archive.printdir()
