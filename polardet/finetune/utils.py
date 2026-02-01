import os
import random
import uuid
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
import wandb
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from transformers import TextClassificationPipeline, pipeline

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
        "precision": precision_score(p.label_ids, preds, average="macro"),
        "recall": recall_score(p.label_ids, preds, average="macro"),
        "f1_macro": f1_score(p.label_ids, preds, average="macro"),
    }


def sigmoid(logits):
    return 1.0 / (1.0 + np.exp(-logits))


class ExtractLogitsPipeline(TextClassificationPipeline):
    def postprocess(self, model_outputs, **kwargs):
        logits = model_outputs["logits"][0].float().numpy()
        return logits


def find_best_thresholds(y_true, y_pred):
    thresholds = np.zeros(y_true.shape[-1])
    grid = np.linspace(0.01, 0.95, 50)

    for label in range(y_true.shape[-1]):
        best_f1, best_t = -1, 0.5
        for t in grid:
            y_t = y_true[:, label]
            y_p = y_pred[:, label] > t
            score = f1_score(y_t, y_p, average="macro", zero_division=0)
            if score > best_f1:
                best_f1, best_t = score, t

        thresholds[label] = best_t

    return thresholds


def compute_metrics_multilabel(p):
    labels = p.label_ids
    y_true = np.array(labels)
    y_pred = np.vstack(sigmoid(np.array([pr for pr in p.predictions])))

    thresholds = find_best_thresholds(y_true, y_pred)

    pred_labels = (y_pred > thresholds).astype(int)
    best_score = f1_score(y_true, pred_labels, average="macro", zero_division=0)
    thresholds = thresholds.astype(float).tolist()

    precision = precision_score(labels, pred_labels, average="macro", zero_division=0)
    recall = recall_score(labels, pred_labels, average="macro", zero_division=0)

    return {
        "precision": precision,
        "recall": recall,
        "f1_macro": best_score,
        "best_threshold": thresholds,
    }


def run_inference(config: Config, run_name: str) -> dict[str, pd.DataFrame]:
    # Load model
    pp = pipeline(
        "text-classification",
        model=config.artifact_dir.joinpath(f"models/{run_name}"),
        device="cuda",
        top_k=None,
        pipeline_class=ExtractLogitsPipeline,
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
        y_pred = np.vstack(sigmoid(np.array([p for p in preds])))

        if config.subtask == 1:
            pred_labels = np.argmax(y_pred, axis=1)
        else:
            pred_labels = (y_pred > config.eval_multilabel_threshold).astype(int)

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
