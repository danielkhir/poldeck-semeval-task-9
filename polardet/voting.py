"""Executes a voting strategy given predictions from multiple sources to produce a finalized prediction."""

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from finetune.utils import export_submission


def main():
    lang = "eng"
    artifact_dir = Path(
        "/home/danielkhir/projects/uni/poldeck-semeval-task-9/artifacts"
    )

    source_df = pd.read_csv(artifact_dir.joinpath("data/subtask1/dev/eng.csv"))
    run_dfs = {
        "deberta_best": artifact_dir.joinpath(
            "submissions/2025-12-05T15:18.smart-elevator-55/subtask_1/pred_eng.csv"
        ),
        "xlmroberta_base": artifact_dir.joinpath(
            "submissions/2025-12-28T10:31.smooth-star-59/subtask_1/pred_eng.csv"
        ),
        "prompted_labels": artifact_dir.joinpath(
            "data/subtask1/dev_llm_preds/2026-01-05T15:06.8ef006/eng.csv"
        ),
    }
    run_cols = []
    prompted_models = ["Meta", "gpt", "Qwen3", "gemma", "DeepSeek"]

    for run, path in run_dfs.items():
        df = pd.read_csv(path)
        if run == "prompted_labels":
            for model in prompted_models:
                source_df[model] = df[model]
                run_cols.append(model)
        else:
            source_df[run] = df["polarization"]
            run_cols.append(run)

    # Create final prediction,
    # Positive if more than 50% of predictions for the text is positive
    threshold = len(run_cols) / 2
    source_df["polarization"] = np.where(
        source_df[run_cols].sum(axis=1) > threshold, 1, 0
    )

    # Export submissions
    now = datetime.now().isoformat(timespec="minutes")
    run_name = f"{now}.MajorityVoting"

    ids = source_df["id"].tolist()
    preds = source_df["polarization"].tolist()

    export_submission(run_name, artifact_dir, preds, ids, lang)


if __name__ == "__main__":
    main()
