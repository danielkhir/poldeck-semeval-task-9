import numpy as np
import pandas as pd

import csv
import zipfile
from copy import deepcopy
from datetime import datetime
from pathlib import Path


dfs = {
    "deberta_best": "/home/danielkhir/projects/uni/poldeck-semeval-task-9/artifacts/submissions/2025-12-05T15:18.smart-elevator-55/subtask_1/pred_eng.csv",
    "xlmroberta_base": "/home/danielkhir/projects/uni/poldeck-semeval-task-9/artifacts/submissions/2025-12-05T15:18.smart-elevator-55/subtask_1/pred_eng.csv",
}


llm_df = pd.read_csv(
    "/home/danielkhir/projects/uni/poldeck-semeval-task-9/src/prompting/llm_preds_eng_DeepSeek.csv"
)

prediction_cols = ["Meta", "gpt", "Qwen3", "gemma", "DeepSeek"]

for key, val in dfs.items():
    df = pd.read_csv(val)
    llm_df[key] = df["polarization"]
    prediction_cols.append(key)

# create final prediction, positive if more than 50% of predictions for the text is positive
llm_df["polarization"] = np.where(
    llm_df[prediction_cols].sum(axis=1) > (len(prediction_cols) / 2), 1, 0
)

# export submissions
# TODO: refactor
lang = "eng"
now = datetime.now().isoformat(timespec="minutes")
# run_name = f"{now}.{current_model.split('/')[1].split('-')[0]}"
run_name = f"{now}.MajorityVoting"
artifacts_path = Path("/home/danielkhir/projects/uni/poldeck-semeval-task-9/artifacts")

# subset = pd.DataFrame(subset)
subset = deepcopy(llm_df)
ids = subset["id"].tolist()
pred_labels = subset["polarization"].tolist()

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
