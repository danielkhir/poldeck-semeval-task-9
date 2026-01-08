"""
Prompts LLMs to provide a prediction for polarised text.

Inference requires a llama.cpp server.
"""

import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

from polardet.prompt.config import Config


def create_run_dir(config: Config) -> Path:
    now = datetime.now().isoformat(timespec="minutes")
    run_name = f"{now}.{str(uuid.uuid4())[:6]}"
    run_name = run_name.replace("/", ".")
    run_dir = Path(
        config.artifact_dir.joinpath(f"data/subtask1/dev_llm_preds/{run_name}")
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    return run_dir


def load_data(config: Config) -> list:
    path = config.artifact_dir.joinpath(f"data/subtask1/dev/{config.lang}.csv")
    data = pd.read_csv(path).to_dict(orient="records")

    return data


def export_labels(data: dict, path: str = None) -> None:
    pd.DataFrame(data).to_csv(path, index=False)


def toggle_model(config: Config, model: str, load: bool = True):
    mode = "load" if load else "unload"
    requests.post(config.api_url + f"models/{mode}", json={"model": model})
    print(f"{mode.capitalize()}ed {model}")


def send_message(config: Config, model: str, sample_text: str) -> dict:
    result = requests.post(
        config.api_url + "chat/completions",
        json={
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": config.system_prompt,
                },
                {
                    "role": "user",
                    "content": config.user_message.replace("[TEXT]", sample_text),
                },
            ],
        },
    ).json()
    return result


def main():
    config = Config()
    data = load_data(config)
    run_dir = create_run_dir(config)

    try:
        for model in config.models:
            pretty_name = model.split("/")[-1].split("-")[0]
            toggle_model(config, model, load=True)

            for idx, sample in tqdm(enumerate(data), total=len(data)):
                # Extract sample text and prompt model
                sample_text = sample["text"]
                result = send_message(config, model, sample_text)

                # Parse label, if invalid save anyway and process manually later
                label = result["choices"][0]["message"]["content"].strip()
                try:
                    assert label in ["0", "1"], "Invalid response."
                except AssertionError:
                    print(model, label)

                # Assign model's label to data sample
                data[idx][pretty_name] = label

            # Deactivate model after processing all samples
            toggle_model(config, model, load=False)

            # Export data with model labels
            label_path = run_dir.joinpath(f"{config.lang}.csv")
            export_labels(data, label_path)
    except Exception:
        # Deal with unexpected API/parsing errors by saving intermediate state
        label_path = run_dir.joinpath(f"{config.lang}_checkpoint.csv")
        export_labels(data, label_path)


if __name__ == "__main__":
    main()
