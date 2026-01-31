"""
Prompts LLMs to provide a prediction for polarised text.

Inference requires a llama.cpp server.
"""

import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from tqdm.auto import tqdm

from polardet.prompt.config import Config


def create_run_dir(config: Config) -> Path:
    now = datetime.now().isoformat(timespec="minutes")
    run_name = f"{now}.{str(uuid.uuid4())[:6]}"
    run_name = run_name.replace("/", ".")
    run_dir = Path(
        config.artifact_dir.joinpath(
            f"data/subtask{config.subtask}/{config.dataset_dir}_llm_preds/{run_name}"
        )
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    return run_dir


def load_data(config: Config, lang: str) -> list:
    path = config.artifact_dir.joinpath(
        f"data/subtask{config.subtask}/{config.dataset_dir}/{lang}.csv"
    )
    data = pd.read_csv(path).to_dict(orient="records")

    return data


def export_labels(data: dict, path: str = None) -> None:
    pd.DataFrame(data).to_csv(path, index=False)


def export_label_logprobs(label_logprobs: np.ndarray, path: str = None) -> None:
    with open(path, "wb") as f:
        np.save(f, label_logprobs)


def toggle_model(config: Config, model: str, load: bool = True):
    mode = "load" if load else "unload"
    requests.post(config.api_url + f"models/{mode}", json={"model": model})
    print(f"{mode.capitalize()}ed {model}")


def send_message(config: Config, model: str, sample_text: str) -> dict:
    result = requests.post(
        config.api_url + "v1/chat/completions",
        json={
            "model": model,
            "logprobs": 5,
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


def extract_label_logprobs(sample_idx, response, label_logprobs):
    for idx, position in enumerate(response["logprobs"]["content"]):
        # For correct format, label should be at even token positions
        if idx > label_logprobs.shape[-1] - 1:
            break
        if position["token"] in ["0", "1"] and idx % 2 == 0:
            top_logprobs_at_position = position["top_logprobs"]
            for choice in top_logprobs_at_position:
                token = choice["token"]
                logprob = choice["logprob"]
                if token == "0":
                    label_logprobs[sample_idx, idx] = logprob
                elif token == "1":
                    label_logprobs[sample_idx, idx + 1] = logprob

    return label_logprobs


def prompt(config: Config = None):
    if config is None:
        config = Config()
    run_dir = create_run_dir(config)

    for model in config.models:
        toggle_model(config, model, load=True)
        for lang in config.languages:
            data = load_data(config, lang)
            label_logprobs = np.ones((len(data), config.num_labels)) * -10
            pretty_name = model.split("/")[-1].split("-")[0]

            # Prompt model, extract response and label logprobs
            for idx, sample in tqdm(enumerate(data), total=len(data)):
                sample_text = sample["text"]

                result = send_message(config, model, sample_text)
                response = result["choices"][0]
                message = response["message"]["content"].strip()

                data[idx]["model"] = pretty_name
                data[idx]["message"] = message
                extract_label_logprobs(idx, response, label_logprobs)

            if config.export_logprobs:
                logprobs_path = run_dir.joinpath(f"{lang}_{pretty_name}_logprobs.npy")
                export_label_logprobs(label_logprobs, logprobs_path)

            if config.export_labels:
                label_path = run_dir.joinpath(f"{lang}_{pretty_name}.csv")
                export_labels(data, label_path)

        # Deactivate model after processing all samples
        toggle_model(config, model, load=False)


if __name__ == "__main__":
    prompt()
