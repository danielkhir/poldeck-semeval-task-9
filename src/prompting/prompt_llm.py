"""
Prompts LLMs to provide a prediction for polarised text.

Inference requires a llama.cpp server.
"""

from copy import deepcopy

import pandas as pd
import requests
from tqdm import tqdm

sys_prompt = """
## Instructions

- You are an experienced social media content moderator.
- Your job is to assess whether social media messages reflect attitude polarization.
- Polarization denotes stereotyping, vilification, dehumanization, deindividuation, or intolerance of other people's views, beliefs, and identities.
- Attitude polarization is the negative attitude that individuals or groups display towards individuals and groups outside their group while also showing blind support and solidarity towards people within their group.
- Speeches and articles that are shared on social media that incite division, groupism, hatred, conflict, and intolerance are classified as containing polarization.
- If the text does not display any of these characteristics, it is classified as non-polarized (0).
- Only texts that clearly reflect attitude polarization should be labeled as polarized (1).
- Always consider the context and the overall meaning of the text, not just individual words or phrases.
- Only respond with '0' or '1'.

## Examples

Text: whats your favorite conspiracy theory
Response: 0

Text: Jewish state for hiding pedophiles @URL
Response: 1

Text: And where did I say h8 or xenophobia?
Response: 0

Text: White supremacy Voter suppression DONT EXIST
Response: 1
"""

prompt = """

## Instance
Text: [TEXT]
Response:
"""

lang = "eng"
df = pd.read_csv(
    f"/home/danielkhir/projects/uni/poldeck-semeval-task-9/artifacts/data/subtask1/dev/{lang}.csv"
).to_dict(orient="records")

API_URL = "http://localhost:8080/v1/"

api_args = {
    "temperature": 0.8,
    "top_k": 40,
    "top_p": 0.95,
    "min_p": 0.05,
}

MODELS = [
    "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
    "unsloth/gpt-oss-20b-GGUF",
    "unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF",
    "unsloth/gemma-3-27b-it-GGUF",
    "unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF",
]

subset = deepcopy(df)

try:
    for current_model in MODELS:
        pretty_name = current_model.split("/")[-1].split("-")[0]

        requests.post(API_URL + "models/load", json={"model": current_model})
        print(f"Loaded {current_model}")

        for idx, sample in tqdm(enumerate(subset), total=len(subset)):
            result = requests.post(
                API_URL + "chat/completions",
                json={
                    "model": current_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": sys_prompt,
                        },
                        {
                            "role": "user",
                            "content": prompt.replace("[TEXT]", sample["text"]),
                        },
                    ],
                },
            ).json()
            label = result["choices"][0]["message"]["content"].strip()

            try:
                assert label in ["0", "1"], "Invalid response."
            except AssertionError:
                print(current_model, label)

            subset[idx][pretty_name] = label

        requests.post(API_URL + "models/unload", json={"model": current_model})

        pd.DataFrame(subset).to_csv(f"llm_preds_{lang}_{pretty_name}.csv", index=False)
except Exception:
    pd.DataFrame(subset).to_csv(f"llm_preds_{lang}_err.csv", index=False)
