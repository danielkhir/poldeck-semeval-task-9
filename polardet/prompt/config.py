from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path

MODELS = [
    "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
    "unsloth/gpt-oss-20b-GGUF",
    "unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF",
    "unsloth/gemma-3-27b-it-GGUF",
    "unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF",
]

SYSTEM_PROMPT = """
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

USER_MESSAGE = """

## Instance
Text: [TEXT]
Response:
"""

# Currently unused
API_ARGS = {
    "temperature": 0.8,
    "top_k": 40,
    "top_p": 0.95,
    "min_p": 0.05,
}


@dataclass
class Config:
    # Run settings
    lang: str = "eng"
    models: list[str] = field(default_factory=lambda: deepcopy(MODELS))
    system_prompt: str = SYSTEM_PROMPT
    user_message: str = USER_MESSAGE

    # API settings
    api_url: str = "http://localhost:8080/v1/"
    api_args: dict = field(default_factory=lambda: deepcopy(API_ARGS))

    # Logging and output
    artifact_dir: Path = Path(
        "/home/danielkhir/projects/uni/poldeck-semeval-task-9/artifacts"
    )

    def asdict(self):
        return asdict(self)
