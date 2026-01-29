from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path

MODELS = [
    # "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
    # "unsloth/gpt-oss-20b-GGUF",
    "unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF",
    # "unsloth/gemma-3-27b-it-GGUF",
    # "unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF",
]

SYSTEM_PROMPT_ST1 = """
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

SYSTEM_PROMPT_ST2 = """
## Instructions

- You are an experienced social media content moderator.
- Your job is to assess whether social media messages reflect attitude polarization.
- Polarization denotes stereotyping, vilification, dehumanization, deindividuation, or intolerance of other people's views, beliefs, and identities.
- Attitude polarization is the negative attitude that individuals or groups display towards individuals and groups outside their group while also showing blind support and solidarity towards people within their group.
- Speeches and articles that are shared on social media that incite division, groupism, hatred, conflict, and intolerance are classified as containing polarization.
- Given a target text snippet, predict the target types of polarization.
- Specifically, select whether each of the following categories applies: political, racial/ethnic, religious, gender/sexual, or other.
- In other words, label the text snippet with: Political (1) or No political polarization (0) Racial/Ethnic (1) or No racial/ethnic polarization (0) Religious (1) or No religious polarization (0) Gender/Sexual (1) or No gender/sexual polarization (0) Other (1) or No other polarization (0)
- A single text may be assigned more than one category if multiple polarization targets are present.
- If a text does not reflect polarization toward a given target, it must be assigned 0 for that target.
- Always consider the context and the overall meaning of the text, not just individual words or phrases.


## Examples

Text: If you disagree with imperialism, youre a supporter of imperialism
Response: 0,0,0,0,0

Text: Elon Musk is the Deep State
Response: 1,0,0,0,0

Text: Good time to be an antifascist, and a race traitor, and a class traitor, and a feminist
Response: 1,1,0,1,0

Text: Israel also uses human shields. And Hamas does not have the firepower to attack at the same level as Israel
Response: 1,1,1,0,0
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

LANGUAGES = ["eng", "deu"]


@dataclass
class Config:
    # Run settings
    subtask: int = 2
    languages: list[str] = field(default_factory=lambda: deepcopy(LANGUAGES))
    models: list[str] = field(default_factory=lambda: deepcopy(MODELS))
    system_prompt: str = field(init=False)
    user_message: str = USER_MESSAGE

    # API settings
    api_url: str = "http://localhost:8080/"
    api_args: dict = field(default_factory=lambda: deepcopy(API_ARGS))

    # Logging and output
    artifact_dir: Path = Path(
        "/home/danielkhir/projects/uni/poldeck-semeval-task-9/artifacts"
    )
    dataset_dir: str = "dev"
    export_labels: bool = True
    export_logprobs: bool = True

    def asdict(self):
        return asdict(self)

    def __post_init__(self):
        # Derived fields
        self.system_prompt = (
            SYSTEM_PROMPT_ST1 if self.subtask == 1 else SYSTEM_PROMPT_ST2
        )
        self.num_labels = 2 if self.subtask == 1 else 10  # one-hot
