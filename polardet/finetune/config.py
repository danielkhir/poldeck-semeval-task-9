from copy import deepcopy
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path


class BackboneType(Enum):
    BertBase = "bert-base-uncased"
    ModernBertBase = "answerdotai/ModernBERT-base"
    DebertaBase = "microsoft/deberta-base"
    DebertaV3Base = "microsoft/deberta-v3-base"
    DebertaV3Small = "microsoft/deberta-v3-small"
    XlmRobertaBase = "FacebookAI/xlm-roberta-base"
    MDebertaV3Base = "microsoft/mdeberta-v3-base"


# if using monolingual model, comment out all other languages
LANGUAGES = [
    # "amh",
    # "arb",
    # "ben",
    "deu",
    "eng",
    # "fas",
    # "hau",
    # "hin",
    # "ita",
    # "khm",
    # "mya",
    # "nep",
    # "ori",
    # "pan",
    # "pol",
    # "rus",
    # "spa",
    # "swa",
    # "tel",
    # "tur",
    # "urd",
    # "zho",
]

LABELS = {
    1: ["polarization"],
    2: ["political", "racial/ethnic", "religious", "gender/sexual", "other"],
    3: [
        "stereotype",
        "vilification",
        "dehumanization",
        "extreme_language",
        "lack_of_empathy",
        "invalidation",
    ],
}


@dataclass
class Config:
    # Task definition
    subtask: int = 2
    languages: list[str] = field(default_factory=lambda: deepcopy(LANGUAGES))

    # Task definition (derived fields)
    labels: list[str] = field(init=False)
    num_labels: int = field(init=False)
    problem_type: str = field(init=False)

    # Datasplit
    seed: int = 42
    test_size: float = 0.2
    train_batch_size: int = 32
    eval_batch_size: int = 32

    # Hyperparams
    seq_max_len: int = 128
    epochs: int = 3
    learning_rate: float = 5e-5
    weight_decay: float = 0.001

    # Training flags
    backbone: str = BackboneType.XlmRobertaBase.value
    weighted_random_sampling: bool = False

    # Eval flags
    eval_multilabel_threshold: float = 0.3

    # Logging and output
    log_to_wandb: bool = True
    run_notes: str = "Multilang GeneratedExamples"
    export_predictions: bool = True
    artifact_dir: Path = Path(__file__).resolve().parents[2] / "artifacts"
    train_dataset_dir: str = "train"
    eval_dataset_dir: str = "dev"
    test_dataset_dir: str = "test"

    def __post_init__(self):
        # Derived fields
        self.labels = deepcopy(LABELS[self.subtask])
        self.num_labels = 2 if self.subtask == 1 else len(self.labels)
        self.problem_type = (
            f"{'multi' if self.num_labels > 2 else 'single'}_label_classification"
        )

    def asdict(self):
        config_dict = asdict(self)
        config_dict["artifact_dir"] = str(config_dict["artifact_dir"])
        return config_dict
