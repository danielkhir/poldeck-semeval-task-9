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


# if using monolingual model, comment out all other languages
LANGUAGES = [
    "amh",
    "arb",
    "ben",
    "deu",
    "eng",
    "fas",
    "hau",
    "hin",
    "ita",
    "khm",
    "mya",
    "nep",
    "ori",
    "pan",
    "pol",
    "rus",
    "spa",
    "swa",
    "tel",
    "tur",
    "urd",
    "zho",
]


@dataclass
class Config:
    # Datasplit
    seed: int = 42
    test_size: float = 0.2
    train_batch_size: int = 32
    eval_batch_size: int = 32

    languages: list[str] = field(default_factory=lambda: deepcopy(LANGUAGES))

    # Hyperparams
    seq_max_len: int = 128
    epochs: int = 3
    learning_rate: float = 5e-5
    weight_decay: float = 0.001

    # Training flags
    backbone: str = BackboneType.XlmRobertaBase.value
    augment_de: bool = True
    weighted_random_sampling: bool = False

    # Logging and output
    log_to_wandb: bool = True
    run_notes: str = "Multilang GeneratedExamples"
    export_predictions: bool = True
    artifact_dir: Path = Path(
        "/home/danielkhir/projects/uni/poldeck-semeval-task-9/artifacts"
    )
    data_subset_folder: str = "train_merged_generated"

    def asdict(self):
        return asdict(self)
