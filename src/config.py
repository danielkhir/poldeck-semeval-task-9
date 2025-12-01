from dataclasses import dataclass
from enum import Enum


class BackboneType(Enum):
    BertBase = "bert-base-uncased"
    ModernBertBase = "answerdotai/ModernBERT-base"
    DebertaBase = "microsoft/deberta-base"
    DebertaV3Base = "microsoft/deberta-v3-base"


@dataclass
class Config:
    seed: int = 42
    test_size: float = 0.2
    log_to_wandb: bool = True
    backbone: str = BackboneType.DebertaV3Base.value
    epochs: int = 2
    learning_rate: float = 3e-5
    train_batch_size: int = 32
    eval_batch_size: int = 32
    weight_decay: float = 0 #1e-5

    artifact_file_path: str = (
        "/home/danielkhir/projects/uni/poldeck-semeval-task-9/artifacts"
    )

    augment_de: bool = True
