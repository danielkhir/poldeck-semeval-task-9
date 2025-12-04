from dataclasses import dataclass, asdict
from enum import Enum
from pathlib import Path


class BackboneType(Enum):
    BertBase = "bert-base-uncased"
    ModernBertBase = "answerdotai/ModernBERT-base"
    DebertaBase = "microsoft/deberta-base"
    DebertaV3Base = "microsoft/deberta-v3-base"
    DebertaV3Small = "microsoft/deberta-v3-small"


@dataclass
class Config():
    # Datasplit
    seed: int = 42
    test_size: float = 0.2
    train_batch_size: int = 32
    eval_batch_size: int = 32

    # Hyperparams
    seq_max_len: int = 64
    epochs: int = 1
    learning_rate: float = 5e-5
    weight_decay: float = 0.001

    # Training flags
    backbone: str = BackboneType.DebertaV3Base.value
    augment_de: bool = True
    weighted_random_sampling: bool = False

    # Logging and output
    log_to_wandb: bool = False
    run_notes: str = "test refactor"
    export_predictions: bool = False
    artifact_dir: Path = Path(
        "/home/danielkhir/projects/uni/poldeck-semeval-task-9/artifacts"
    )

    def asdict(self):
        return asdict(self)


