import optuna
from optuna.storages import RDBStorage
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from polardet.finetune.config import Config
from polardet.finetune.dataset import PolarizationDataset, get_data_splits
from polardet.finetune.utils import compute_metrics_binary, set_deterministic


def optuna_hp_space(trial: optuna.Trial):
    return {
        "num_train_epochs": trial.suggest_int("epoch", 2, 3),
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 5e-5, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 0.001, 0.1, log=True),
    }


config = Config()
set_deterministic(config.seed)
storage = RDBStorage(f"sqlite:///{config.artifact_dir}/optuna_trials.db")

X_train, X_val, y_train, y_val = get_data_splits(config)

tokenizer = AutoTokenizer.from_pretrained(config.backbone)

train_dataset = PolarizationDataset(
    X_train, y_train, tokenizer, max_length=config.seq_max_len
)
val_dataset = PolarizationDataset(
    X_val, y_val, tokenizer, max_length=config.seq_max_len
)


run_name = "optuna-1"

training_args = TrainingArguments(
    output_dir=config.artifact_dir.joinpath(f"models/{run_name}"),
    eval_strategy="epoch",
    save_strategy="no",
    logging_strategy="epoch",
    report_to="none",
    per_device_train_batch_size=32,
)


def model_init():
    return AutoModelForSequenceClassification.from_pretrained(
        config.backbone, num_labels=2
    )


def compute_objective(metrics):
    return metrics["eval_f1_macro"]


trainer = Trainer(
    model_init=model_init,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics_binary,
    data_collator=DataCollatorWithPadding(tokenizer),
)

best_run = trainer.hyperparameter_search(
    direction="maximize",
    backend="optuna",
    hp_space=optuna_hp_space,
    n_trials=10,
    compute_objective=compute_objective,
    storage=f"sqlite:///{config.artifact_dir}/optuna_trials.db",
    study_name="polarization",
    load_if_exists=True,
)
