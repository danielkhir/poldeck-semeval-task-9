from datetime import datetime
from pprint import pprint

import torch
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    pipeline,
)

from config import Config
from dataset import PolarizationDataset, get_polarization_data
from trainer import PolarizationTrainer
from utils import (
    compute_metrics,
    export_submission,
    generate_random_run_name,
    init_wandb,
    set_deterministic,
)


def load_data(config: Config):
    file_path = config.artifact_dir.joinpath("data/subtask1/train/eng.csv")
    texts, labels, _ = get_polarization_data(file_path)

    if config.augment_de:
        file_path = config.artifact_dir.joinpath(
            "data/subtask1/train/deu_translated_local.csv"
        )
        texts_de, labels_de, _ = get_polarization_data(file_path, lang="de")

        texts += texts_de
        labels += labels_de

    X_train, X_val, y_train, y_val = train_test_split(
        texts, labels, test_size=config.test_size, random_state=config.seed
    )
    return X_train, X_val, y_train, y_val


def run_inference(run_name: str, config: Config):
    texts, _, ids = get_polarization_data(
        config.artifact_dir.joinpath("data/subtask1/dev/eng.csv")
    )

    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = "cuda"

    pp = pipeline(
        "text-classification",
        model=config.artifact_dir.joinpath(f"models/{run_name}"),
        device=device,
    )
    preds = pp(texts)

    if config.export_predictions:
        export_submission(run_name, config.artifact_dir, preds, ids)

    return preds


if __name__ == "__main__":
    config = Config()
    set_deterministic(config.seed)

    # Setup run
    now = datetime.now().isoformat(timespec="minutes")
    if config.log_to_wandb:
        run = init_wandb()
        run.notes = config.run_notes
        run_name = f"{now}.{run.name}"
    else:
        run_name = f"{now}.{generate_random_run_name()}"

    # Sanity check config
    pprint(config)

    # Define training arguments
    training_args = TrainingArguments(
        output_dir=config.artifact_dir.joinpath(f"models/{run_name}"),
        num_train_epochs=config.epochs,
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.train_batch_size,
        per_device_eval_batch_size=config.eval_batch_size,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=100,
        disable_tqdm=False,
        report_to="wandb" if config.log_to_wandb else "none",
        run_name=run_name,
        # load_best_model_at_end=True,
        # fp16=True
        weight_decay=config.weight_decay,
    )

    # Define tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(config.backbone)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.backbone, num_labels=2
    )

    # Create datasets
    X_train, X_val, y_train, y_val = load_data(config)

    train_dataset = PolarizationDataset(
        X_train, y_train, tokenizer, max_length=config.seq_max_len
    )
    val_dataset = PolarizationDataset(
        X_val, y_val, tokenizer, max_length=config.seq_max_len
    )

    # Initialize the Trainer
    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": val_dataset,
        "compute_metrics": compute_metrics,
        "data_collator": DataCollatorWithPadding(tokenizer),
    }
    if config.weighted_random_sampling:
        trainer = PolarizationTrainer(**trainer_kwargs)
    else:
        trainer = Trainer(**trainer_kwargs)

    # Train the model
    trainer.train()
    trainer.save_model()

    # Log run
    if config.log_to_wandb:
        run.finish()

    # Run inference
    run_inference(run_name, config)
