from datetime import datetime
from pathlib import Path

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
from utils import compute_metrics, export_submission, init_wandb, set_deterministic

if __name__ == "__main__":
    config = Config()

    artifacts_path = Path(config.artifact_file_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_deterministic(config.seed)

    file_path = artifacts_path.joinpath("data/subtask1/train/eng.csv")
    texts, labels, _ = get_polarization_data(file_path)

    if config.augment_de:
        file_path = artifacts_path.joinpath("data/subtask1/train/deu_translated_local.csv")
        texts_de, labels_de, _ = get_polarization_data(file_path, lang="de")

        texts += texts_de
        labels += labels_de


    X_train, X_val, y_train, y_val = train_test_split(
        texts, labels, test_size=config.test_size, random_state=config.seed
    )

    run = init_wandb()
    now = datetime.now().isoformat(timespec="minutes")
    run_name = f"{now}.{run.name}"

    # Define training arguments
    training_args = TrainingArguments(
        output_dir=artifacts_path.joinpath(f"models/{run_name}"),
        num_train_epochs=config.epochs,
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.train_batch_size,
        per_device_eval_batch_size=config.eval_batch_size,
        eval_strategy="epoch",
        logging_steps=100,
        disable_tqdm=False,
        report_to="wandb",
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
    train_dataset = PolarizationDataset(X_train, y_train, tokenizer)
    val_dataset = PolarizationDataset(X_val, y_val, tokenizer)

    # Initialize the Trainer
    trainer = Trainer(
    # trainer = PolarizationTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        data_collator=DataCollatorWithPadding(tokenizer),
    )

    # Train the model
    trainer.train()

    # Evaluate the model on the validation set
    eval_results = trainer.evaluate()
    print(f"Macro F1 score on validation set: {eval_results['eval_f1_macro']}")

    trainer.save_model()

    # Log run
    run.finish()

    # Run inference
    texts, _, ids = get_polarization_data(
        artifacts_path.joinpath("data/subtask1/dev/eng.csv")
    )

    pp = pipeline(
        "text-classification",
        model=artifacts_path.joinpath(f"models/{run_name}"),
        device=device,
    )
    preds = pp(texts)

    export_submission(run_name, artifacts_path, preds, ids)
