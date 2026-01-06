from datetime import datetime
from pprint import pprint

import numpy as np
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    pipeline,
)

from finetune.config import BackboneType, Config
from finetune.dataset import (
    PolarizationDataset,
    get_data_splits,
    get_polarization_data,
)
from finetune.trainer import PolarizationTrainer
from finetune.utils import (
    compute_metrics,
    export_submission,
    generate_random_run_name,
    init_wandb,
    set_deterministic,
)


def run_inference(run_name: str, config: Config):
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = "cuda"

    pp = pipeline(
        "text-classification",
        model=config.artifact_dir.joinpath(f"models/{run_name}"),
        device=device,
    )

    for lang in config.languages:
        texts, _, ids = get_polarization_data(
            config.artifact_dir.joinpath(f"data/subtask1/dev/{lang}.csv")
        )

        preds = pp(texts)

        # transform labels
        pred_labels = np.array([p["label"] for p in preds])
        pred_labels = np.where(pred_labels == "LABEL_1", 1, 0)

        if config.export_predictions:
            export_submission(run_name, config.artifact_dir, pred_labels, ids, lang)


if __name__ == "__main__":
    config = Config()
    set_deterministic(config.seed)

    # Setup run
    now = datetime.now().isoformat(timespec="minutes")
    if config.log_to_wandb:
        run = init_wandb(config)
        run.notes = config.run_notes
        run_name = f"{now}.{run.name}"
    else:
        run_name = f"{now}.{generate_random_run_name()}"

    # Sanity check config
    if config.backbone != BackboneType.XlmRobertaBase.value:
        assert len(config.languages) == 1, (
            "Monolingual models only trainable on a single language."
        )
    pprint(config)

    # Define training arguments
    training_args = TrainingArguments(
        output_dir=config.artifact_dir.joinpath(f"models/{run_name}"),
        num_train_epochs=config.epochs,
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.train_batch_size,
        per_device_eval_batch_size=config.eval_batch_size,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=100,
        disable_tqdm=False,
        report_to="wandb" if config.log_to_wandb else "none",
        run_name=run_name,
        load_best_model_at_end=True,
        # fp16=True
        weight_decay=config.weight_decay,
    )

    # Define tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(config.backbone)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.backbone, num_labels=2
    )

    # Create datasets
    X_train, X_val, y_train, y_val = get_data_splits(config)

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
