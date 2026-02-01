from datetime import datetime
from pprint import pprint

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

import polardet.finetune.utils as utils
from polardet.finetune.config import BackboneType, Config
from polardet.finetune.dataset import (
    PolarizationDataset,
    get_data_splits,
)
from polardet.finetune.trainer import PolarizationTrainer


def finetune(config: Config = None):
    if config is None:
        config = Config()
    utils.set_deterministic(config.seed)

    # Setup run
    now = datetime.now().isoformat(timespec="minutes")
    if config.log_to_wandb:
        run = utils.init_wandb(config)
        run.notes = config.run_notes
        run_name = f"{now}.{run.name}"
    else:
        run_name = f"{now}.{utils.generate_random_run_name()}"

    # Sanity check config
    is_multilingual = config.backbone in [
        BackboneType.XlmRobertaBase.value,
        BackboneType.MDebertaV3Base.value,
    ]
    if not is_multilingual and "translated" not in config.train_dataset_dir:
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
        warmup_ratio=0.01,
    )

    # Define tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(config.backbone)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.backbone, num_labels=config.num_labels, problem_type=config.problem_type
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
    metric_fn = (
        utils.compute_metrics_multilabel
        if config.num_labels > 2
        else utils.compute_metrics_binary
    )
    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": val_dataset,
        "compute_metrics": metric_fn,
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
    if config.export_predictions:
        results = utils.run_inference(config, run_name)
        utils.export_submission(config, run_name, results)

    return run_name


if __name__ == "__main__":
    finetune()
