import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from polardet.finetune.config import Config
from polardet.Translate.main import translate_texts_using_llm


class PolarizationDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128, device="cuda"):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.device = device

        self.is_multilabel = isinstance(labels[0], list)
        self.label_dtype = torch.float if self.is_multilabel else torch.long

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding=False,  # Collator takes care of padding
            max_length=self.max_length,
            return_tensors="pt",
        )

        # Ensure consistent tensor conversion for all items
        item = {key: encoding[key].squeeze().to(self.device) for key in encoding.keys()}
        item["label"] = torch.tensor(
            self.labels[idx], dtype=self.label_dtype, device=self.device
        )

        return item


def get_polarization_data(file_path: str, label_names: list[str]):
    df = pd.read_csv(file_path)

    ids = df["id"].tolist()
    texts = df["text"].tolist()

    if len(label_names) == 1:
        labels = df[label_names[0]].tolist()
    else:
        labels = df[label_names].values.tolist()

    return texts, labels, ids


def get_data_splits(config: Config):
    # Split by language
    X_train, X_val, y_train, y_val = [], [], [], []

    for lang in config.languages:
        # Get train data
        train_file_path = config.artifact_dir.joinpath(
            f"data/subtask{config.subtask}/{config.train_dataset_dir}/{lang}.csv"
        )
        X_t, y_t, _ = get_polarization_data(train_file_path, config.labels)
        
        # Apply translation to training data if enabled
        if config.translate_to_english and config.use_llm_translation and lang != "eng":
            print(f"Translating {lang} training data to English...")
            try:
                train_df = pd.DataFrame({"text": X_t, "id": range(len(X_t))})
                if hasattr(config, 'model_type'):
                    model_name = config.model_type
                else:
                    model_name = "qwen"
                
                translated_df = translate_texts_using_llm(
                    train_df, lang, model_name=model_name, artifact_dir=train_file_path
                )
                X_t = translated_df["text"].tolist()
                print(f"Successfully translated {len(X_t)} training texts from {lang} to English")
            except Exception as e:
                print(f"Translation failed for {lang} training data: {e}")
                print("Continuing with original text...")

        # Get eval data
        eval_file_path = config.artifact_dir.joinpath(
            f"data/subtask{config.subtask}/{config.eval_dataset_dir}/{lang}.csv"
        )
        X_v, y_v, _ = get_polarization_data(eval_file_path, config.labels)
        
        # Apply translation to validation data if enabled
        if config.translate_to_english and config.use_llm_translation and lang != "eng":
            print(f"Translating {lang} validation data to English...")
            try:
                val_df = pd.DataFrame({"text": X_v, "id": range(len(X_v))})
                if hasattr(config, 'model_type'):
                    model_name = config.model_type
                else:
                    model_name = "qwen"
                
                translated_df = translate_texts_using_llm(
                    val_df, lang, model_name=model_name, artifact_dir=eval_file_path
                )
                X_v = translated_df["text"].tolist()
                print(f"Successfully translated {len(X_v)} validation texts from {lang} to English")
            except Exception as e:
                print(f"Translation failed for {lang} validation data: {e}")
                print("Continuing with original text...")

        X_train += X_t
        X_val += X_v
        y_train += y_t
        y_val += y_v

    return X_train, X_val, y_train, y_val
