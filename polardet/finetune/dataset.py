import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from finetune.config import Config


class PolarizationDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128, device="cuda"):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.device = device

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
            self.labels[idx], dtype=torch.long, device=self.device
        )

        return item


def get_polarization_data(file_path: str, lang: str = "en"):
    df = pd.read_csv(file_path)
    if lang == "de":
        texts = df["text_en"].tolist()
    else:
        texts = df["text"].tolist()

    labels = df["polarization"].tolist()
    ids = df["id"].tolist()

    return texts, labels, ids


def get_data_splits(config: Config):
    # Naive split
    texts, labels = [], []
    for lang in config.languages:
        file_path = config.artifact_dir.joinpath(
            f"data/subtask1/{config.data_subset_folder}/{lang}.csv"
        )
        texts_lang, labels_lang, _ = get_polarization_data(file_path)
        texts += texts_lang
        labels += labels_lang

    # TODO: cleaner condition
    if config.augment_de and config.languages == ["eng"]:
        file_path = config.artifact_dir.joinpath(
            "data/subtask1/train/deu_translated_local.csv"
        )
        texts_lang, labels_lang, _ = get_polarization_data(file_path, lang="de")
        texts += texts_lang
        labels += labels_lang

    X_train, X_val, y_train, y_val = train_test_split(
        texts, labels, test_size=config.test_size, random_state=config.seed
    )

    # # Split by language
    # X_train, X_val, y_train, y_val = [], [], [], []

    # for lang in config.languages:
    #     file_path = config.artifact_dir.joinpath(
    #         f"data/subtask1/{config.data_subset_folder}/{lang}.csv"
    #     )
    #     texts_lang, labels_lang, _ = get_polarization_data(file_path)

    #     X_t, X_v, y_t, y_v = train_test_split(
    #         texts_lang,
    #         labels_lang,
    #         test_size=config.test_size,
    #         random_state=config.seed,
    #     )

    #     X_train += X_t
    #     X_val += X_v
    #     y_train += y_t
    #     y_val += y_v

    return X_train, X_val, y_train, y_val
