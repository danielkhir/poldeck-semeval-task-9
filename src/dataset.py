import pandas as pd
import torch
from torch.utils.data import Dataset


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
