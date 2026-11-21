"""Training pipeline for the Veritas DistilBERT classifier.

Requires ``dataset/news_dataset.csv`` with ``title``, ``text`` and ``label``
columns (label 0 = Fake, label 1 = Real). The dataset is intentionally not
tracked in git; supply it locally before running this script.
"""

import os

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, random_split
from tqdm import tqdm
from transformers import DistilBertForSequenceClassification, DistilBertTokenizer

from inference import cleaning_function

DATA_PATH = "./dataset/news_dataset.csv"
SAVE_PATH = "./DistilBERT_fake_news_model"
BASE_MODEL = "distilbert-base-uncased"

ID2LABEL = {0: "Fake", 1: "Real"}
LABEL2ID = {"Fake": 0, "Real": 1}


class NewsDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def main():
    if not os.path.isfile(DATA_PATH):
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Add the Kaggle Fake/Real news CSVs as "
            "dataset/news_dataset.csv with columns: title, text, label."
        )

    print("📂 Loading dataset...")
    news_df = pd.read_csv(DATA_PATH)
    news_df = news_df.sample(n=min(2000, len(news_df)), random_state=42).reset_index(drop=True)
    news_df["combined"] = (
        news_df["title"].fillna("") + " " + news_df["text"].fillna("")
    ).apply(cleaning_function)
    labels = news_df["label"].astype(int).values
    print(f"✅ Loaded {len(news_df)} samples.")

    print("🔠 Tokenizing text...")
    tokenizer = DistilBertTokenizer.from_pretrained(BASE_MODEL)
    encodings = tokenizer(
        news_df["combined"].tolist(),
        truncation=True,
        padding=True,
        max_length=256,
    )

    dataset = NewsDataset(encodings, labels)
    train_size = int(0.9 * len(dataset))
    train_dataset, val_dataset = random_split(
        dataset, [train_size, len(dataset) - train_size]
    )
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8)

    print("🧠 Loading DistilBERT model...")
    model = DistilBertForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)

    for epoch in range(2):
        print(f"\n🚀 Epoch {epoch + 1}/2")
        model.train()
        total_loss = 0.0

        for batch in tqdm(train_loader, desc="Training"):
            optimizer.zero_grad()
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            loss = outputs.loss
            total_loss += loss.item()
            loss.backward()
            optimizer.step()

        print(f"Average training loss: {total_loss / len(train_loader):.4f}")

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for batch in val_loader:
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                )
                preds = torch.argmax(outputs.logits, dim=1)
                correct += (preds == batch["labels"]).sum().item()
                total += batch["labels"].size(0)
        print(f"✅ Validation Accuracy: {correct / total:.4f}")

    os.makedirs(SAVE_PATH, exist_ok=True)
    model.save_pretrained(SAVE_PATH)
    tokenizer.save_pretrained(SAVE_PATH)
    print(f"\n💾 Model saved successfully at {SAVE_PATH}")


if __name__ == "__main__":
    main()
