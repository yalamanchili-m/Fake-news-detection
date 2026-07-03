import re
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader, random_split
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from torch.optim import AdamW
from tqdm import tqdm

def cleaning_function(text):
    text = text.lower()
    text = re.sub(r"\[.*?\]|\(.*?\)", "", text)
    text = re.sub(r"[-]", " ", text)
    text = re.sub(r"[^a-z0-9\s.,!?]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# Load and Preprocess Dataset
print("📂 Loading dataset...")
news_df = pd.read_csv('./dataset/news_dataset.csv')

# Use 2000 samples for faster training
news_df = news_df.sample(n=2000, random_state=42).reset_index(drop=True)

# Combine title and text, clean the text
news_df['combined'] = (news_df['title'].fillna('') + ' ' + news_df['text'].fillna('')).apply(cleaning_function)


labels = news_df['label'].astype(int).values

print(f"✅ Loaded {len(news_df)} samples.")


# Tokenization
print("🔠 Tokenizing text...")
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')

encodings = tokenizer(
    news_df['combined'].tolist(),
    truncation=True,
    padding=True,
    max_length=256
)

# Dataset Class
class NewsDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item


dataset = NewsDataset(encodings, labels)
train_size = int(0.9 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=8)

# Model & Optimizer
print("🧠 Loading DistilBERT model...")
model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2)
optimizer = AdamW(model.parameters(), lr=3e-5)
loss_fn = torch.nn.CrossEntropyLoss()

# Training
epochs = 2

for epoch in range(epochs):
    print(f"\n🚀 Epoch {epoch + 1}/{epochs}")
    model.train()
    total_loss = 0

    for batch in tqdm(train_loader, desc="Training"):
        optimizer.zero_grad()
        input_ids = batch['input_ids']
        attention_mask = batch['attention_mask']
        labels = batch['labels']

        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        total_loss += loss.item()

        loss.backward()
        optimizer.step()

    avg_loss = total_loss / len(train_loader)
    print(f"Average training loss: {avg_loss:.4f}")

    # Validation
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch['input_ids']
            attention_mask = batch['attention_mask']
            labels = batch['labels']

            outputs = model(input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    val_acc = correct / total
    print(f"✅ Validation Accuracy: {val_acc:.4f}")

# Save Model
save_path = './DistilBERT_fake_news_model'
model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)
print(f"\n💾 Model saved successfully at {save_path}")