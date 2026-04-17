import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# -------------------------------
# LOAD DATA
# -------------------------------
# Load dataset containing customer feedback and churn labels
df = pd.read_csv("enriched_dataset.csv")

# Prepare text column for NLP model
# - Replace missing values with empty string
# - Replace empty strings with "no feedback" so BERT always gets input
df["text"] = df["all_feedback_text"].fillna("")
df["text"] = df["text"].replace("", "no feedback")

# Convert churn_flag (True/False) → numerical labels (1/0)
df["label"] = df["churn_flag"].astype(int)


# -------------------------------
# TRAIN-VALIDATION SPLIT
# -------------------------------
# Split dataset into training and validation sets (80-20)
# Stratify ensures class balance is maintained in both sets
train_texts, val_texts, train_labels, val_labels = train_test_split(
    df["text"], df["label"],
    test_size=0.2,
    stratify=df["label"],
    random_state=42
)


# -------------------------------
# TOKENIZER
# -------------------------------
# Load pre-trained BERT tokenizer (converts text → tokens)
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")


# -------------------------------
# CUSTOM DATASET CLASS
# -------------------------------
# Converts raw text into BERT-compatible input tensors
class DatasetClass(Dataset):
    def __init__(self, texts, labels):
        # Tokenize text:
        # - truncation: cuts long text
        # - padding: ensures equal length
        # - max_length: max tokens per input
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding=True,
            max_length=128
        )
        self.labels = list(labels)

    def __getitem__(self, idx):
        # Convert each item into PyTorch tensors
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)


# Create dataset objects
train_dataset = DatasetClass(train_texts, train_labels)
val_dataset = DatasetClass(val_texts, val_labels)

# DataLoader handles batching and shuffling
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=8)


# -------------------------------
# MODEL SETUP
# -------------------------------
# Use GPU if available, else CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load pre-trained BERT model for classification
# num_labels=2 → binary classification (churn / no churn)
model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=2
).to(device)

# AdamW optimizer (recommended for transformers)
optimizer = AdamW(model.parameters(), lr=2e-5)


# -------------------------------
# TRAINING LOOP
# -------------------------------
epochs = 3  # Number of training iterations over dataset

for epoch in range(epochs):
    model.train()  # Set model to training mode
    total_loss = 0

    for batch in train_loader:
        # Move batch data to device (GPU/CPU)
        batch = {k: v.to(device) for k, v in batch.items()}

        # Forward pass: compute predictions and loss
        outputs = model(**batch)
        loss = outputs.loss

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1} Loss: {total_loss:.4f}")

    # -------------------------------
    # VALIDATION STEP
    # -------------------------------
    # Evaluate model performance after each epoch
    model.eval()  # Set model to evaluation mode
    preds, true = [], []

    with torch.no_grad():  # Disable gradient computation
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}

            outputs = model(**batch)
            logits = outputs.logits

            # Convert logits → predicted class (0 or 1)
            predictions = torch.argmax(logits, dim=1)

            preds.extend(predictions.cpu().numpy())
            true.extend(batch["labels"].cpu().numpy())

    print("\nValidation Report:")
    print(classification_report(true, preds))


# -------------------------------
# GENERATE BERT PROBABILITIES
# -------------------------------
# Use trained model to generate churn probability for entire dataset
model.eval()

full_dataset = DatasetClass(df["text"], df["label"])
full_loader = DataLoader(full_dataset, batch_size=8)

probs = []

with torch.no_grad():
    for batch in full_loader:
        batch = {k: v.to(device) for k, v in batch.items()}

        outputs = model(**batch)
        logits = outputs.logits

        # Convert logits → probabilities using softmax
        # Extract probability of class 1 (churn)
        p = torch.softmax(logits, dim=1)[:, 1]
        probs.extend(p.cpu().numpy())


# -------------------------------
# ADD BERT FEATURE
# -------------------------------
# Store churn probability from text as new feature
df["bert_score"] = probs


# -------------------------------
# SAVE FINAL DATASET
# -------------------------------
# Save dataset for use in ML model (XGBoost)
df.to_csv("bert_enriched_dataset.csv", index=False)

print("Saved: bert_enriched_dataset.csv with trained BERT scores")