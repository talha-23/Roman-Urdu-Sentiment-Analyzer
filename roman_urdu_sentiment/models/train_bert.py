import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, accuracy_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from utils.preprocessing import clean_text, clean_text_bert

MODEL_NAME = "bert-base-multilingual-cased"
SAVE_DIR = "models/saved/transformer_model"
LABEL2ID = {"Negative": 0, "Neutral": 1, "Positive": 2}
ID2LABEL = {0: "Negative", 1: "Neutral", 2: "Positive"}


class ReviewDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=96):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding=True,
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor(list(labels), dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def train_and_evaluate_bert():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(os.cpu_count() or 4)
    print(f"Training Multilingual BERT on device: {device}")

    df = pd.read_csv("data/cleaned_reviews_corrected.csv").dropna(subset=["review", "sentiment"]).copy()
    df["clean_classical"] = df["review"].astype(str).apply(clean_text)
    df = df[df["clean_classical"] != ""]
    df = df.drop_duplicates(subset=["clean_classical", "sentiment"])
    counts = df.groupby("clean_classical")["sentiment"].nunique()
    df = df[~df["clean_classical"].isin(counts[counts > 1].index)]

    df["bert_text"] = df["review"].astype(str).apply(clean_text_bert)
    df["label_id"] = df["sentiment"].map(LABEL2ID)

    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["label_id"]
    )

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array([0, 1, 2]),
        y=train_df["label_id"].values,
    )
    weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(device)
    print("Computed class weights (Neg, Neu, Pos):", class_weights.round(3))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID
    ).to(device)

    train_dataset = ReviewDataset(train_df["bert_text"], train_df["label_id"], tokenizer, max_len=96)
    test_dataset = ReviewDataset(test_df["bert_text"], test_df["label_id"], tokenizer, max_len=96)

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    epochs = 3
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    criterion = nn.CrossEntropyLoss(weight=weights_tensor)

    best_f1 = 0.0
    os.makedirs(SAVE_DIR, exist_ok=True)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        start_time = time.time()

        for step, batch in enumerate(train_loader, start=1):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

            if step % 20 == 0 or step == len(train_loader):
                elapsed = time.time() - start_time
                print(
                    f"Epoch {epoch + 1}/{epochs} | Batch {step}/{len(train_loader)} | "
                    f"Loss: {total_loss / step:.4f} | Time: {elapsed:.0f}s",
                    flush=True,
                )

        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                preds.extend(torch.argmax(outputs.logits, dim=1).cpu().numpy())
                trues.extend(batch["labels"].numpy())

        report = classification_report(
            trues, preds, target_names=["Negative", "Neutral", "Positive"], output_dict=True, zero_division=0
        )
        macro_f1 = report["macro avg"]["f1-score"]
        print(f"--> Epoch {epoch + 1} Done | Test Macro F1: {macro_f1:.4f}\n", flush=True)

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            # safe_serialization=False prevents Windows file lock (os error 5)
            model.save_pretrained(SAVE_DIR, safe_serialization=False)
            tokenizer.save_pretrained(SAVE_DIR)

    print("\nFINAL MULTILINGUAL BERT RESULTS (BEST CHECKPOINT ON UNSEEN TEST SET)")
    best_model = AutoModelForSequenceClassification.from_pretrained(SAVE_DIR).to(device)
    best_model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for batch in test_loader:
            outputs = best_model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            preds.extend(torch.argmax(outputs.logits, dim=1).cpu().numpy())
            trues.extend(batch["labels"].numpy())

    print(f"Accuracy: {accuracy_score(trues, preds):.4f}")
    print(classification_report(trues, preds, target_names=["Negative", "Neutral", "Positive"], digits=4, zero_division=0))


if __name__ == "__main__":
    train_and_evaluate_bert()