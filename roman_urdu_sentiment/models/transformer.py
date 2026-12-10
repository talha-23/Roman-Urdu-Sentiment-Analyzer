
import pandas as pd
import numpy as np
import torch
import os
import matplotlib.pyplot as plt
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, ConfusionMatrixDisplay

model_name = "bert-base-multilingual-cased"

class review_dataset(Dataset):
    def __init__(self, reviews, labels, tokenizer):
        self.encodings = tokenizer(
            reviews,
            truncation=True,
            padding="max_length",
            max_length=128
        )
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {
            key: torch.tensor(value[index])
            for key, value in self.encodings.items()
        }
        item["labels"] = torch.tensor(self.labels[index])
        return item

def calculate_metrics(result):
    predictions = np.argmax(result.predictions, axis=1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        result.label_ids,
        predictions,
        average="macro",
        zero_division=0
    )

    accuracy = accuracy_score(result.label_ids, predictions)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

def train_transformer():
    df = pd.read_csv("data/cleaned_reviews_corrected.csv")

    label_map = {
        "Negative": 0,
        "Neutral": 1,
        "Positive": 2
    }

    df["label"] = df["sentiment"].map(label_map)
    df = df.dropna(subset=["label"])

    x_train, x_test, y_train, y_test = train_test_split(
        df["review"].tolist(),
        df["label"].astype(int).tolist(),
        test_size=0.2,
        random_state=42,
        stratify=df["label"]
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    train_data = review_dataset(x_train, y_train, tokenizer)
    test_data = review_dataset(x_test, y_test, tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=3
    )

    training_args = TrainingArguments(
        output_dir="results/transformer_training",
        num_train_epochs=2,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        learning_rate=2e-5,
        weight_decay=0.01,
        save_strategy="no",
        logging_steps=50,
        report_to="none",
        use_cpu=not torch.cuda.is_available()
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=test_data,
        compute_metrics=calculate_metrics
    )

    print("Transformer training started...")
    trainer.train()

    print("\nTransformer evaluation:")
    results = trainer.evaluate()
    print(results)

    predictions = trainer.predict(test_data)
    predicted_labels = np.argmax(predictions.predictions, axis=1)

    labels = [0, 1, 2]
    label_names = ["Negative", "Neutral", "Positive"]

    cm = confusion_matrix(
        y_test,
        predicted_labels,
        labels=labels
    )

    os.makedirs("results", exist_ok=True)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=label_names
    )

    display.plot(cmap="Purples")
    plt.title("Multilingual BERT Confusion Matrix")
    plt.tight_layout()
    plt.savefig("results/transformer_confusion_matrix.png")
    plt.close()

    os.makedirs("models/saved/transformer_model", exist_ok=True)

    trainer.save_model("models/saved/transformer_model")
    tokenizer.save_pretrained("models/saved/transformer_model")

    print("\nTransformer confusion matrix saved successfully")
    print("Transformer model saved successfully")

if __name__ == "__main__":
    train_transformer()
