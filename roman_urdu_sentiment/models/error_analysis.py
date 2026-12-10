
import os
import sys
import pandas as pd
import joblib
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from utils.preprocessing import clean_text

df = pd.read_csv("data/cleaned_reviews.csv")

nb_model = joblib.load("models/saved/naive_bayes.pkl")
lr_model = joblib.load("models/saved/logistic_regression.pkl")
vectorizer = joblib.load("models/saved/tfidf_vectorizer.pkl")

reviews = df["review"].astype(str).tolist()
actual = df["sentiment"].tolist()

cleaned_reviews = [clean_text(review) for review in reviews]
features = vectorizer.transform(cleaned_reviews)

nb_predictions = nb_model.predict(features)
lr_predictions = lr_model.predict(features)

model_path = "models/saved/transformer_model"

tokenizer = AutoTokenizer.from_pretrained(model_path)
bert_model = AutoModelForSequenceClassification.from_pretrained(model_path)
bert_model.eval()

bert_predictions = []

for i in range(0, len(cleaned_reviews), 16):
    batch = cleaned_reviews[i:i + 16]

    inputs = tokenizer(
        batch,
        truncation=True,
        padding=True,
        max_length=128,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = bert_model(**inputs)

    predictions = torch.argmax(outputs.logits, dim=1).tolist()
    bert_predictions.extend(predictions)

label_map = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

bert_predictions = [label_map[p] for p in bert_predictions]

results = pd.DataFrame({
    "Review": reviews,
    "Actual": actual,
    "Naive Bayes": nb_predictions,
    "Logistic Regression": lr_predictions,
    "Multilingual BERT": bert_predictions
})

results["NB Correct"] = results["Actual"] == results["Naive Bayes"]
results["LR Correct"] = results["Actual"] == results["Logistic Regression"]
results["BERT Correct"] = results["Actual"] == results["Multilingual BERT"]

os.makedirs("results", exist_ok=True)

results.to_csv("results/error_analysis.csv", index=False)

print("\nError Analysis Results")
print("Total reviews:", len(results))
print("Naive Bayes errors:", (~results["NB Correct"]).sum())
print("Logistic Regression errors:", (~results["LR Correct"]).sum())
print("Multilingual BERT errors:", (~results["BERT Correct"]).sum())

print("\nIncorrect predictions preview:")
print(
    results[~results["LR Correct"]][
        ["Review", "Actual", "Logistic Regression"]
    ].head(10).to_string(index=False)
)

print("\nError analysis saved successfully")

