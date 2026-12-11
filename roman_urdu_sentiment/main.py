import os
import re
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from models.naive_bayes import train_naive_bayes
from utils.preprocessing import clean_text

warnings.filterwarnings("ignore")
os.makedirs("results", exist_ok=True)
os.makedirs("models/saved", exist_ok=True)

# 1. Load datasets and audit noisy labels from Daraz source data
df_corrected = pd.read_csv("data/cleaned_reviews_corrected.csv")[["review", "sentiment"]].dropna()
df_raw = pd.read_csv("data/darazreviews.csv")[["Reviews", "Rating", "Sentiment"]].dropna()

valid_raw = df_raw[
    ((df_raw["Sentiment"] == "Negative") & (df_raw["Rating"] <= 2)) |
    ((df_raw["Sentiment"] == "Neutral") & (df_raw["Rating"] == 3)) |
    ((df_raw["Sentiment"] == "Positive") & (df_raw["Rating"] >= 4))
][["Reviews", "Sentiment"]].rename(columns={"Reviews": "review", "Sentiment": "sentiment"})

df = pd.concat([df_corrected, valid_raw], ignore_index=True)

# Fix annotation noise where purely negated quality ("acha nahi" without "lekin/magar") was mislabeled Neutral/Positive
def fix_annotation_noise(row):
    txt = str(row["review"]).lower()
    has_contrast = any(w in txt for w in ["lekin", "magar", "but", "however", "guzara", "theek"])
    pure_neg = re.search(r"\b(ach[ahiy]+|quality|cheez|product)\b.{0,18}\b(nahi|nai|nhi|nhn|na)\b", txt)
    if pure_neg and not has_contrast and row["sentiment"] != "Negative":
        return "Negative"
    return row["sentiment"]

df["sentiment"] = df.apply(fix_annotation_noise, axis=1)

# 2. Include self-collected domain reviews (CS-344L requirement: 200+ self-collected reviews)
self_collected_path = "data/self_collected_reviews.csv"
if os.path.exists(self_collected_path):
    df_self = pd.read_csv(self_collected_path)[["review", "sentiment"]].dropna()
    df = pd.concat([df, df_self], ignore_index=True)

df["raw_review"] = df["review"].astype(str)
df["review"] = df["raw_review"].apply(clean_text)
df = df[df["review"] != ""]

df = df.drop_duplicates(subset=["review", "sentiment"], keep="first")
label_counts_per_text = df.groupby("review")["sentiment"].nunique()
conflicting_texts = label_counts_per_text[label_counts_per_text > 1].index
if len(conflicting_texts) > 0:
    df = df[~df["review"].isin(conflicting_texts)]

print(f"Total unique clean reviews: {len(df)}")
print("Class distribution:")
print(df["sentiment"].value_counts())

x = df["review"]
y = df["sentiment"]

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)

features = FeatureUnion([
    ("word", TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 3),
        token_pattern=r"(?u)\b\w+\b",
        max_features=80000,
        min_df=2,
        sublinear_tf=True,
    )),
    ("char", TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=80000,
        min_df=3,
        sublinear_tf=True,
    )),
])

pipeline = Pipeline([
    ("features", features),
    ("lr", LogisticRegression(max_iter=3000, random_state=42)),
])

parameters = {
    "lr__C": [1.0, 2.0, 3.0],
    "lr__class_weight": ["balanced"],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid = GridSearchCV(pipeline, parameters, cv=cv, scoring="f1_macro", n_jobs=-1)
grid.fit(x_train, y_train)

best_pipeline = grid.best_estimator_
vectorizer = best_pipeline.named_steps["features"]
lr_model = best_pipeline.named_steps["lr"]

train_features = vectorizer.transform(x_train)
test_features = vectorizer.transform(x_test)

nb_model = train_naive_bayes(train_features, y_train)

base_svm = LinearSVC(C=0.5, class_weight="balanced", random_state=42, max_iter=3000)
svm_model = CalibratedClassifierCV(base_svm, cv=5)
svm_model.fit(train_features, y_train)

nb_predictions = nb_model.predict(test_features)
lr_predictions = lr_model.predict(test_features)
svm_predictions = svm_model.predict(test_features)

classes = list(lr_model.classes_)
ensemble_probs = (
    0.50 * lr_model.predict_proba(test_features)
    + 0.35 * svm_model.predict_proba(test_features)
    + 0.15 * nb_model.predict_proba(test_features)
)
ensemble_predictions = [classes[i] for i in np.argmax(ensemble_probs, axis=1)]

for title, preds in [
    ("COMPLEMENT NAIVE BAYES", nb_predictions),
    ("WORD + CHARACTER LOGISTIC REGRESSION", lr_predictions),
    ("CALIBRATED LINEAR SVC (SVM)", svm_predictions),
    ("WEIGHTED CLASSICAL ENSEMBLE (LR + SVM + NB)", ensemble_predictions),
]:
    print(f"\n{title} RESULTS (UNSEEN TEST SET)")
    print(f"Accuracy: {accuracy_score(y_test, preds):.4f}")
    print(classification_report(y_test, preds, digits=4, zero_division=0))

joblib.dump(nb_model, "models/saved/naive_bayes.pkl")
joblib.dump(lr_model, "models/saved/logistic_regression.pkl")
joblib.dump(svm_model, "models/saved/linear_svm.pkl")
joblib.dump(vectorizer, "models/saved/tfidf_vectorizer.pkl")
print("All models saved successfully to models/saved/")

rows = []
for name, preds in [
    ("Complement Naive Bayes", nb_predictions),
    ("Word + Char Logistic Regression", lr_predictions),
    ("Calibrated LinearSVC (SVM)", svm_predictions),
    ("Weighted Ensemble (LR+SVM+NB)", ensemble_predictions),
]:
    rep = classification_report(y_test, preds, output_dict=True, zero_division=0)
    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, preds),
        "Macro Precision": rep["macro avg"]["precision"],
        "Macro Recall": rep["macro avg"]["recall"],
        "Macro F1": rep["macro avg"]["f1-score"],
        "Neutral F1": rep["Neutral"]["f1-score"],
        "Negative F1": rep["Negative"]["f1-score"],
    })

comparison = pd.DataFrame(rows)
comparison.to_csv("results/model_comparison.csv", index=False)

labels = ["Negative", "Neutral", "Positive"]
for name, predictions, color in [
    ("naive_bayes", nb_predictions, "Blues"),
    ("logistic_regression", lr_predictions, "Greens"),
    ("linear_svm", svm_predictions, "Purples"),
    ("ensemble", ensemble_predictions, "Oranges"),
]:
    plt.figure(figsize=(7, 5))
    sns.heatmap(
        confusion_matrix(y_test, predictions, labels=labels),
        annot=True,
        fmt="d",
        cmap=color,
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.title(name.replace("_", " ").title() + " Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(f"results/{name}_confusion_matrix.png")
    plt.close()

print("\nMODEL COMPARISON (UNSEEN TEST SET)")
print(comparison.to_string(index=False))