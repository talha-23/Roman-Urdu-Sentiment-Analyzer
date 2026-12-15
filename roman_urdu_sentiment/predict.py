import os
import joblib
import numpy as np
import torch
from utils.preprocessing import clean_text, clean_text_bert

CLASSES = ["Negative", "Neutral", "Positive"]

lr_model = joblib.load("models/saved/logistic_regression.pkl")
nb_model = joblib.load("models/saved/naive_bayes.pkl")
vectorizer = joblib.load("models/saved/tfidf_vectorizer.pkl")

svm_path = "models/saved/linear_svm.pkl"
has_svm = os.path.exists(svm_path)
svm_model = joblib.load(svm_path) if has_svm else None

model_path = "models/saved/transformer_model"
weights_path = os.path.join(model_path, "model.safetensors")
has_bert = os.path.exists(weights_path) and os.path.getsize(weights_path) > 1024

if has_bert:
    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        bert_model = AutoModelForSequenceClassification.from_pretrained(model_path)
        bert_model.eval()
    except Exception:
        has_bert = False


def align_probs(model, features):
    raw_probs = model.predict_proba(features)[0]
    aligned = np.zeros(len(CLASSES))
    for idx, cls_name in enumerate(model.classes_):
        aligned[CLASSES.index(cls_name)] = raw_probs[idx]
    return aligned


def predict_sentiment(review: str):
    cleaned_classical = clean_text(review)
    review_features = vectorizer.transform([cleaned_classical])

    lr_probs = align_probs(lr_model, review_features)
    nb_probs = align_probs(nb_model, review_features)
    svm_probs = align_probs(svm_model, review_features) if has_svm else None

    lr_result = CLASSES[int(np.argmax(lr_probs))]
    nb_result = CLASSES[int(np.argmax(nb_probs))]
    svm_result = CLASSES[int(np.argmax(svm_probs))] if has_svm else "Not loaded"

    if has_bert:
        cleaned_bert = clean_text_bert(review)
        inputs = tokenizer(
            cleaned_bert,
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors="pt",
        )
        with torch.no_grad():
            outputs = bert_model(**inputs)
            bert_probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]
        bert_result = CLASSES[int(np.argmax(bert_probs))]

        if has_svm:
            ensemble_probs = 0.35 * lr_probs + 0.30 * bert_probs + 0.25 * svm_probs + 0.10 * nb_probs
        else:
            ensemble_probs = 0.50 * lr_probs + 0.35 * bert_probs + 0.15 * nb_probs
    else:
        bert_result = "Not loaded"
        if has_svm:
            ensemble_probs = 0.50 * lr_probs + 0.35 * svm_probs + 0.15 * nb_probs
        else:
            ensemble_probs = 0.75 * lr_probs + 0.25 * nb_probs

    final_idx = int(np.argmax(ensemble_probs))
    final_result = CLASSES[final_idx]
    confidence = float(ensemble_probs[final_idx])

    return {
        "cleaned_classical": cleaned_classical,
        "final": final_result,
        "confidence": confidence,
        "lr": (lr_result, lr_probs),
        "nb": (nb_result, nb_probs),
        "svm": (svm_result, svm_probs),
        "bert": (bert_result, bert_probs if has_bert else None),
    }


if __name__ == "__main__":
    print("\nROMAN URDU SENTIMENT ANALYZER (Trained Multi-Model Ensemble)")
    print("Type 'exit' to close the program")

    while True:
        review = input("\nEnter your review: ")
        if review.lower().strip() == "exit":
            print("Program closed")
            break
        if not review.strip():
            print("Please enter a review.")
            continue

        res = predict_sentiment(review)
        print("\n" + "=" * 54)
        print(f"Normalized Input     : {res['cleaned_classical']}")
        print(f"FINAL SENTIMENT      : {res['final'].upper()} ({res['confidence']:.1%})")
        print("-" * 54)
        print(f"Logistic Regression  : {res['lr'][0]} {np.round(res['lr'][1], 3)}")
        if res["svm"][1] is not None:
            print(f"Calibrated LinearSVC : {res['svm'][0]} {np.round(res['svm'][1], 3)}")
        print(f"Complement NB        : {res['nb'][0]} {np.round(res['nb'][1], 3)}")
        if res["bert"][1] is not None:
            print(f"Multilingual BERT    : {res['bert'][0]} {np.round(res['bert'][1], 3)}")
        else:
            print(f"Multilingual BERT    : {res['bert'][0]}")
        print("=" * 54)