
import joblib
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from utils.preprocessing import clean_text

lr_model = joblib.load("models/saved/logistic_regression.pkl")
nb_model = joblib.load("models/saved/naive_bayes.pkl")
vectorizer = joblib.load("models/saved/tfidf_vectorizer.pkl")

model_path = "models/saved/transformer_model"

tokenizer = AutoTokenizer.from_pretrained(model_path)
bert_model = AutoModelForSequenceClassification.from_pretrained(model_path)
bert_model.eval()

label_map = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

print("\nROMAN URDU SENTIMENT ANALYZER")
print("Type exit to close the program")

while True:
    review = input("\nEnter your review: ")

    if review.lower().strip() == "exit":
        print("Program closed")
        break

    if not review.strip():
        print("Please enter a review.")
        continue

    cleaned_review = clean_text(review)
    review_features = vectorizer.transform([cleaned_review])

    lr_result = lr_model.predict(review_features)[0]
    nb_result = nb_model.predict(review_features)[0]

    inputs = tokenizer(
        cleaned_review,
        truncation=True,
        padding=True,
        max_length=128,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = bert_model(**inputs)

    bert_result = label_map[torch.argmax(outputs.logits, dim=1).item()]

    print("\n" + "=" * 35)
    print("FINAL SENTIMENT:", lr_result.upper())
    print("=" * 35)
    print("Model comparison:")
    print("Logistic Regression:", lr_result)
    print("Naive Bayes:", nb_result)
    print("Multilingual BERT:", bert_result)
    print("=" * 35)
