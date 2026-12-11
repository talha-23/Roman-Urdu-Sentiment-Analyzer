import os
import joblib


def save_models(nb_model, lr_model, vectorizer, save_dir="models/saved"):
    os.makedirs(save_dir, exist_ok=True)
    joblib.dump(nb_model, os.path.join(save_dir, "naive_bayes.pkl"))
    joblib.dump(lr_model, os.path.join(save_dir, "logistic_regression.pkl"))
    joblib.dump(vectorizer, os.path.join(save_dir, "tfidf_vectorizer.pkl"))
    print(f"All models saved successfully to {save_dir}/")