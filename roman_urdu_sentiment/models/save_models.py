
import joblib
import os

def save_models(nb_model, lr_model, vectorizer):
    os.makedirs('models/saved', exist_ok=True)

    joblib.dump(nb_model, 'models/saved/naive_bayes.pkl')
    joblib.dump(lr_model, 'models/saved/logistic_regression.pkl')
    joblib.dump(vectorizer, 'models/saved/tfidf_vectorizer.pkl')

    print('All models saved successfully')
