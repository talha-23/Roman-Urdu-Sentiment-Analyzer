
from sklearn.feature_extraction.text import TfidfVectorizer

def create_tfidf(train_reviews, test_reviews):
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2)
    )

    train_features = vectorizer.fit_transform(train_reviews)
    test_features = vectorizer.transform(test_reviews)

    return train_features, test_features, vectorizer
