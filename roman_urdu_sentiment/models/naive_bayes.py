
from sklearn.naive_bayes import MultinomialNB

def train_naive_bayes(train_features, y_train):
    model = MultinomialNB()
    model.fit(train_features, y_train)
    return model
