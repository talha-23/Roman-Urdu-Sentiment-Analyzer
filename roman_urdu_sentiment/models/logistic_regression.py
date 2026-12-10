
from sklearn.linear_model import LogisticRegression

def train_logistic_regression(train_features, y_train):
    model = LogisticRegression(
        max_iter=1000,
        class_weight='balanced',
        random_state=42
    )

    model.fit(train_features, y_train)

    return model
