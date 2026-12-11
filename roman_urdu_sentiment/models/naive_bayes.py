from sklearn.naive_bayes import ComplementNB
from sklearn.model_selection import GridSearchCV, StratifiedKFold


def train_naive_bayes(train_features, y_train):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(
        ComplementNB(),
        param_grid={"alpha": [0.1, 0.25, 0.5, 1.0, 2.0], "norm": [False]},
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
    )
    grid.fit(train_features, y_train)
    print(f"Best Naive Bayes params: {grid.best_params_} | CV Macro F1: {grid.best_score_:.4f}")
    return grid.best_estimator_