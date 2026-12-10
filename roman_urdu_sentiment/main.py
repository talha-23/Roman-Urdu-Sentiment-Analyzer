
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from models.tfidf import create_tfidf
from models.naive_bayes import train_naive_bayes
from models.logistic_regression import train_logistic_regression
from models.save_models import save_models
from utils.preprocessing import prepare_dataset

df = pd.read_csv('data/cleaned_reviews_corrected.csv')

x = df['review']
y = df['sentiment']

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

train_features, test_features, vectorizer = create_tfidf(
    x_train,
    x_test
)

nb_model = train_naive_bayes(train_features, y_train)
nb_predictions = nb_model.predict(test_features)

lr_model = train_logistic_regression(train_features, y_train)
lr_predictions = lr_model.predict(test_features)

print('\nNAIVE BAYES RESULTS')
print('Accuracy:', accuracy_score(y_test, nb_predictions))
print(classification_report(y_test, nb_predictions))
print('Confusion Matrix:')
print(confusion_matrix(y_test, nb_predictions))

print('\nLOGISTIC REGRESSION RESULTS')
print('Accuracy:', accuracy_score(y_test, lr_predictions))
print(classification_report(y_test, lr_predictions))
print('Confusion Matrix:')
print(confusion_matrix(y_test, lr_predictions))

nb_report = classification_report(y_test, nb_predictions, output_dict=True)
lr_report = classification_report(y_test, lr_predictions, output_dict=True)

comparison = pd.DataFrame({
    'Model': ['Naive Bayes', 'Logistic Regression'],
    'Accuracy': [
        accuracy_score(y_test, nb_predictions),
        accuracy_score(y_test, lr_predictions)
    ],
    'Precision': [
        nb_report['macro avg']['precision'],
        lr_report['macro avg']['precision']
    ],
    'Recall': [
        nb_report['macro avg']['recall'],
        lr_report['macro avg']['recall']
    ],
    'F1 Score': [
        nb_report['macro avg']['f1-score'],
        lr_report['macro avg']['f1-score']
    ]
})

comparison.to_csv('results/model_comparison.csv', index=False)

labels = ['Negative', 'Neutral', 'Positive']

plt.figure(figsize=(7, 5))
sns.heatmap(
    confusion_matrix(y_test, nb_predictions, labels=labels),
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=labels,
    yticklabels=labels
)
plt.title('Naive Bayes Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('results/naive_bayes_confusion_matrix.png')
plt.close()

plt.figure(figsize=(7, 5))
sns.heatmap(
    confusion_matrix(y_test, lr_predictions, labels=labels),
    annot=True,
    fmt='d',
    cmap='Greens',
    xticklabels=labels,
    yticklabels=labels
)
plt.title('Logistic Regression Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('results/logistic_regression_confusion_matrix.png')
plt.close()

save_models(nb_model, lr_model, vectorizer)

print('\nMODEL COMPARISON')
print(comparison.to_string(index=False))

print('\nAll results saved successfully')
