import pandas as pd

comparison = pd.DataFrame({
    "Model": ["Naive Bayes", "Logistic Regression", "Multilingual BERT"],
    "Accuracy": [0.650746, 0.729851, 0.682090],
    "Precision": [0.721117, 0.671669, 0.599261],
    "Recall": [0.411221, 0.713136, 0.592045],
    "F1 Score": [0.387055, 0.686510, 0.595408]
})

comparison.to_csv("results/model_comparison.csv", index=False)

print(comparison.to_string(index=False))
print("\nFinal comparison saved successfully")
