
# Roman Urdu Sentiment Analysis

An AI-powered sentiment analysis system that classifies Roman Urdu customer reviews into three categories: Positive, Negative, and Neutral.

## Project Overview

This project uses Natural Language Processing (NLP) and Machine Learning techniques to understand customer opinions expressed in Roman Urdu.

It compares three trained models:
- Naive Bayes
- Logistic Regression
- Multilingual BERT

## Features

- Roman Urdu review preprocessing
- Three-class sentiment classification
- Machine Learning and Transformer-based models
- Model performance comparison
- Confusion matrices and error analysis
- Interactive Streamlit web dashboard

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- PyTorch
- Hugging Face Transformers
- Streamlit
- Matplotlib

## Model Performance

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Naive Bayes | 65.07% | 38.71% |
| Logistic Regression | 72.99% | 68.65% |
| Multilingual BERT | 68.21% | 59.54% |

Logistic Regression achieved the highest accuracy and Macro F1 score in the current evaluation.

## Project Structure

```text
roman-urdu-sentiment-analysis/
│
├── data/
│   ├── darazreviews.csv
│   └── cleaned_reviews.csv
│
├── models/
│   ├── naive_bayes.py
│   ├── logistic_regression.py
│   ├── tfidf.py
│   ├── transformer.py
│   └── saved/
│
├── results/
│   ├── model_comparison.csv
│   ├── error_analysis.csv
│   └── confusion_matrices/
│
├── utils/
│   └── preprocessing.py
│
├── app.py
├── predict.py
├── main.py
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/roman-urdu-sentiment-analysis.git
```

Open the project folder:

```bash
cd roman-urdu-sentiment-analysis
```

Create a virtual environment:

```bash
python -m venv transformer_env
```

Activate it on Windows:

```bash
transformer_env\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app.py
```

## Model Results

The project evaluates models using:
- Accuracy
- Precision
- Recall
- Macro F1 Score
- Confusion Matrix
- Error Analysis

## Team

- Muhammad Talha — AI Model & Algorithm Development
- Anika Irshad — Data Collection & Preprocessing
- Sana Iram — Evaluation, Interface & Report
- Insha Khan — Team Leader & Integration

## Project Purpose

This project demonstrates how machine learning and NLP can be used to understand customer feedback written in Roman Urdu.
