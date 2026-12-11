# Roman Urdu Sentiment Analyzer

An NLP-based sentiment analysis system that classifies Roman Urdu customer reviews into three categories: **Positive**, **Negative**, and **Neutral**.

## Project Overview

This project uses Natural Language Processing (NLP) and Machine Learning techniques to understand customer opinions written in Roman Urdu.

It includes three sentiment classification models:

- Naive Bayes
- Logistic Regression
- Fine-tuned Multilingual BERT (`bert-base-multilingual-cased`)

The system also includes a rule-based correction layer for selected negative and neutral phrases.

## Features

- Roman Urdu text preprocessing and normalization
- Spam review filtering and duplicate removal
- Three-class sentiment classification
- TF-IDF feature extraction using word and character n-grams
- Logistic Regression and Naive Bayes classification
- Fine-tuned Multilingual BERT model
- Rule-based handling of selected negation and neutral phrases
- Interactive command-line prediction using `predict.py`
- Streamlit web dashboard using `app.py`
- Model comparison and confusion matrix generation

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- PyTorch
- Hugging Face Transformers
- Streamlit
- Matplotlib

## Dataset

The project uses Roman Urdu customer reviews collected from Daraz.

The cleaned and corrected dataset contains approximately **3,344 reviews** in the currently evaluated version.

The dataset contains three sentiment classes:

- Positive
- Negative
- Neutral

The data preprocessing pipeline removes spam reviews, missing values, empty reviews, and duplicate entries.

## Model Performance

The following results are from the previously evaluated test run.

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Naive Bayes | 61.58% | 31.05% |
| Logistic Regression | 79.37% | 73.85% |
| Multilingual BERT | 72.84% | 62.61% |

**Note:** These are individual model results. The rule-based correction layer can change selected final predictions, but its performance has not been independently evaluated. No ensemble accuracy is claimed.

## Project Structure

```text
Roman-Urdu-Sentiment-Analyzer/
│
└── roman_urdu_sentiment/
    ├── data/
    │   ├── darazreviews.csv
    │   └── cleaned_reviews_corrected.csv
    │
    ├── models/
    │   ├── naive_bayes.py
    │   ├── logistic_regression.py
    │   ├── tfidf.py
    │   ├── transformer.py
    │   └── saved/
    │       ├── naive_bayes.pkl
    │       ├── logistic_regression.pkl
    │       ├── tfidf_vectorizer.pkl
    │       └── transformer_model/
    │
    ├── utils/
    │   └── preprocessing.py
    │
    ├── results/
    │
    ├── app.py
    ├── main.py
    ├── predict.py
    └── requirements.txt
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/Roman-Urdu-Sentiment-Analyzer.git
cd Roman-Urdu-Sentiment-Analyzer/roman_urdu_sentiment
```

Replace `YOUR-USERNAME` with your GitHub username.

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

## Run the Application

### Command-line predictor

```bash
python predict.py
```

### Streamlit web dashboard

```bash
python -m streamlit run app.py
```

## Model Evaluation

The project evaluates its models using:

- Accuracy
- Precision
- Recall
- Macro F1 Score
- Confusion Matrices
- Classification Reports

These metrics help compare the performance of different classification approaches, particularly across the three sentiment classes.

## Team

- **Muhammad Talha** — AI Model and Algorithm Development
- **Anika Irshad** — Data Collection and Preprocessing
- **Sana Iram** — Evaluation, Interface and Report
- **Insha Khan** — Team Leader and Integration

## Project Purpose

The purpose of this project is to explore how NLP, Machine Learning, and Transformer-based models can classify customer feedback written in Roman Urdu.

It demonstrates the challenges of Roman Urdu text normalization, sentiment classification, negation handling, and evaluation of multiple machine learning approaches.
