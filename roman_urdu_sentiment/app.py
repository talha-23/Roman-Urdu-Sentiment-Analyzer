
import streamlit as st
import pandas as pd
import joblib
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from utils.preprocessing import clean_text

st.set_page_config(
    page_title="Roman Urdu Sentiment AI",
    page_icon="🌿",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

* {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #EAF5EF;
    color: #183C30;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #583483, #382052);
}

section[data-testid="stSidebar"] * {
    color: white !important;
}

.side-title {
    font-size: 25px;
    font-weight: 800;
    color: white;
}

.side-subtitle {
    color: #E3D4F5;
    font-size: 13px;
    line-height: 1.7;
}

.side-card {
    background: #694598;
    border: 1px solid #896AB0;
    padding: 18px;
    border-radius: 14px;
    margin-top: 22px;
}

.side-card p {
    color: #F0E8FA;
    font-size: 13px;
}

.main-label {
    color: #7041A6;
    font-weight: 800;
    font-size: 12px;
    letter-spacing: 2px;
}

.main-heading {
    color: #164C36;
    font-size: 36px;
    font-weight: 800;
    margin-top: 5px;
}

.sub-heading {
    color: #557466;
    font-size: 15px;
    margin-bottom: 25px;
}

.section-heading {
    color: #245D43;
    font-size: 22px;
    font-weight: 800;
    margin-top: 20px;
    margin-bottom: 15px;
}

.panel {
    background: #FFFFFF;
    border: 1px solid #CFE5D8;
    border-radius: 17px;
    padding: 24px;
    box-shadow: 0 5px 18px rgba(25, 90, 58, 0.06);
}

.stTextArea label {
    color: #245D43 !important;
    font-weight: 700 !important;
}

.stTextArea textarea {
    background: #F8FCF9 !important;
    color: #183C30 !important;
    -webkit-text-fill-color: #183C30 !important;
    border: 1px solid #BBD9C6 !important;
    border-radius: 12px !important;
    font-size: 15px !important;
}

.stTextArea textarea::placeholder {
    color: #718C7D !important;
    -webkit-text-fill-color: #718C7D !important;
}

.stButton button {
    background: #7041A6 !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    height: 48px;
    font-weight: 700;
}

.stButton button:hover {
    background: #583483 !important;
}

.stButton button p {
    color: white !important;
}

.result-card {
    background: #FFFFFF;
    border: 1px solid #CFE5D8;
    border-radius: 16px;
    padding: 23px 12px;
    text-align: center;
    min-height: 145px;
    box-shadow: 0 5px 18px rgba(25, 90, 58, 0.06);
}

.model-name {
    color: #557466;
    font-size: 13px;
    font-weight: 700;
    margin-bottom: 17px;
}

.sentiment {
    font-size: 25px;
    font-weight: 800;
}

.positive {
    color: #128052;
}

.negative {
    color: #C43D52;
}

.neutral {
    color: #A66B13;
}

.info-card {
    background: #FFFFFF;
    border: 1px solid #CFE5D8;
    border-radius: 15px;
    padding: 20px;
    box-shadow: 0 4px 15px rgba(25, 90, 58, 0.05);
}

.metric-title {
    color: #648071;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #245D43;
    font-size: 27px;
    font-weight: 800;
    margin-top: 7px;
}

[data-testid="stMetricValue"] {
    color: #245D43 !important;
}

[data-testid="stMetricLabel"] {
    color: #557466 !important;
}

[data-testid="stAlert"] {
    background: #F4EFFB;
    border: 1px solid #D8C6EB;
    color: #49306A;
}

[data-testid="stAlert"] p {
    color: #49306A !important;
}

[data-testid="stDataFrame"] {
    background: white;
}

hr {
    border-color: #CFE5D8;
}

.footer {
    color: #648071;
    text-align: center;
    font-size: 12px;
    padding: 25px 0;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading trained AI models...")
def load_models():
    nb = joblib.load("models/saved/naive_bayes.pkl")
    lr = joblib.load("models/saved/logistic_regression.pkl")
    vectorizer = joblib.load("models/saved/tfidf_vectorizer.pkl")

    path = "models/saved/transformer_model"

    tokenizer = AutoTokenizer.from_pretrained(path)
    bert = AutoModelForSequenceClassification.from_pretrained(path)
    bert.eval()

    return nb, lr, vectorizer, tokenizer, bert


def analyze_review(review, models):
    nb, lr, vectorizer, tokenizer, bert = models

    cleaned = clean_text(review)

    features = vectorizer.transform([cleaned])

    nb_result = nb.predict(features)[0]
    lr_result = lr.predict(features)[0]

    inputs = tokenizer(
        cleaned,
        truncation=True,
        padding=True,
        max_length=64,
        return_tensors="pt"
    )

    with torch.inference_mode():
        outputs = bert(**inputs)

    bert_result = {
        0: "Negative",
        1: "Neutral",
        2: "Positive"
    }[torch.argmax(outputs.logits, dim=1).item()]

    return {
        "Naive Bayes": nb_result,
        "Logistic Regression": lr_result,
        "Multilingual BERT": bert_result
    }


with st.sidebar:
    st.markdown(
        '<div class="side-title">🌿 RU SENTIMENT AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="side-subtitle">Roman Urdu Sentiment Analysis Platform</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")
    st.markdown("### Dashboard")
    st.markdown("Review Analysis")
    st.markdown("Model Performance")
    st.markdown("Project Overview")

    st.markdown("""
    <div class="side-card">
        <b>AI Models</b>
        <p>Naive Bayes</p>
        <p>Logistic Regression</p>
        <p>Multilingual BERT</p>
    </div>
    <div class="side-card">
        <b>Project Technology</b>
        <p>Natural Language Processing</p>
        <p>Machine Learning</p>
        <p>Python & Streamlit</p>
    </div>
    """, unsafe_allow_html=True)


st.markdown(
    '<div class="main-label">ARTIFICIAL INTELLIGENCE PLATFORM</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="main-heading">Sentiment Analysis Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-heading">Understand customer opinions through intelligent sentiment detection.</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-heading">Analyze Customer Review</div>',
    unsafe_allow_html=True
)

st.markdown('<div class="panel">', unsafe_allow_html=True)

review = st.text_area(
    "Enter your Roman Urdu review",
    placeholder="Example: product bohat acha hai quality zabardast hai...",
    height=130
)

analyze = st.button("Analyze Sentiment", use_container_width=True)

st.markdown('</div>', unsafe_allow_html=True)


if analyze:
    if not review.strip():
        st.warning("Please enter a review first.")

    else:
        try:
            with st.spinner("Analyzing your review..."):
                models = load_models()
                results = analyze_review(review, models)

            st.markdown(
                '<div class="section-heading">Model Predictions</div>',
                unsafe_allow_html=True
            )

            columns = st.columns(3)

            for column, (name, result) in zip(columns, results.items()):
                with column:
                    st.markdown(f"""
                    <div class="result-card">
                        <div class="model-name">{name}</div>
                        <div class="sentiment {result.lower()}">{result}</div>
                    </div>
                    """, unsafe_allow_html=True)

            counts = pd.Series(list(results.values())).value_counts()
            majority = counts.index[0]
            agreement = counts.iloc[0]

            st.markdown(
                '<div class="section-heading">Overall Analysis</div>',
                unsafe_allow_html=True
            )

            st.markdown(f"""
            <div class="info-card">
                <div class="metric-title">MAJORITY PREDICTION</div>
                <div class="metric-value">{majority}</div>
                <p style="color:#557466;">
                    {agreement} out of 3 models predicted this sentiment.
                </p>
            </div>
            """, unsafe_allow_html=True)

        except Exception as error:
            st.error(f"Error: {error}")


st.markdown("---")

st.markdown(
    '<div class="section-heading">Model Performance</div>',
    unsafe_allow_html=True
)

comparison = pd.DataFrame({
    "Model": [
        "Naive Bayes",
        "Logistic Regression",
        "Multilingual BERT"
    ],
    "Accuracy": [65.07, 72.99, 68.21],
    "Macro F1": [38.71, 68.65, 59.54]
})

col1, col2, col3 = st.columns(3)

for column, name, accuracy, f1 in zip(
    [col1, col2, col3],
    comparison["Model"],
    comparison["Accuracy"],
    comparison["Macro F1"]
):
    with column:
        st.markdown(f"""
        <div class="info-card">
            <div class="metric-title">{name}</div>
            <div class="metric-value">{accuracy}%</div>
            <div class="metric-title">Accuracy</div>
            <p style="color:#7041A6;font-weight:700;">
                Macro F1: {f1}%
            </p>
        </div>
        """, unsafe_allow_html=True)

st.markdown(
    '<div class="section-heading">Performance Comparison</div>',
    unsafe_allow_html=True
)

st.bar_chart(
    comparison.set_index("Model"),
    y=["Accuracy", "Macro F1"],
    color=["#23865C", "#8053B2"]
)

st.markdown("""
<div class="footer">
    Roman Urdu Sentiment Analysis | Machine Learning & NLP Project
</div>
""", unsafe_allow_html=True)
