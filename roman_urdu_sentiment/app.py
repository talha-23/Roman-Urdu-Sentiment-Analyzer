import os
import streamlit as st
import pandas as pd
import altair as alt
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
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

html, body, .stApp, .stApp p, .stApp label, .stApp textarea, .stApp button {
    font-family: 'Inter', sans-serif;
}
.stApp {
    background:
        radial-gradient(700px 420px at 85% -5%, rgba(168,85,247,.20), transparent 70%),
        radial-gradient(600px 400px at 20% 105%, rgba(236,72,153,.12), transparent 70%),
        linear-gradient(160deg, #0F0C1D, #1A1333);
    background-attachment: fixed;
    color: #F3F0FF;
}
.block-container { max-width: 1250px; padding-top: 2.5rem; padding-bottom: 2rem; }
header[data-testid="stHeader"] { background: transparent; }
header[data-testid="stHeader"] * { color: #F3F0FF; }

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1E1540, #120E24);
    border-right: 1px solid rgba(255,255,255,.12);
}
section[data-testid="stSidebar"] * { color: #F3F0FF; }
.side-title, .main-heading, .section-heading, .metric-value, .sentiment {
    font-family: 'Space Grotesk', sans-serif;
}
.side-title { font-size: 24px; font-weight: 700; }
.side-subtitle { color: #C9BFEA !important; font-size: 13px; line-height: 1.7; }

.side-card, .result-card, .info-card, .st-key-review_panel {
    background: rgba(255,255,255,.06);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(255,255,255,.12);
    border-radius: 18px;
    box-shadow: 0 8px 30px rgba(0,0,0,.25), 0 0 24px rgba(168,85,247,.10);
}
.side-card { padding: 18px; margin-top: 22px; }
.side-card p { color: #DDD6F3; font-size: 13px; }
.st-key-review_panel { padding: 24px; }

.main-label { color: #C4B5FD; font-weight: 700; font-size: 12px; letter-spacing: 2px; }
.main-heading {
    font-size: clamp(32px, 5vw, 52px);
    font-weight: 700;
    line-height: 1.15;
    margin: 4px 0 8px;
    width: fit-content;
    background: linear-gradient(90deg, #A855F7, #EC4899, #10B981);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
}
.sub-heading { color: #C9BFEA; font-size: 16px; margin-bottom: 20px; }
.section-heading { color: #FFFFFF; font-size: 22px; font-weight: 700; margin: 22px 0 14px; }

.stTextArea label p { color: #F3F0FF !important; font-weight: 600; }
.stTextArea [data-baseweb="textarea"], .stTextArea [data-baseweb="base-input"] {
    background: transparent !important;
    border: none !important;
}
.stTextArea textarea {
    background: #130F27 !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    caret-color: #FFFFFF;
    border: 1px solid rgba(255,255,255,.20) !important;
    border-radius: 14px !important;
    font-size: 15px !important;
}
.stTextArea textarea:focus {
    border-color: #A855F7 !important;
    box-shadow: 0 0 0 3px rgba(168,85,247,.30) !important;
}
.stTextArea textarea::placeholder { color: #A9A0C9 !important; -webkit-text-fill-color: #A9A0C9 !important; }
.stTextArea [data-testid="InputInstructions"] { color: #C9BFEA; }

.stButton button {
    border-radius: 999px !important;
    transition: transform .2s, box-shadow .2s, border-color .2s;
}
.stButton button p { color: #FFFFFF !important; font-weight: 600; }
.st-key-samples button {
    background: rgba(255,255,255,.07) !important;
    border: 1px solid rgba(255,255,255,.18) !important;
    min-height: 36px;
}
.st-key-samples button:hover { border-color: #C084FC !important; box-shadow: 0 0 16px rgba(168,85,247,.45); }
.st-key-analyze button {
    background: linear-gradient(90deg, #7C3AED, #DB2777) !important;
    border: none !important;
    height: 50px;
}
.st-key-analyze button:hover { transform: translateY(-2px); box-shadow: 0 0 28px rgba(236,72,153,.60); }

.result-card, .info-card { transition: transform .25s, border-color .25s, box-shadow .25s; }
.result-card:hover, .info-card:hover {
    transform: translateY(-4px);
    border-color: rgba(192,132,252,.65);
    box-shadow: 0 10px 34px rgba(0,0,0,.30), 0 0 28px rgba(168,85,247,.35);
}
.result-card { padding: 24px 12px; text-align: center; min-height: 145px; margin-bottom: 8px; }
.info-card { padding: 20px; margin-bottom: 8px; }
.model-name { color: #DDD6F3; font-size: 14px; font-weight: 600; margin-bottom: 18px; }
.sentiment {
    display: inline-block;
    padding: 8px 22px;
    border-radius: 999px;
    border: 1px solid currentColor;
    font-size: 21px;
    font-weight: 700;
}
.positive { color: #6EE7B7; background: rgba(16,185,129,.16); box-shadow: 0 0 20px rgba(16,185,129,.55); }
.negative { color: #FDA4AF; background: rgba(244,63,94,.16); box-shadow: 0 0 20px rgba(244,63,94,.55); }
.neutral  { color: #FCD34D; background: rgba(245,158,11,.16); box-shadow: 0 0 20px rgba(245,158,11,.55); }

.metric-title { color: #C9BFEA; font-size: 13px; font-weight: 600; }
.metric-value { color: #FFFFFF; font-size: 30px; font-weight: 700; margin: 6px 0; }
.info-card .sentiment { font-size: 24px; margin: 6px 0; }

[data-testid="stAlert"] * { color: #F3F0FF !important; }
.stSpinner, .stSpinner * { color: #F3F0FF !important; }
hr { border-color: rgba(255,255,255,.14) !important; }
.footer { color: #B8AFD8; text-align: center; font-size: 12px; padding: 25px 0; }

@media (prefers-reduced-motion: reduce) {
    * { transition: none !important; }
    .result-card:hover, .info-card:hover, .st-key-analyze button:hover { transform: none; }
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading trained AI models...")
def load_models():
    nb = joblib.load("models/saved/naive_bayes.pkl")
    lr = joblib.load("models/saved/logistic_regression.pkl")
    svm = joblib.load("models/saved/linear_svm.pkl")
    vectorizer = joblib.load("models/saved/tfidf_vectorizer.pkl")

    path = "models/saved/transformer_model"
    weights_path = os.path.join(path, "model.safetensors")

    tokenizer, bert = None, None
    if os.path.exists(weights_path) and os.path.getsize(weights_path) > 1024:
        try:
            tokenizer = AutoTokenizer.from_pretrained(path)
            bert = AutoModelForSequenceClassification.from_pretrained(path)
            bert.eval()
        except Exception:
            tokenizer, bert = None, None

    return nb, lr, svm, vectorizer, tokenizer, bert


def analyze_review(review, models):
    nb, lr, svm, vectorizer, tokenizer, bert = models

    cleaned = clean_text(review)
    features = vectorizer.transform([cleaned])

    nb_result = nb.predict(features)[0]
    lr_result = lr.predict(features)[0]

    if bert is not None and tokenizer is not None:
        inputs = tokenizer(
            cleaned,
            truncation=True,
            padding=True,
            max_length=64,
            return_tensors="pt"
        )
        with torch.inference_mode():
            outputs = bert(**inputs)

        third_name = "Multilingual BERT"
        third_result = {
            0: "Negative",
            1: "Neutral",
            2: "Positive"
        }[torch.argmax(outputs.logits, dim=1).item()]
    else:
        third_name = "Linear SVM"
        third_result = svm.predict(features)[0]

    return {
        "Naive Bayes": nb_result,
        "Logistic Regression": lr_result,
        third_name: third_result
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
        <p>Linear SVM / Multilingual BERT</p>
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

SAMPLES = {
    "✨ Positive Sample": "product bohat acha hai quality zabardast hai, delivery bhi time pe mili",
    "💢 Negative Sample": "bilkul bekar product hai, paise zaya ho gaye, quality bohat kharab hai",
    "😐 Neutral Sample": "product theek hai, na zyada acha na zyada bura"
}
SENTIMENT_EMOJI = {"positive": "😊", "negative": "😠", "neutral": "😐"}


def use_sample(text):
    st.session_state["review_text"] = text


with st.container(key="review_panel"):
    with st.container(key="samples"):
        for column, (label, text) in zip(st.columns(3), SAMPLES.items()):
            column.button(label, on_click=use_sample, args=(text,), use_container_width=True)

    review = st.text_area(
        "Enter your Roman Urdu review",
        placeholder="Example: product bohat acha hai quality zabardast hai...",
        height=130,
        key="review_text"
    )

    analyze = st.button(
        "Analyze Sentiment",
        use_container_width=True,
        type="primary",
        key="analyze"
    )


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
                        <div class="sentiment {result.lower()}">{SENTIMENT_EMOJI.get(result.lower(), "")} {result}</div>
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
                <div class="sentiment {majority.lower()}">{SENTIMENT_EMOJI.get(majority.lower(), "")} {majority}</div>
                <p style="color:#DDD6F3;margin-top:12px;">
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
            <p style="color:#D8B4FE;font-weight:700;margin-top:10px;">
                Macro F1: {f1}%
            </p>
        </div>
        """, unsafe_allow_html=True)

st.markdown(
    '<div class="section-heading">Performance Comparison</div>',
    unsafe_allow_html=True
)

chart_data = comparison.melt("Model", var_name="Metric", value_name="Score")

chart = (
    alt.Chart(chart_data)
    .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
    .encode(
        x=alt.X("Model:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("Metric:N", sort=["Accuracy", "Macro F1"]),
        y=alt.Y("Score:Q", title="Score (%)", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color(
            "Metric:N",
            scale=alt.Scale(domain=["Accuracy", "Macro F1"], range=["#10B981", "#A855F7"]),
            legend=alt.Legend(orient="top", title=None)
        ),
        tooltip=["Model", "Metric", "Score"]
    )
    .properties(height=340, background="transparent")
    .configure_axis(
        labelColor="#E9E4FF", titleColor="#E9E4FF",
        gridColor="#342C55", domainColor="#5B5280", labelFontSize=12
    )
    .configure_legend(labelColor="#F3F0FF", labelFontSize=13)
    .configure_view(strokeWidth=0)
)

st.altair_chart(chart, use_container_width=True, theme=None)

st.markdown("""
<div class="footer">
    Roman Urdu Sentiment Analysis | Machine Learning & NLP Project
</div>
""", unsafe_allow_html=True)