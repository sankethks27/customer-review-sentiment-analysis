import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# Project paths
ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

sys.path.insert(0, str(SRC))

# Import the existing project's inference components
from predict import load_selected
from tokenize_text import clean_text, encode_word, WordPiece
from model import predict as keras_predict


st.set_page_config(
    page_title="Customer Review Sentiment Analysis",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource(max_entries=1)
def get_model(model_key):
    return load_selected(ROOT, model_key)


@st.cache_resource
def get_word_vocabulary():
    path = ROOT / "data" / "processed" / "train_word_vocabulary.json"

    with open(path, encoding="utf-8") as file:
        return json.load(file)


@st.cache_resource
def get_wordpiece_tokenizer():
    return WordPiece(
        ROOT / "models" / "pretrained_bert" / "vocab.txt"
    )


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

def predict_sentiment(text, model_key, model):

    text = clean_text(text)

    if not text:
        raise ValueError("Please enter a valid review.")

    if model_key == "tfidf_logistic":

        probabilities = model.predict_proba([text])[0]

    elif model_key == "text_cnn":

        vocabulary = get_word_vocabulary()

        encoded = encode_word([text], vocabulary)

        probabilities = keras_predict(model, encoded)[0]

    else:

        tokenizer = get_wordpiece_tokenizer()

        encoded, _ = tokenizer.batch([text])

        probabilities = keras_predict(model, encoded)[0]

    labels = ["Negative", "Positive"]

    predicted_index = int(np.argmax(probabilities))

    return {
        "sentiment": labels[predicted_index],
        "negative_score": float(probabilities[0]),
        "positive_score": float(probabilities[1]),
        "confidence": float(np.max(probabilities))
    }


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("💬 Customer Review Sentiment Analysis")

st.markdown(
    """
    ### AI-Powered Customer Feedback Analysis

    Analyze customer reviews using Natural Language Processing,
    Deep Learning and Transformer-based machine learning models.

    **Portfolio Project 20 | Sanketh KS**
    """
)

st.divider()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("⚙️ Model Settings")

model_options = {
    "TextCNN (Recommended)": "text_cnn",
    "TF-IDF + Logistic Regression": "tfidf_logistic",
    "BERT Frozen": "bert_frozen",
    "BERT Fine-Tuned": "bert_finetuned"
}

selected_name = st.sidebar.selectbox(
    "Select Machine Learning Model",
    list(model_options.keys())
)

selected_model = model_options[selected_name]

st.sidebar.info(
    "TextCNN is the model selected using validation macro F1. "
    "Other models are provided for comparison."
)

st.sidebar.markdown("---")

st.sidebar.markdown(
    """
    **Technology Stack**

    - Python
    - Pandas and NumPy
    - Scikit-learn
    - TensorFlow / Keras
    - NLP
    - BERT
    - Streamlit
    """
)


# --------------------------------------------------
# MODEL METRICS
# --------------------------------------------------

col1, col2, col3, col4 = st.columns(4)

col1.metric("Customer Test Accuracy", "80.20%")
col2.metric("Macro F1 Score", "0.8020")
col3.metric("ROC-AUC", "0.9073")
col4.metric("Test Reviews", "298")

st.caption(
    "These are the recorded held-out customer test results "
    "for the validation-selected TextCNN model."
)

st.divider()


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

prediction_tab, comparison_tab, information_tab = st.tabs(
    [
        "🔍 Sentiment Prediction",
        "📊 Model Comparison",
        "ℹ️ About the Project"
    ]
)


# --------------------------------------------------
# SENTIMENT PREDICTION TAB
# --------------------------------------------------

with prediction_tab:

    st.subheader("Enter a Customer Review")

    review = st.text_area(
        "Customer Review",
        placeholder=(
            "Example: The product quality is excellent "
            "and delivery was very fast!"
        ),
        height=150,
        max_chars=5000
    )

    analyze = st.button(
        "Analyze Sentiment",
        type="primary",
        use_container_width=True
    )

    if analyze:

        if not review.strip():

            st.warning("Please enter a customer review.")

        else:

            try:

                with st.spinner(
                    f"Loading {selected_name} and analyzing review..."
                ):

                    model, metadata = get_model(selected_model)

                    result = predict_sentiment(
                        review,
                        selected_model,
                        model
                    )

                st.success("Sentiment analysis completed!")

                st.subheader("Prediction Result")

                if result["sentiment"] == "Positive":

                    st.success("😊 Positive Sentiment")

                else:

                    st.error("😞 Negative Sentiment")

                left, right = st.columns(2)

                left.metric(
                    "Negative Score",
                    f"{result['negative_score']:.2%}"
                )

                right.metric(
                    "Positive Score",
                    f"{result['positive_score']:.2%}"
                )

                st.markdown("### Sentiment Score Distribution")

                chart_data = pd.DataFrame({
                    "Sentiment": ["Negative", "Positive"],
                    "Score": [
                        result["negative_score"],
                        result["positive_score"]
                    ]
                }).set_index("Sentiment")

                st.bar_chart(chart_data)

                st.caption(
                    f"Model: {selected_name} | "
                    f"Model score: {result['confidence']:.2%}"
                )

                st.warning(
                    "This is a binary English review-sentence benchmark. "
                    "Neutral, mixed, sarcastic and other-domain reviews "
                    "are not reliably validated. Model scores are not "
                    "guarantees of correctness or calibrated probabilities."
                )

            except Exception as error:

                st.error(
                    "Prediction failed. Check the application logs "
                    "for the technical details."
                )

                st.exception(error)


# --------------------------------------------------
# MODEL COMPARISON TAB
# --------------------------------------------------

with comparison_tab:

    st.subheader("Held-Out Customer Test Performance")

    comparison = pd.DataFrame({
        "Model": [
            "TF-IDF + Logistic Regression",
            "TextCNN",
            "BERT Frozen",
            "BERT Fine-Tuned"
        ],
        "Accuracy": [
            81.21,
            80.20,
            66.44,
            76.85
        ],
        "Macro F1": [
            0.8121,
            0.8020,
            0.6644,
            0.7681
        ],
        "ROC-AUC": [
            0.9014,
            0.9073,
            0.7476,
            0.8217
        ]
    })

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Accuracy Comparison")

    st.bar_chart(
        comparison.set_index("Model")[["Accuracy"]]
    )

    st.caption(
        "Results are from the same held-out customer test partition. "
        "TextCNN remains the validation-selected model; test results "
        "are presented for descriptive comparison."
    )

    st.markdown("### External IMDb Evaluation")

    imdb = pd.DataFrame({
        "Model": [
            "TF-IDF + Logistic Regression",
            "TextCNN",
            "BERT Frozen",
            "BERT Fine-Tuned"
        ],
        "External Accuracy": [
            73.80,
            73.49,
            67.87,
            72.69
        ]
    })

    st.dataframe(
        imdb,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "IMDb results are a separate external domain-shift evaluation, "
        "not customer-domain performance."
    )


# --------------------------------------------------
# PROJECT INFORMATION TAB
# --------------------------------------------------

with information_tab:

    st.subheader("About This Project")

    st.markdown(
        """
        This project compares four sentiment classification models
        using real customer review sentence data.

        **Dataset:**
        UCI Sentiment Labelled Sentences.

        **Original sources:**
        - Amazon product reviews
        - Yelp restaurant reviews
        - IMDb movie reviews

        **Machine Learning Models:**
        - TF-IDF + Logistic Regression
        - TextCNN
        - Frozen BERT-Tiny
        - Partially fine-tuned BERT-Tiny

        **Evaluation:**
        - Accuracy
        - Precision
        - Recall
        - Macro F1
        - ROC-AUC
        - External domain evaluation

        **Dataset limitations:**

        The benchmark contains balanced positive and negative
        English sentences. It does not contain a neutral class
        and is not a representative sample of all customers.
        """
    )

    st.markdown(
        "[View GitHub Repository](https://github.com/"
        "sankethks27/customer-review-sentiment-analysis)"
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <div style="text-align:center">

    **Customer Review Sentiment Analysis**

    Built using Python, NLP, Deep Learning and Transformers.

    Developed by Sanketh KS

    </div>
    """,
    unsafe_allow_html=True
)
