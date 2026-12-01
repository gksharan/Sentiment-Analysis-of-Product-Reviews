"""Small Streamlit interface for the trained review sentiment model."""

from pathlib import Path

import joblib
import streamlit as st

from train import clean_text


MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "sentiment_model.joblib"

st.set_page_config(page_title="Product Review Sentiment", page_icon="???")
st.title("Product Review Sentiment")
st.write("Enter an Amazon product review to classify its sentiment as positive, neutral, or negative.")

if not MODEL_PATH.exists():
    st.error("Trained model not found. Run `python train.py` first.")
    st.stop()


@st.cache_resource
def load_model():
    """Load once and reuse the fitted pipeline across Streamlit reruns."""
    return joblib.load(MODEL_PATH)


# Load before interaction and cache it, avoiding disk I/O on each analysis.
with st.spinner("Loading sentiment model?"):
    model = load_model()

review = st.text_area("Your review", placeholder="The product was excellent...")
if st.button("Analyze sentiment", type="primary"):
    cleaned = clean_text(review)
    if not cleaned:
        st.warning("Please enter a review containing some text.")
    else:
        with st.spinner("Analyzing your review?"):
            probabilities = model.predict_proba([cleaned])[0]
            best_index = int(probabilities.argmax())
            prediction = model.classes_[best_index]
            confidence = float(probabilities[best_index])

        message = f"Prediction: {prediction} (confidence: {confidence:.1%})"
        if prediction == "Positive":
            st.success(message)
        elif prediction == "Negative":
            st.error(message)
        else:
            st.info(message)
        st.caption("Confidence is an estimated class probability, not a guarantee. Very short or mixed reviews can be ambiguous.")
