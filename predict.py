"""Streamlit dashboard for Veritas."""

import streamlit as st

# Must be the first Streamlit command in the script.
st.set_page_config(page_title="Veritas · Fake News Detector", page_icon="🧠", layout="wide")

from inference import (  # noqa: E402  (import after set_page_config is intentional)
    CLASSIFIER_MODEL,
    SUMMARIZER_MODEL,
    load_classifier,
    load_summarizer,
    predict_news,
    summarization_lengths,
)


@st.cache_resource(show_spinner="Loading DistilBERT classifier…")
def get_classifier():
    return load_classifier()


@st.cache_resource(show_spinner="Loading BART summarizer…")
def get_summarizer():
    return load_summarizer()


try:
    tokenizer, model, model_source = get_classifier()
except Exception as exc:
    st.error(
        f"Unable to load the classifier: {exc}. "
        "Check the Space logs and confirm the model repository is reachable."
    )
    st.stop()

st.title("Fake News Detection System 🧠")
st.markdown(
    "This app uses **DistilBERT** to detect fake news and "
    "**BART** to summarize articles classified as real."
)
st.caption(f"Classifier: `{model_source}` · Summarizer: `{SUMMARIZER_MODEL}`")

st.subheader("Enter a news article below:")
news_input = st.text_area(
    "Paste full article text here",
    height=300,
    placeholder="Enter or paste your news article...",
)

if st.button("🔍 Analyze News"):
    if not news_input.strip():
        st.warning("Please enter some text to analyze.")
    else:
        with st.spinner("Analyzing..."):
            try:
                label, confidence, cleaned = predict_news(news_input, tokenizer, model)
            except Exception as exc:
                st.error(f"Classification failed: {exc}")
                st.stop()

        st.markdown("---")
        st.subheader("📊 Prediction Result:")
        if label == "real":
            st.success(f"📰 REAL News — Confidence: **{confidence:.2f}%**")
        else:
            st.error(f"🚨 FAKE News — Confidence: **{confidence:.2f}%**")

        if label == "real":
            try:
                with st.spinner("Summarizing real news..."):
                    summarizer = get_summarizer()
                    min_len, max_len = summarization_lengths(cleaned)
                    summary = summarizer(
                        cleaned,
                        max_length=max_len,
                        min_length=min_len,
                        do_sample=False,
                    )
                st.markdown("### 📝 Summary:")
                st.info(summary[0]["summary_text"])
            except Exception as exc:
                st.warning(f"Classification succeeded, but summarization failed: {exc}")
        else:
            st.markdown("### ⚠️ No summary generated for fake news.")

st.markdown("---")
st.caption("Veritas · Built with DistilBERT, BART and Streamlit")
