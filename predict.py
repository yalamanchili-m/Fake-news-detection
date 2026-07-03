import re
import torch
import streamlit as st
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    pipeline
)

def cleaning_function(text):
    text = text.lower()
    text = re.sub(r"\[.*?\]|\(.*?\)", "", text)
    text = re.sub(r"[-]", " ", text)
    text = re.sub(r"[^a-z0-9\s.,!?]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

@st.cache_resource
def load_model():
    model_path = "./DistilBERT_fake_news_model"
    tokenizer = DistilBertTokenizer.from_pretrained(model_path)
    model = DistilBertForSequenceClassification.from_pretrained(model_path)
    model.eval()
    return tokenizer, model

tokenizer, model = load_model()

@st.cache_resource
def load_summarizer():
    return pipeline(
        "summarization",
        model="JordiAb/BART_news_summarizer",
        tokenizer="JordiAb/BART_news_summarizer"
    )

summarizer = load_summarizer()

def predict_news(text):
    cleaned_text = cleaning_function(text)
    inputs = tokenizer(cleaned_text, return_tensors="pt", truncation=True, padding=True, max_length=256)

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=1)
        pred = torch.argmax(probs, dim=1).item()

    label = "📰 REAL News" if pred == 1 else "🚨 FAKE News"
    confidence = probs[0][pred].item() * 100
    return label, confidence, cleaned_text

st.set_page_config(page_title="Fake News Detector", page_icon="🧠", layout="wide")

st.title("Fake News Detection System")
st.markdown("This app uses **DistilBERT** to detect fake news and summarizes real ones automatically.")

st.subheader("Enter a news article below:")
news_input = st.text_area("Paste full article text here", height=300, placeholder="Enter or paste your news article...")

if st.button("🔍 Analyze News"):
    if not news_input.strip():
        st.warning("Please enter some text to analyze.")
    else:
        with st.spinner("Analyzing..."):
            label, confidence, cleaned = predict_news(news_input)

        st.markdown("---")
        st.subheader("📊 Prediction Result:")
        if "REAL" in label:
            st.success(f"{label} — Confidence: **{confidence:.2f}%**")
        else:
            st.error(f"{label} — Confidence: **{confidence:.2f}%**")

        if "REAL" in label:
            with st.spinner("Summarizing real news..."):
                word_count = len(cleaned.split())
                min_len = max(150, int(word_count * 0.10))
                max_len = min(400, int(word_count * 0.20))
                summary = summarizer(
                    cleaned,
                    max_length=max_len,
                    min_length=min_len,
                    do_sample=False
                )
                summary_text = summary[0]['summary_text']

            st.markdown("### 📝 Summary:")
            st.info(summary_text)
        else:
            st.markdown("### ⚠️ No summary generated for fake news.")

st.markdown("---")
st.caption("Built using DistilBERT and Streamlit | © 2025 Fake News Detection Demo")