"""Shared model loading and inference helpers for Veritas.

Both the Streamlit app (``predict.py``) and the training script (``model.py``)
use the utilities here so preprocessing and label handling stay consistent.
"""

from __future__ import annotations

import os
import re
from typing import Tuple

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

# Public replacement for the original fine-tuned checkpoint, which was never
# committed to git (the repository's .gitignore excludes model binaries).
# Its config maps 0 -> Fake and 1 -> Real, matching the original app logic.
CLASSIFIER_MODEL = "therealcyberlord/fake-news-classification-distilbert"
SUMMARIZER_MODEL = "JordiAb/BART_news_summarizer"

LOCAL_CLASSIFIER_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "DistilBERT_fake_news_model"
)
MAX_TOKEN_LENGTH = 256

_WEIGHT_FILES = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
)


def cleaning_function(text: str) -> str:
    """Normalise article text before tokenisation."""
    text = str(text).lower()
    text = re.sub(r"\[.*?\]|\(.*?\)", "", text)
    text = re.sub(r"-", " ", text)
    text = re.sub(r"[^a-z0-9\s.,!?]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _local_weights_available() -> bool:
    return any(
        os.path.isfile(os.path.join(LOCAL_CLASSIFIER_DIR, name))
        for name in _WEIGHT_FILES
    )


def classifier_source() -> str:
    """Use local weights if the user restored them, otherwise the Hub model."""
    return LOCAL_CLASSIFIER_DIR if _local_weights_available() else CLASSIFIER_MODEL


def load_classifier():
    """Load the tokenizer and classifier, preferring local weights if present."""
    source = classifier_source()
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForSequenceClassification.from_pretrained(source)
    model.eval()
    return tokenizer, model, source


def load_summarizer():
    """Load the BART summarization pipeline on first use."""
    return pipeline(
        "summarization",
        model=SUMMARIZER_MODEL,
        tokenizer=SUMMARIZER_MODEL,
    )


def _label_name(model, index: int) -> str:
    """Resolve a model output index to 'real' or 'fake'."""
    id2label = getattr(model.config, "id2label", None) or {}
    raw = str(id2label.get(index, "LABEL_%d" % index)).strip().lower()
    if "real" in raw or raw in {"1", "label_1", "true"}:
        return "real"
    if "fake" in raw or raw in {"0", "label_0", "false"}:
        return "fake"
    # Fallback for the original project's implicit 1=REAL / 0=FAKE mapping.
    return "real" if index == 1 else "fake"


@torch.no_grad()
def predict_news(text: str, tokenizer, model) -> Tuple[str, float, str]:
    """Return (label, confidence percent, cleaned text) for an article."""
    cleaned = cleaning_function(text)
    if not cleaned:
        raise ValueError("Input contains no usable text after cleaning.")

    inputs = tokenizer(
        cleaned,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_TOKEN_LENGTH,
    )
    outputs = model(**inputs)
    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
    pred = int(torch.argmax(probs, dim=-1).item())
    confidence = float(probs[0, pred].item()) * 100.0
    return _label_name(model, pred), confidence, cleaned


def summarization_lengths(cleaned_text: str) -> Tuple[int, int]:
    """Compute valid min/max token lengths for BART generation."""
    word_count = max(1, len(cleaned_text.split()))
    min_len = min(32, max(10, int(word_count * 0.10)))
    max_len = max(min_len + 32, min(400, int(word_count * 0.20)))
    return min_len, max_len
