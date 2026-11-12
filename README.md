# Veritas
### Transformer-Based News Credibility Classification & Summarization

Veritas is an NLP-powered news analysis application that uses **DistilBERT** to classify news articles as Real or Fake and **BART** to generate concise summaries of articles classified as Real.

Built with PyTorch, Hugging Face Transformers, and Streamlit, the system combines contextual language understanding with abstractive text summarization to provide an interactive approach to analyzing news content.

Rather than relying on manually defined keywords or conventional text-matching techniques, Veritas uses transformer-based contextual representations to identify linguistic patterns associated with the two classification categories.

---

## Key Features

- **Transformer-Based Classification:** Fine-tuned DistilBERT model for binary news classification using contextual representations of article text.
- **Confidence-Based Predictions:** Displays model confidence scores alongside Real/Fake classification results.
- **Abstractive Summarization:** Integrates a BART-based summarization model to generate concise summaries of articles classified as Real.
- **Interactive Analysis:** Streamlit dashboard for submitting articles and viewing classification and summarization results.
- **Modular ML Pipeline:** Separates model training, inference, and application-level functionality.
- **Pretrained Model Integration:** Uses Hugging Face Transformers for tokenization, model loading, and inference.

---

## System Architecture

Veritas follows a two-stage NLP pipeline:

```text
          News Article Input
                  |
                  v
         Text Preprocessing
                  |
                  v
       DistilBERT Tokenizer
                  |
                  v
       Fine-Tuned DistilBERT
                  |
                  v
        Classification Layer
                  |
           +------+------+
           |             |
           v             v
         REAL           FAKE
           |             |
           v             v
      BART Model      Classification
           |             Result
           v
    Abstractive Summary
           |
           v
     Final Dashboard
```

### 1. News Classification — DistilBERT

The classification component uses `distilbert-base-uncased` as its pretrained backbone.

**Processing workflow:**

1. Accepts the news article as textual input.
2. Tokenizes the input using the DistilBERT tokenizer.
3. Converts tokens into contextual representations through the transformer encoder.
4. Passes the resulting representation through the classification head.
5. Produces logits for the two target classes: Real and Fake.
6. Converts the output scores into class predictions and confidence scores.

**Technical significance:**

DistilBERT is a compressed transformer architecture derived from BERT through knowledge distillation. It retains much of BERT's contextual language modelling capability while reducing model size and computational requirements.

Unlike traditional bag-of-words or keyword-based classifiers, transformer representations account for contextual relationships between words. This makes the model suitable for learning more complex linguistic patterns from news articles.

### 2. News Summarization — BART

Articles classified as Real are passed to a separate BART-based summarization model.

**Model:** `JordiAb/BART_news_summarizer`

**Processing workflow:**

1. Receives the original article text.
2. Tokenizes and encodes the input.
3. Uses BART's encoder-decoder architecture to generate a condensed representation of the article.
4. Produces a natural-language summary that retains key information.

**Technical significance:**

BART uses a bidirectional encoder and autoregressive decoder, making it suitable for sequence-to-sequence tasks such as abstractive summarization.

Unlike extractive summarization, which selects existing sentences, abstractive summarization generates new text to communicate the central information.

The classification and summarization components operate as separate models with distinct responsibilities.

### 3. Interactive Application — Streamlit

The Streamlit interface connects the classification and summarization components into a unified application.

It provides:
- News article input.
- Real/Fake classification results.
- Prediction confidence scores.
- Automatically generated summaries for articles classified as Real.
- An interactive interface for experimenting with different news inputs.

---

## Technology Stack

| Component | Technology | Purpose |
|---|---|---|
| Programming Language | Python | Application and ML implementation |
| Deep Learning | PyTorch | Model training and inference |
| NLP Framework | Hugging Face Transformers | Transformer models and tokenization |
| Classification | DistilBERT | Binary news classification |
| Summarization | BART | Abstractive text summarization |
| Application | Streamlit | Interactive dashboard |
| Data Processing | Pandas | Dataset loading and manipulation |

---

## Dataset

The project uses a news classification dataset comprising:

- `True.csv` — Articles labelled as Real.
- `Fake.csv` — Articles labelled as Fake.
- `news_dataset.csv` — Consolidated dataset used for experimentation.

Approximately 2,000 randomly sampled news articles were used in the project.

The dataset provides labelled examples for supervised learning, allowing the model to learn patterns associated with the two target categories.

---

## Project Structure

```text
Veritas/
│
├── dataset/
│   ├── Fake.csv
│   ├── True.csv
│   └── news_dataset.csv
│
├── DistilBERT_fake_news_model/
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer_config.json
│   ├── special_tokens_map.json
│   └── vocab.txt
│
├── model.py          # Model training pipeline
├── predict.py        # Streamlit application and inference
├── test_model.py     # Model testing script
├── requirements.txt  # Project dependencies
├── .gitignore
└── README.md
```

---

## Installation & Execution

### 1. Clone the repository

```bash
git clone https://github.com/yalamanchili-m/Fake-news-detection.git

cd Fake-news-detection
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the classification model (optional)

If you want to retrain the model:

```bash
python model.py
```

This executes the DistilBERT training pipeline. The saved model should be available in the expected model directory before running inference.

### 5. Launch the application

```bash
streamlit run predict.py
```

Open the local application at:

```text
http://localhost:8501
```

---

## Technical Significance

Veritas demonstrates the integration of two distinct transformer-based NLP tasks into a single application.

**Contextual Text Classification:** Applies pretrained transformer representations to supervised binary text classification rather than relying exclusively on manually engineered linguistic features.

**Knowledge Distillation:** Uses DistilBERT, a more compact alternative to BERT, demonstrating the application of model compression principles in practical NLP workflows.

**Sequence-to-Sequence Generation:** Integrates a separate encoder-decoder transformer for abstractive summarization, extending the application beyond classification.

**Multi-Model Integration:** Connects independently trained or pretrained NLP components through a shared application pipeline, demonstrating model orchestration at the application level.

**End-to-End ML Deployment:** Connects data, model inference, prediction presentation, and text generation through an interactive Streamlit application.

---

## Limitations & Scope

- Classification results reflect patterns learned from the training dataset and do not constitute independent verification of factual claims.
- Dataset size and composition can influence generalization to unseen topics, publishers, and writing styles.
- Confidence scores represent model output confidence, not guaranteed factual accuracy or calibrated probabilities.
- BART-generated summaries may omit relevant context or introduce inaccuracies and should be checked against the original article.
- The summarization workflow is conditional on the classifier's prediction and does not independently determine article credibility.

Veritas is intended as an experimental NLP application for exploring transformer-based news classification and summarization, not as a replacement for professional fact-checking.

---

**Built with Python, PyTorch, Hugging Face Transformers, DistilBERT, BART, and Streamlit.**
