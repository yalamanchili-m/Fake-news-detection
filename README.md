# Fake News Detection Dashboard

A DistilBERT-based Fake News Detection System built using PyTorch and Streamlit.  
This project identifies whether a news article is Real or Fake and automatically summarizes real news articles.

---

## Project Structure

```
Fake News Dashboard/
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
├── model.py          # Script to train the DistilBERT model
├── predict.py        # Streamlit dashboard for prediction
├── test_model.py     # (Optional) Testing script
├── requirements.txt  # Python dependencies
├── .gitignore        # Ignored files
└── README.md         # Project documentation
```

---

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yalamanchili-m/Fake-news-detection.git
   cd Fake-news-detection
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate   # On Linux/Mac
   venv\Scripts\activate    # On Windows
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Train the model (optional if you already have a saved model):
   ```bash
   python model.py
   ```

5. Run the Streamlit application:
   ```bash
   streamlit run predict.py
   ```

---

## Features

- Uses DistilBERT for fake news detection.
- Displays confidence scores for predictions.
- Generates concise summaries for real news articles using the BART summarizer.
- User-friendly dashboard built with Streamlit.
- Modular design for easy updates and customization.

---

## Model Information

- **Base model:** distilbert-base-uncased  
- **Summarizer model:** JordiAb/BART_news_summarizer  
- **Dataset:** Approximately 2000 randomly sampled news articles.  

---

## Requirements

```
torch
transformers
streamlit
pandas
tqdm
```

Install the dependencies with:
```bash
pip install -r requirements.txt
```
