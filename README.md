# Sentiment Analysis API

A real-time **Sentiment Analysis** project using NLP and FastAPI.  
This project demonstrates preprocessing, model training, and deployment in a professional pipeline.

---

## Features

- Text preprocessing with `TextPreprocessor` (cleaning, removing stopwords, URLs, punctuation)  
- TF-IDF + Logistic Regression classifier for sentiment analysis  
- REST API built with FastAPI for real-time predictions  
- Interactive Swagger UI for testing endpoints  

---

## Project Structure

```

sentiment_analysis_api/
│
├── data/                  # Sample datasets
│   └── sample_reviews.csv
├── src/                   # Core Python modules
│   ├── preprocess.py
│   ├── model.py
│   └── api.py
├── notebooks/             # Experimentation notebooks
├── model_sentiment.pkl    # Saved trained model
├── requirements.txt       # Python dependencies
└── README.md

````

---

## Installation

1. Clone repository:
```bash
git clone <your-repo-url>
cd sentiment_analysis_api
````

2. Create virtual environment:

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Mac/Linux
source venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Running the API

```bash
uvicorn src.api:app --reload
```

* Home endpoint: `GET /` → check API is running
* Predict endpoint: `POST /predict` → submit a review and get sentiment prediction

Example:

```json
POST /predict
{
  "review": "I love this product!"
}
```

Response:

```json
{
  "review": "I love this product!",
  "predicted_sentiment": "positive"
}
```

---

## Requirements

* Python 3.10+
* pandas, scikit-learn, joblib, fastapi, uvicorn, nltk

---

## Notes

* Ensure `model_sentiment.pkl` is present in the root folder
* You can extend the project by using advanced NLP models (e.g., BERT) or adding more preprocessing steps.
