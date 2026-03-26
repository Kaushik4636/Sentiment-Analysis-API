from fastapi import FastAPI
from pydantic import BaseModel
import joblib

# Load trained model
model_path = "model_sentiment.pkl"
pipeline = joblib.load(model_path)

# Initialize FastAPI app
app = FastAPI(title="Sentiment Analysis API", version="1.0")

# Request body schema
class Review(BaseModel):
    review: str

# Health check endpoint
@app.get("/")
def home():
    return {"message": "Sentiment Analysis API is running!"}

# Prediction endpoint
@app.post("/predict")
def predict_sentiment(data: Review):
    review_text = data.review
    prediction = pipeline.predict([review_text])[0]
    return {"review": review_text, "predicted_sentiment": prediction}