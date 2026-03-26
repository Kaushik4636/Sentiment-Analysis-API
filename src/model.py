import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
import joblib

from preprocess import TextPreprocessor

# Load dataset
df = pd.read_csv("../data/sample_reviews.csv")

# Clean text
processor = TextPreprocessor()
df['cleaned_review'] = df['review'].apply(processor.clean_text)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    df['cleaned_review'], df['sentiment'], test_size=0.2, random_state=42
)

# Build pipeline
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('clf', LogisticRegression(max_iter=500))
])

# Train
pipeline.fit(X_train, y_train)

# Evaluate
y_pred = pipeline.predict(X_test)
print("Classification Report:\n", classification_report(y_test, y_pred))

# Save the pipeline
joblib.dump(pipeline, "../model_sentiment.pkl")
print("Model saved as model_sentiment.pkl")