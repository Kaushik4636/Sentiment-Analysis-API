import re
import nltk
from nltk.corpus import stopwords

# Download stopwords if not already done
nltk.download('stopwords')

class TextPreprocessor:
    def __init__(self, extra_stopwords=None):
        self.stop_words = set(stopwords.words('english'))
        if extra_stopwords:
            self.stop_words.update(extra_stopwords)

    def clean_text(self, text):
        """
        Clean input text:
        - Lowercase
        - Remove URLs
        - Remove punctuation & numbers
        - Remove stopwords
        """
        text = text.lower()
        text = re.sub(r"http\S+|www\S+|https\S+", '', text)  # remove URLs
        text = re.sub(r'[^a-z\s]', '', text)                  # remove punctuation/numbers
        tokens = text.split()
        tokens = [word for word in tokens if word not in self.stop_words]
        return " ".join(tokens)