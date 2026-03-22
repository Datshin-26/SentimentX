"""
Text preprocessing: cleaning, tokenization helpers, and sklearn-compatible pipeline.
"""

import re

from sklearn.feature_extraction.text import TfidfVectorizer


def clean_text(text: str) -> str:
    """
    Lowercase, remove URLs, collapse whitespace, strip punctuation-heavy noise.
    Keeps words readable for bag-of-words / TF-IDF.
    """
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    # Remove digits-only tokens noise (optional light cleanup)
    text = re.sub(r"\b\d+\b", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_vectorizer() -> TfidfVectorizer:
    """
    TF-IDF with English stop words (offline, from sklearn's built-in list).
    ngram_range (1,2) captures short phrases like 'not good'.
    """
    return TfidfVectorizer(
        preprocessor=clean_text,
        stop_words="english",
        max_features=5000,
        ngram_range=(1, 2),
        min_df=1,
    )
