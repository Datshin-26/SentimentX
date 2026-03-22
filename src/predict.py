"""
Load trained model and predict sentiment, emotion, and recommended action.
"""

from __future__ import annotations

from pathlib import Path

import joblib

from src.emotion_actions import sentiment_emotion_action

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.joblib"
MODEL_PATH = MODEL_DIR / "naive_bayes_model.joblib"


class SentimentPredictor:
    """Wrapper around saved vectorizer + MultinomialNB."""

    def __init__(self, vectorizer_path: Path = VECTORIZER_PATH, model_path: Path = MODEL_PATH):
        self.vectorizer = joblib.load(vectorizer_path)
        self.model = joblib.load(model_path)

    def predict_sentiment(self, text: str) -> str:
        """Return predicted sentiment label."""
        X = self.vectorizer.transform([text])
        return str(self.model.predict(X)[0])

    def predict_full(self, text: str) -> dict:
        """Return sentiment, emotion, and action recommendation."""
        sentiment = self.predict_sentiment(text)
        _, emotion, action = sentiment_emotion_action(sentiment, text)
        return {
            "text": text,
            "sentiment": sentiment,
            "emotion": emotion,
            "recommended_action": action,
        }


def load_predictor() -> SentimentPredictor:
    """Load default artifacts from models/."""
    if not MODEL_PATH.is_file() or not VECTORIZER_PATH.is_file():
        raise FileNotFoundError(
            "Model files not found. Run: python -m src.train (from project root) "
            "or python src/train.py after cd into project."
        )
    return SentimentPredictor()
