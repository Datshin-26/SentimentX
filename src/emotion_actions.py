"""
Map model sentiment labels to emotions and recommended actions.

Sentiment classes from the classifier: positive, negative, neutral.
For negative text, we refine emotion using simple keyword hints (offline heuristics).
"""

from __future__ import annotations

import re
from typing import Tuple

# Words suggesting anger vs frustration (subset for demo / lab use)
ANGRY_HINTS = re.compile(
    r"\b(furious|angry|rage|hate|worst|rude|cheat|unacceptable|infuriat)\b",
    re.IGNORECASE,
)
FRUSTRATED_HINTS = re.compile(
    r"\b(frustrat|disappoint|tired|wait|slow|delay|crash|bug|hold)\b",
    re.IGNORECASE,
)


def refine_emotion(sentiment: str, text: str) -> str:
    """
    Map sentiment to emotion. Negative class is split into angry vs frustrated
    using keyword hints; defaults to angry if unclear.
    """
    sentiment = sentiment.lower().strip()
    if sentiment == "positive":
        return "happy"
    if sentiment == "neutral":
        return "neutral"
    if sentiment == "negative":
        if FRUSTRATED_HINTS.search(text) and not ANGRY_HINTS.search(text):
            return "frustrated"
        if ANGRY_HINTS.search(text):
            return "angry"
        return "angry"
    return "neutral"


def recommend_action(emotion: str) -> str:
    """
    Suggest a customer-facing action based on detected emotion.
    """
    emotion = emotion.lower().strip()
    actions = {
        "happy": "Send a thank-you note and offer a loyalty discount or referral bonus.",
        "angry": "Offer a sincere apology, acknowledge the issue, and escalate to a senior agent if needed.",
        "frustrated": "Apologize for the inconvenience, provide clear next steps, and offer a workaround or small compensation.",
        "neutral": "Acknowledge the message, ask one clarifying question, and share a relevant product tip.",
    }
    return actions.get(emotion, actions["neutral"])


def sentiment_emotion_action(sentiment: str, text: str) -> Tuple[str, str, str]:
    """Returns (sentiment_label, emotion, recommended_action)."""
    emotion = refine_emotion(sentiment, text)
    action = recommend_action(emotion)
    return sentiment, emotion, action
