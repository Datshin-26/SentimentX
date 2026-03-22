"""
Train Multinomial Naive Bayes on TF-IDF features; evaluate and save artifacts.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
import pandas as pd

from src.preprocess import build_vectorizer
from src.emotion_actions import sentiment_emotion_action

# Project paths
ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = ROOT / "data" / "reviews.csv"
MODEL_DIR = ROOT / "models"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.joblib"
MODEL_PATH = MODEL_DIR / "naive_bayes_model.joblib"
PLOT_PATH = MODEL_DIR / "confusion_matrix.png"
ACCURACY_PLOT_PATH = MODEL_DIR / "accuracy_bar.png"


def load_dataset(csv_path: Path) -> tuple[list[str], list[str]]:
    """Load text and sentiment labels from CSV (expects columns: text, sentiment)."""
    df = pd.read_csv(csv_path)
    if "text" not in df.columns or "sentiment" not in df.columns:
        raise ValueError("CSV must contain 'text' and 'sentiment' columns.")
    texts = df["text"].astype(str).tolist()
    labels = df["sentiment"].astype(str).str.lower().str.strip().tolist()
    return texts, labels


def train_and_evaluate(
    texts: list[str],
    labels: list[str],
    test_size: float = 0.25,
    random_state: int = 42,
) -> tuple:
    """
    Split data, fit TF-IDF on train only, train MultinomialNB, predict on test.
    Returns classifier, vectorizer, raw test texts, true labels, predicted labels.
    """
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            texts, labels, test_size=test_size, random_state=random_state, stratify=labels
        )
    except ValueError:
        # Too few samples per class for stratification
        X_train, X_test, y_train, y_test = train_test_split(
            texts, labels, test_size=test_size, random_state=random_state
        )

    vectorizer = build_vectorizer()
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    clf = MultinomialNB(alpha=1.0)
    clf.fit(X_train_tfidf, y_train)
    y_pred = clf.predict(X_test_tfidf)

    return clf, vectorizer, X_test, y_test, y_pred


def plot_confusion_matrix(y_true: list[str], y_pred: list[str], out_path: Path) -> None:
    """Save confusion matrix heatmap (offline matplotlib)."""
    labels_sorted = sorted(set(y_true) | set(y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels_sorted)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=labels_sorted,
        yticklabels=labels_sorted,
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion Matrix (Naive Bayes)",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_accuracy_bar(accuracy: float, out_path: Path) -> None:
    """Simple bar chart of holdout accuracy (matplotlib, offline)."""
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(["Holdout accuracy"], [accuracy], color="steelblue", edgecolor="black")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Naive Bayes — test accuracy")
    ax.text(0, accuracy + 0.03, f"{accuracy:.3f}", ha="center", fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_training(data_path: Path = DATA_CSV, test_size: float = 0.25) -> None:
    """Load data, train, evaluate, save model + confusion matrix plot."""
    texts, labels = load_dataset(data_path)
    clf, vectorizer, X_test, y_test, y_pred = train_and_evaluate(
        texts, labels, test_size=test_size
    )

    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")
    print("\nClassification report:\n")
    print(classification_report(y_test, y_pred, zero_division=0))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(clf, MODEL_PATH)
    print(f"\nSaved vectorizer -> {VECTORIZER_PATH}")
    print(f"Saved model -> {MODEL_PATH}")

    plot_confusion_matrix(y_test, y_pred, PLOT_PATH)
    print(f"Saved confusion matrix plot -> {PLOT_PATH}")

    plot_accuracy_bar(acc, ACCURACY_PLOT_PATH)
    print(f"Saved accuracy bar chart -> {ACCURACY_PLOT_PATH}")

    # Demo: emotion + action on one test example
    sample_text = X_test[0]
    sample_pred = y_pred[0]
    _, emo, act = sentiment_emotion_action(sample_pred, sample_text)
    print("\nSample interpretation (first test instance):")
    print(f"  Text: {sample_text[:120]}...")
    print(f"  Predicted sentiment: {sample_pred}")
    print(f"  Emotion: {emo}")
    print(f"  Suggested action: {act}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Naive Bayes sentiment model.")
    parser.add_argument(
        "--data",
        type=Path,
        default=DATA_CSV,
        help="Path to reviews CSV (columns: text, sentiment).",
    )
    parser.add_argument("--test-size", type=float, default=0.25)
    args = parser.parse_args()
    run_training(args.data, args.test_size)


if __name__ == "__main__":
    main()
