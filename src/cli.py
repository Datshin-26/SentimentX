"""
Simple CLI: train model, single prediction, or interactive loop.

Run from project root: python -m src.cli <command>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def cmd_train(args: argparse.Namespace) -> None:
    from src.train import run_training

    run_training(args.data, args.test_size)


def cmd_predict(args: argparse.Namespace) -> None:
    from src.predict import load_predictor

    p = load_predictor()
    out = p.predict_full(args.text)
    print("\n--- Result ---")
    print(f"Input text        : {out['text']}")
    print(f"Predicted sentiment: {out['sentiment']}")
    print(f"Detected emotion   : {out['emotion']}")
    print(f"Recommended action : {out['recommended_action']}\n")


def cmd_interactive(_: argparse.Namespace) -> None:
    from src.predict import load_predictor

    p = load_predictor()
    print("Interactive mode. Type a sentence (or 'quit' to exit).\n")
    while True:
        try:
            line = input(">> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.lower() in {"quit", "exit", "q"}:
            break
        out = p.predict_full(line)
        print(f"  Sentiment: {out['sentiment']} | Emotion: {out['emotion']}")
        print(f"  Action: {out['recommended_action']}\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sentiment analysis (Naive Bayes) with emotion + action suggestions."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train and save model + confusion matrix plot")
    p_train.add_argument("--data", type=Path, default=ROOT / "data" / "reviews.csv")
    p_train.add_argument("--test-size", type=float, default=0.25)
    p_train.set_defaults(func=cmd_train)

    p_pred = sub.add_parser("predict", help="Predict one text")
    p_pred.add_argument("--text", "-t", required=True, help="Input text to classify")
    p_pred.set_defaults(func=cmd_predict)

    p_int = sub.add_parser("interactive", help="REPL for repeated predictions")
    p_int.set_defaults(func=cmd_interactive)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
