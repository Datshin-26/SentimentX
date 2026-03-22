# Sentiment Analysis with Naïve Bayes — Emotion & Action Recommendations

End-to-end Python lab project: classify text sentiment with **Multinomial Naïve Bayes** and **TF-IDF** features, map predictions to **emotions** (happy, angry, frustrated, neutral), and suggest **customer-service actions** (apology, escalation, recommendations).

## Project structure

```
.
├── data/
│   └── reviews.csv          # Sample CSV: text + sentiment labels
├── models/                  # Saved after training (gitignored optional)
│   ├── tfidf_vectorizer.joblib
│   ├── naive_bayes_model.joblib
│   ├── confusion_matrix.png
│   └── accuracy_bar.png
├── src/
│   ├── preprocess.py        # Cleaning + TfidfVectorizer
│   ├── emotion_actions.py   # Sentiment → emotion → action rules
│   ├── train.py             # Train, evaluate, save metrics + plot
│   ├── predict.py           # Load model and predict
│   └── cli.py               # Command-line interface
├── main.py                  # Shortcut launcher
├── requirements.txt
└── README.md
```

## Dataset format

CSV with two columns:

| text | sentiment |
|------|-----------|
| `This product exceeded my expectations. ...` | `positive` |
| `Terrible quality. ...` | `negative` |
| `The delivery was okay. ...` | `neutral` |

Labels are lowercase: `positive`, `negative`, `neutral`.

## How to run

1. **Create a virtual environment (recommended)**

   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Train the model** (from the project root folder)

   ```bash
   python -m src.train
   ```

   Or:

   ```bash
   python main.py train
   ```

   This creates `models/tfidf_vectorizer.joblib`, `models/naive_bayes_model.joblib`, `models/confusion_matrix.png`, and `models/accuracy_bar.png`.

4. **Predict on custom text**

   ```bash
   python -m src.cli predict -t "I love this product!"
   ```

   Or:

   ```bash
   python main.py predict -t "I love this product!"
   ```

5. **Interactive mode** (type multiple lines; `quit` to exit)

   ```bash
   python -m src.cli interactive
   ```

## Example output

After training, a prediction might look like:

```
--- Result ---
Input text         : I love this product!
Predicted sentiment: positive
Detected emotion   : happy
Recommended action : Send a thank-you note and offer a loyalty discount or referral bonus.
```

## Notes

- Runs **offline** (no API keys); uses only local CSV and `scikit-learn` English stop words.
- The **emotion** layer refines `negative` text using simple keyword hints (angry vs frustrated); the **action** layer maps emotions to suggested responses for demos or dashboards.

## Requirements

See `requirements.txt` for pinned minimum versions (`numpy`, `pandas`, `scikit-learn`, `matplotlib`, `joblib`).
