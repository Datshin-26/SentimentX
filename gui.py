import tkinter as tk
from tkinter import messagebox
import joblib

# Load model and vectorizer
model = joblib.load("models/naive_bayes_model.joblib")
vectorizer = joblib.load("models/tfidf_vectorizer.joblib")

# Emotion + action mapping (same logic)
def get_emotion_action(sentiment):
    if sentiment == "positive":
        return "😊 Happy", "Send thank-you message and offer discount"
    elif sentiment == "negative":
        return "😠 Angry", "Apologize and escalate issue"
    else:
        return "😐 Neutral", "Ask for feedback or improvement suggestion"

# Predict function
def analyze_text():
    text = entry.get("1.0", tk.END).strip()
    
    if not text:
        messagebox.showwarning("Input Error", "Please enter some text")
        return
    
    X = vectorizer.transform([text])
    prediction = model.predict(X)[0]
    
    emotion, action = get_emotion_action(prediction)
    
    result_label.config(
        text=f"Sentiment: {prediction}\nEmotion: {emotion}\nAction: {action}"
    )

# GUI window
root = tk.Tk()
root.title("SentimentX - AI Analyzer")
root.geometry("500x400")
root.configure(bg="#f5f5f5")

# Title
title = tk.Label(root, text="Sentiment Analysis System", font=("Arial", 16, "bold"), bg="#f5f5f5")
title.pack(pady=10)

# Input box
entry = tk.Text(root, height=5, width=50)
entry.pack(pady=10)

# Button
analyze_btn = tk.Button(root, text="Analyze", bg="#4169E1", fg="white", font=("Arial", 12), command=analyze_text)
analyze_btn.pack(pady=10)

# Result
result_label = tk.Label(root, text="", font=("Arial", 12), bg="#f5f5f5", justify="left")
result_label.pack(pady=20)

# Run app
root.mainloop()