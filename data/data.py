import pandas as pd
import random

positive = [
"I love this product", "Amazing experience", "Very happy with this",
"Excellent quality", "Fantastic service", "Great purchase",
"Superb performance", "Highly recommend", "Worth every penny",
"Brilliant design", "Best purchase ever", "Absolutely wonderful",
"Impressive and reliable", "Top notch product", "Perfect choice",
"Very satisfied with this", "Outstanding performance",
"Delighted with the results", "Awesome experience",
"Five star quality"
]

negative = [
"I hate this product", "Worst experience ever", "Very disappointed",
"Terrible quality", "Waste of money", "Poor performance",
"Bad service", "Not worth it", "Extremely unhappy",
"Awful experience", "Completely useless", "Very frustrating",
"Horrible quality", "Customer service is terrible",
"Not satisfied at all", "Very bad purchase",
"Regret buying this", "Disgusting experience",
"Total waste", "Never buying again"
]

neutral = [
"It is okay", "Average product", "Nothing special",
"Works fine", "Not bad", "Decent enough",
"Just normal", "Fair experience", "Neutral feeling",
"Acceptable", "Meets expectations",
"Neither good nor bad", "Standard quality",
"Okayish product", "Moderate performance",
"Nothing impressive", "Balanced experience",
"Fine for use", "Typical product",
"Ordinary experience"
]

data = []

# Generate 200 each → total 600 rows
for _ in range(200):
    data.append([random.choice(positive), "positive"])
    data.append([random.choice(negative), "negative"])
    data.append([random.choice(neutral), "neutral"])

# Shuffle dataset
random.shuffle(data)

df = pd.DataFrame(data, columns=["text", "sentiment"])

# Save file
df.to_csv("data/reviews.csv", index=False)

print("✅ 600 rows dataset generated successfully!")