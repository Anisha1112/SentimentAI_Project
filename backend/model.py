import pandas as pd
import joblib
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Sample training data
data = {
    "text": [
        "I love this product",
        "This is very bad",
        "I am feeling okay",
        "Worst experience ever",
        "Amazing service",
        "Not good",
        "Very happy with this",
        "I hate this app"
    ],
    "sentiment": [
        "positive",
        "negative",
        "neutral",
        "negative",
        "positive",
        "negative",
        "positive",
        "negative"
    ]
}

df = pd.DataFrame(data)

# Convert text to numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["text"])
y = df["sentiment"]

# Train model
model = MultinomialNB()
model.fit(X, y)

# Save model
joblib.dump(model, "sentiment_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("✅ Sentiment model trained successfully")
