import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import joblib

# Sample training data
data = {
    'text': [
        'Free money now!!!', 
        'Hi, how are you doing today?',
        'Win cash prizes easily',
        'Lunch at 1?',
        'Get rich quick scheme'
    ],
    'label': [1, 0, 1, 0, 1]  # 1 = Spam, 0 = Not Spam
}

df = pd.DataFrame(data)

# Vectorize the text
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['text'])
y = df['label']

# Train the model
model = MultinomialNB()
model.fit(X, y)

# Save the model and vectorizer
joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("✅ Model and vectorizer saved as model.pkl and vectorizer.pkl")
