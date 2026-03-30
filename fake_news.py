import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Sample dataset
data = {
    'text': [
        "Breaking news! Government announces new policy",
        "Fake news spreading on social media",
        "Scientists discover new vaccine",
        "Click here to win money!!!",
        "New technology launched in India"
    ],
    'label': [1, 0, 1, 0, 1]  # 1 = Real, 0 = Fake
}

df = pd.DataFrame(data)

# Split data
X_train, X_test, y_train, y_test = train_test_split(df['text'], df['label'], test_size=0.2)

# TF-IDF Vectorization
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Model
model = LogisticRegression()
model.fit(X_train_vec, y_train)

# Prediction
y_pred = model.predict(X_test_vec)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Test custom input
news = ["Breaking: New discovery in AI"]
news_vec = vectorizer.transform(news)
prediction = model.predict(news_vec)

print("Prediction:", "Real News" if prediction[0] == 1 else "Fake News")