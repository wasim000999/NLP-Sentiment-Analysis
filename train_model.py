import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import joblib

# Download stopwords
nltk.download('stopwords')
stop = set(stopwords.words('english'))

# Cleaning function
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = " ".join([word for word in text.split() if word not in stop])
    return text

# LOAD THE DATASET
df = pd.read_csv("Dataset/Tweets.csv", encoding="latin-1")

# Keep required columns
df = df[['text', 'airline_sentiment']]
df.columns = ['text', 'sentiment']

print("Unique sentiments found:", df['sentiment'].unique())

# Clean text
df['clean_text'] = df['text'].apply(clean_text)

# Features and labels
X = df['clean_text']
y = df['sentiment']

# TF-IDF Vectorizer
vectorizer = TfidfVectorizer(max_features=3000)
X_vec = vectorizer.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression(max_iter=2000)
model.fit(X_train, y_train)

# Save model + vectorizer
joblib.dump(model, "sentiment_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("Training Complete!")
print("Files created: sentiment_model.pkl, vectorizer.pkl")
