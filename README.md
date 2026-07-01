This is a simple NLP-based project that predicts the sentiment of a given text as Positive, Neutral, or Negative.
The model is trained on the Twitter Airline Sentiment Dataset and the web app is built using Streamlit.

Features

Sentiment prediction (Positive / Neutral / Negative)

Confidence score

Bar chart & pie chart visualizations

Batch CSV prediction with downloadable results

Trained ML model using TF-IDF + Logistic Regression

Clean and easy Streamlit interface

Batch CSV Prediction

Upload a CSV file up to 2 MB and 5,000 rows with one of these text columns:

- text
- tweet
- tweet_text
- full_text
- content
- body

The app appends a predicted_sentiment column and lets you download the
annotated CSV.

How to Run

Install requirements

Run the Streamlit app:

streamlit run app.py

Files Included

train_model.py – trains the model

app.py – Streamlit web app

sentiment_model.pkl – trained model

vectorizer.pkl – TF-IDF vectorizer

Dataset/Tweets.csv – dataset
