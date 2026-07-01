import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load model & vectorizer
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")
TEXT_COLUMN_CANDIDATES = {
    "text",
    "tweet",
    "tweet_text",
    "full_text",
    "content",
    "body",
}
MAX_UPLOAD_BYTES = 2 * 1024 * 1024
MAX_BATCH_ROWS = 5000


def find_text_column(columns):
    normalized = {str(column).strip().lower(): column for column in columns}
    for candidate in TEXT_COLUMN_CANDIDATES:
        if candidate in normalized:
            return normalized[candidate]
    return None

st.set_page_config(page_title="Sentiment Analyzer", layout="centered")

# App title
st.title("📝 NLP-Based Sentiment Analysis System")
st.write("Enter any text below and the system will classify it as **Positive, Negative, or Neutral**, along with confidence and charts.")

# Text input
text = st.text_area("Enter text to analyze:")

if st.button("Analyze Sentiment"):
    if text.strip() == "":
        st.warning("Please enter some text.")
    else:
        # Preprocess
        cleaned = text.lower()

        # Vectorize
        text_vec = vectorizer.transform([cleaned])

        # Predict
        prediction = model.predict(text_vec)[0]
        probabilities = model.predict_proba(text_vec)[0]

        # Display prediction
        st.subheader(f"🔍 Predicted Sentiment: **{prediction.upper()}**")

        # Confidence score
        confidence = np.max(probabilities) * 100
        st.write(f"📊 Confidence Score: **{confidence:.2f}%**")

        # Prepare probability data
        sentiments = model.classes_
        prob_df = pd.DataFrame({
            "Sentiment": sentiments,
            "Probability": probabilities
        })

        # Bar Chart
        st.subheader("📉 Sentiment Probability Distribution")
        st.bar_chart(prob_df.set_index("Sentiment"))

        # Pie Chart
        st.subheader("🟠 Pie Chart")
        fig, ax = plt.subplots()
        ax.pie(probabilities, labels=sentiments, autopct="%1.1f%%")
        ax.axis("equal")
        st.pyplot(fig)

st.markdown("---")
st.subheader("Batch CSV Prediction")
uploaded_file = st.file_uploader("Upload a CSV with a tweet text column", type=["csv"])

if uploaded_file is not None:
    if uploaded_file.size > MAX_UPLOAD_BYTES:
        st.error("CSV is too large. Upload a file up to 2 MB.")
    else:
        try:
            csv_data = pd.read_csv(uploaded_file, nrows=MAX_BATCH_ROWS + 1)
        except Exception as exc:
            st.error(f"Could not read CSV: {exc}")
        else:
            if len(csv_data) > MAX_BATCH_ROWS:
                st.error(f"CSV has more than {MAX_BATCH_ROWS} rows. Trim it and upload again.")
            else:
                text_column = find_text_column(csv_data.columns)
                if text_column is None:
                    st.error("Add a text, tweet, tweet_text, full_text, content, or body column.")
                else:
                    cleaned_texts = csv_data[text_column].fillna("").astype(str).str.lower()
                    predictions = model.predict(vectorizer.transform(cleaned_texts))
                    results = csv_data.copy()
                    results["predicted_sentiment"] = predictions
                    st.dataframe(results.head(20))
                    st.download_button(
                        "Download predictions",
                        results.to_csv(index=False).encode("utf-8"),
                        "sentiment_predictions.csv",
                        "text/csv",
                    )

# Footer
st.markdown("---")
st.caption("Built for 22AML71 - NLP Mini Project | Sentiment Analysis Web App")
