import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load model & vectorizer
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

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

# Footer
st.markdown("---")
st.caption("Built for 22AML71 - NLP Mini Project | Sentiment Analysis Web App")
