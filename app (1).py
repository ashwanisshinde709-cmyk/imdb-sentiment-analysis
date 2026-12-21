import streamlit as st
import joblib
import re
from bs4 import BeautifulSoup

# Load the saved model and vectorizer
@st.cache_resource
def load_assets():
    model = joblib.load('model.joblib')
    tfidf = joblib.load('tfidf.joblib')
    return model, tfidf

try:
    model, tfidf = load_assets()
except Exception as e:
    st.error(f"Error loading model or vectorizer: {e}")
    st.info("Please ensure 'model.joblib' and 'tfidf.joblib' are in the same directory as app.py")

# Title and Description
st.title("🎬 Movie Review Sentiment Analysis")
st.write("Enter a movie review below to predict if its sentiment is Positive or Negative.")

# User Input
user_input = st.text_area("Movie Review", placeholder="Type your review here...")

if st.button("Analyze Sentiment"):
    if user_input.strip() == "":
        st.warning("Please enter some text to analyze.")
    else:
        # Preprocessing
        clean_text = BeautifulSoup(user_input, "html.parser").get_text(" ")
        clean_text = clean_text.lower().strip()
        clean_text = re.sub(r"[^a-zA-Z0-9\s]", "", clean_text)

        # Vectorization & Prediction
        vectorized_text = tfidf.transform([clean_text])
        probabilities = model.predict_proba(vectorized_text)[0]
        prediction = model.predict(vectorized_text)[0]

        # Display results
        st.write("---")
        if prediction == 1:
            st.success(f"**Positive Review** (Confidence: {probabilities[1]:.2%})")
        else:
            st.error(f"**Negative Review** (Confidence: {probabilities[0]:.2%})")
        
        # Optional: Show confidence breakdown
        st.bar_chart({"Negative": probabilities[0], "Positive": probabilities[1]})
