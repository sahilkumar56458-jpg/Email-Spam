import streamlit as st
import pandas as pd
import numpy as np
import pickle
import sklearn


# -----------------------------
# Load Model and Vectorizer
# -----------------------------
with open("model.pkl", "rb") as model_file:
    model = pickle.load(model_file)

with open("vectorizer.pkl", "rb") as vectorizer_file:
    vectorizer = pickle.load(vectorizer_file)


# -----------------------------
# Streamlit Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Spam Message Detector",
    page_icon="📩",
    layout="centered"
)


# -----------------------------
# Title
# -----------------------------
st.title("📩 Spam Message Detector")
st.write("Enter a message below to check whether it is **Spam** or **Not Spam**.")


# -----------------------------
# User Input
# -----------------------------
message = st.text_area(
    "Enter your message:",
    placeholder="Example: Congratulations! You have won a free prize...",
    height=150
)


# -----------------------------
# Prediction
# -----------------------------
if st.button("🔍 Check Message"):

    if message.strip() == "":
        st.warning("⚠️ Please enter a message.")

    else:
        # Convert text into numerical features
        message_vector = vectorizer.transform([message])

        # Make prediction
        prediction = model.predict(message_vector)[0]

        # -----------------------------
        # Handle Prediction
        # -----------------------------

        # If your model returns 1 = Spam and 0 = Not Spam
        if prediction == 1 or str(prediction).lower() == "spam":

            st.error("🚨 SPAM MESSAGE")

            st.write(
                "This message appears to be spam."
            )

        else:

            st.success("✅ NOT SPAM")

            st.write(
                "This message appears to be legitimate."
            )


# -----------------------------
# Footer
# -----------------------------
st.divider()

st.caption(
    "Spam Detection App | Built with Python, NLP, Machine Learning & Streamlit"
)