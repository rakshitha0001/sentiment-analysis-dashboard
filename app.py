import streamlit as st
import pickle
import re

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# -------------------------
# Load Model
# -------------------------

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# -------------------------
# Text Cleaning
# -------------------------

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))

def clean_text(text):

    text = text.lower()

    text = re.sub(r"http\S+", "", text)

    text = re.sub(r"[^a-zA-Z]", " ", text)

    words = text.split()

    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

# -------------------------
# Page Config
# -------------------------

st.set_page_config(
    page_title="Sentiment Analysis Dashboard",
    layout="wide"
)

st.title("😊 Sentiment Analysis Dashboard")

tab1, tab2 = st.tabs(
    ["Prediction", "Model Analytics"]
)

# -------------------------
# Prediction Tab
# -------------------------

with tab1:

    st.subheader("Enter Feedback")

    user_text = st.text_area(
        "Type your text here"
    )

    if st.button("Predict Sentiment"):

        if user_text.strip() == "":
            st.warning("Please enter some text.")
        else:

            cleaned = clean_text(user_text)

            vector = vectorizer.transform(
                [cleaned]
            )

            prediction = model.predict(
                vector
            )[0]

            st.subheader("Prediction Result")

            if prediction == 1:
                st.success("Positive 😊")
            else:
                st.error("Negative 😞")

            st.write("Input Text:")
            st.info(user_text)

# -------------------------
# Analytics Tab
# -------------------------

with tab2:

    st.subheader("Model Performance")

    try:

        with open(
            "accuracy.txt",
            "r"
        ) as f:

            accuracy = float(
                f.read()
            )

        st.metric(
            "Accuracy",
            f"{accuracy * 100:.2f}%"
        )

    except:
        st.warning(
            "accuracy.txt not found"
        )

    st.subheader(
        "Classification Report"
    )

    try:

        with open(
            "report.txt",
            "r"
        ) as f:

            st.text(
                f.read()
            )

    except:
        st.warning(
            "report.txt not found"
        )

    st.subheader(
        "Confusion Matrix"
    )

    try:

        st.image(
            "confusion_matrix.png"
        )

    except:
        st.warning(
            "confusion_matrix.png not found"
        )