import streamlit as st
import pickle
import re
import string

# Load model
model = pickle.load(open("model.pkl", "rb"))
tfidf = pickle.load(open("tfidf.pkl", "rb"))

# Clean function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

# UI
st.title("Toxic Comment Detector 💬")

comment = st.text_area("Enter your comment:")

if st.button("Check"):
    clean = [clean_text(comment)]
    vector = tfidf.transform(clean).toarray()
    result = model.predict(vector)[0]

    if result == 1:
        st.error("Toxic Comment ❌")
    else:
        st.success("Non-Toxic Comment ✅")