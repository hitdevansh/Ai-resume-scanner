import streamlit as st
import joblib
import PyMuPDF
import re

model = joblib.load('../models/resume_model.pkl')
vectorizer = joblib.load('../models/tfidf_vectorizer.pkl')

def extract_text_from_pdf(file):
    doc = PyMuPDF.open(file)
    text = ''
    for page in doc:
        text += page.get_text()
    return text

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    return text

st.title("AI-Powered Resume Screening")
uploaded_file = st.file_uploader("Upload a Resume (PDF)", type=["pdf"])

if uploaded_file is not None:
    resume_text = extract_text_from_pdf(uploaded_file)
    cleaned_text = clean_text(resume_text)
    tfidf_text = vectorizer.transform([cleaned_text])
    prediction = model.predict(tfidf_text)[0]
    st.write(f"Predicted Category: **{prediction}**")
