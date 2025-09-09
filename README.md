# AI-Powered Resume Screening Tool

This project uses NLP and machine learning to predict the suitability of resumes for a specific job role.

## Features:
- Extracts text from PDF resumes
- Preprocesses and converts text into TF-IDF features
- Trains classification models to predict job-role fit
- Streamlit web app for uploading resumes and getting predictions

## Technologies:
- Python, Pandas, NumPy
- Scikit-learn
- NLP (TF-IDF, NLTK)
- Streamlit

## How to Run:
1. Install dependencies: `pip install -r requirements.txt`
2. Place sample resumes in the `data/` folder
3. Run Jupyter Notebook for training: `notebooks/resume_screening.ipynb`
4. Launch Streamlit app: `streamlit run app/app.py`
