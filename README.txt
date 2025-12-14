Project Title: Fake News Detection Using NLP and Machine Learning

This project predicts whether a news article is FAKE or REAL using machine learning and NLP
techniques. The web application is built using Python, Streamlit, Scikit-Learn, and NLTK.

Project Files :
- app.py → Main Streamlit application
- requirements.txt → All required libraries
- fake_or_real_news.csv → Dataset used for training

Libraries Used:
- Python 3.11
- Streamlit
- Pandas
- Matplotlib
- Scikit-Learn
- NLTK

How to Run the Project:

1. Download the Kaggle Dataset:
https://www.kaggle.com/datasets/nopdev/real-and-fake-news-dataset

2. Install Required Libraries:
pip install -r requirements.txt

3. Run the Streamlit App:
streamlit run app.py

What the App Does:
1) Preprocessing :
- Cleans raw news text
- Removes stopwords
- Performs lemmatization

2) Uses vectorizers:
- Count Vectorizer
- TF-IDF Vectorizer
- Hashing Vectorizer

3) Trains 5 ML models:
- Naive Bayes (TF-IDF)
- Naive Bayes (Count)
- Naive Bayes (Hashing)
- Passive Aggressive Classifier
- Logistic Regression

4) Shows:
- Accuracy Score
- Confusion Matrix
- Model Performance Table
- Accuracy Comparison Graph

Author
Sahil Singh

