import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer, HashingVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import PassiveAggressiveClassifier, LogisticRegression  
from sklearn import metrics
import itertools
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import os
import contextlib

# Streamlit Page Settings
st.set_page_config(page_title="Fake News Detection", layout="wide")
st.title("📰 Fake News Detection Project")

# Silent NLTK download 
def ensure_nltk():
    required = ["stopwords", "wordnet", "omw-1.4"]
    for pkg in required:
        try:
            nltk.data.find(f"corpora/{pkg}")
        except LookupError:
            with contextlib.redirect_stdout(None), contextlib.redirect_stderr(None):
             nltk.download(pkg, quiet=True)

ensure_nltk()

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# Advanced Text Cleaning Function
def clean_text(text):
    text = text.lower()                                   
    text = re.sub(r"http\S+|www\S+", "", text)            
    text = re.sub(r"[^a-z\s]", " ", text)                 
    text = re.sub(r"\s+", " ", text).strip()              
    
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]  
    return " ".join(words)

# Load dataset
df = pd.read_csv("fake_or_real_news.csv")
df = df.set_index("Unnamed: 0")

# Apply cleaning
df["clean_text"] = df["text"].apply(clean_text)

st.subheader("Dataset Preview")
st.write(df.head(10))

# Train-test split 
y = df.label
X_train, X_test, y_train, y_test = train_test_split(df['clean_text'], y, test_size=0.33, random_state=53)

# Vectorizers
count_vectorizer = CountVectorizer(stop_words='english')
count_train = count_vectorizer.fit_transform(X_train)
count_test = count_vectorizer.transform(X_test)

tfidf_vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
tfidf_train = tfidf_vectorizer.fit_transform(X_train)
tfidf_test = tfidf_vectorizer.transform(X_test)

hash_vectorizer = HashingVectorizer(stop_words='english', alternate_sign=False)
hash_train = hash_vectorizer.fit_transform(X_train)
hash_test = hash_vectorizer.transform(X_test)

# Store model results
results = []   

# Confusion Matrix Plot Function
def plot_confusion_matrix(cm, classes, normalize=False, title='Confusion matrix', cmap=plt.cm.Blues):
    fig, ax = plt.subplots()
    ax.imshow(cm, interpolation='nearest', cmap=cmap)
    ax.set_title(title)

    tick_marks = list(range(len(classes)))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(classes, rotation=45)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(classes)

    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, None]

    cm_list = cm.tolist()
    thresh = max(max(row) for row in cm_list) / 2

    for i, j in itertools.product(range(len(cm_list)), range(len(cm_list[0]))):
        ax.text(j, i, f"{cm_list[i][j]:.2f}" if normalize else int(cm_list[i][j]),
                ha="center",
                color="white" if cm_list[i][j] > thresh else "black")

    fig.tight_layout()
    ax.set_ylabel('True label')
    ax.set_xlabel('Predicted label')
    return fig

# Model Training + Display
def train_and_plot(model, train_data, test_data, model_name):
    model.fit(train_data, y_train)
    pred = model.predict(test_data)
    score = metrics.accuracy_score(y_test, pred)
    
    results.append({"Model": model_name, "Accuracy": score})
    
    st.subheader(model_name)
    st.write(f"Accuracy: **{score:.3f}**")
    cm = metrics.confusion_matrix(y_test, pred, labels=['FAKE', 'REAL'])
    st.pyplot(plot_confusion_matrix(cm, classes=['FAKE', 'REAL'], title=model_name))

# Run Models
train_and_plot(MultinomialNB(), tfidf_train, tfidf_test, "Naive Bayes (TF-IDF)")
train_and_plot(MultinomialNB(), count_train, count_test, "Naive Bayes (Count Vectorizer)")
train_and_plot(PassiveAggressiveClassifier(max_iter=50), tfidf_train, tfidf_test, "Passive Aggressive (TF-IDF)")
train_and_plot(MultinomialNB(alpha=.01), hash_train, hash_test, "Naive Bayes (Hashing)")
train_and_plot(LogisticRegression(max_iter=1000), tfidf_train, tfidf_test, "Logistic Regression (TF-IDF)")

# Performance Table
st.subheader("📊 Model Performance Summary")
results_df = pd.DataFrame(results).sort_values(by="Accuracy", ascending=False).reset_index(drop=True)
st.dataframe(results_df)

# Accuracy Bar Graph
st.subheader("📈 Model Accuracy Comparison")
fig, ax = plt.subplots()
ax.barh(results_df["Model"], results_df["Accuracy"])
ax.invert_yaxis()
ax.set_xlabel("Accuracy")
ax.set_title("Model Accuracy (Highest to Lowest)")
st.pyplot(fig)
