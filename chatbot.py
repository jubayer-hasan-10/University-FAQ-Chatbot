
import pandas as pd
import nltk
import re

from nltk.corpus import stopwords
from nltk.tokenize import RegexpTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Download stopwords if not already available
nltk.download("stopwords", quiet=True)

# Load English stopwords
stop_words = set(stopwords.words("english"))

# Tokenizer
tokenizer = RegexpTokenizer(r'\w+')


# STEP 1: Text preprocessing
def preprocess(text):

    text = text.lower()

    words = tokenizer.tokenize(text)

    words = [
        word for word in words
        if word not in stop_words
    ]

    return " ".join(words)


# STEP 2: Load FAQ dataset
def load_chatbot():

    df = pd.read_csv("faq.csv")

    df = df.dropna(subset=["question", "answer"])

    # Clean FAQ questions
    df["clean_question"] = df["question"].apply(preprocess)

    # STEP 3: Convert text into numerical vectors
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))

    faq_vectors = vectorizer.fit_transform(
        df["clean_question"]
    )

    return df, vectorizer, faq_vectors


# STEP 4: Find the best matching answer
def get_answer(user_question, df, vectorizer, faq_vectors):

    clean_query = preprocess(user_question)

    if not clean_query:
        return "Please enter a meaningful question.", None, 0.0

    # Convert user question into a vector
    query_vector = vectorizer.transform([clean_query])

    # Calculate cosine similarity
    similarities = cosine_similarity(
        query_vector,
        faq_vectors
    )[0]

    # Find the highest similarity
    best_index = similarities.argmax()

    best_score = similarities[best_index]

    # STEP 5: Set a minimum similarity threshold
    if best_score < 0.15:
        return (
            "Sorry, I couldn't find a suitable answer. "
            "Please try asking in another way.",
            None,
            float(best_score)
        )

    # Return the matching answer
    answer = df.iloc[best_index]["answer"]

    matched_question = df.iloc[best_index]["question"]

    return answer, matched_question, float(best_score)
