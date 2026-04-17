import pandas as pd
import numpy as np

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.sentiment import SentimentIntensityAnalyzer

from sentence_transformers import SentenceTransformer



# -------------------------------
# 1. DOWNLOAD NLTK RESOURCES
# -------------------------------
# Required datasets for NLP preprocessing:
# - stopwords: common words like "the", "is", "and"
# - wordnet: for lemmatization (root word extraction)
# - vader_lexicon: for sentiment analysis (VADER model)

nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('vader_lexicon')

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()
sia = SentimentIntensityAnalyzer()



# -------------------------------
# 2. LOAD DATA
# -------------------------------
# Reads raw dataset containing user/customer feedback
def load_data():
    df = pd.read_csv("enriched_dataset.csv")
    return df



# -------------------------------
# 3. BASIC TEXT CLEANING
# -------------------------------
# Objective: normalize raw text for better NLP processing
# Steps:
# - lowercase conversion
# - remove non-alphanumeric characters
# - remove stopwords
# - lemmatization (convert words to root form)

def clean_text(text):
    if pd.isna(text):
        return ""

    text = text.lower()

    # Keep only letters, numbers, and spaces
    text = ''.join(char for char in text if char.isalnum() or char.isspace())

    words = text.split()

    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)



# -------------------------------
# 4. SENTIMENT ANALYSIS
# -------------------------------
# Uses VADER (Valence Aware Dictionary and sEntiment Reasoner)
# Output:
# - compound score ranges from -1 (negative) to +1 (positive)

def add_sentiment(df):
    print("Adding sentiment scores...")

    df["sentiment"] = df["clean_text"].apply(
        lambda x: sia.polarity_scores(x)["compound"]
    )

    return df



# -------------------------------
# 5. INTENT DETECTION (RULE-BASED)
# -------------------------------
# Simple keyword-based classification of user intent
# Useful for feature enrichment before ML model training

def detect_intent(text):
    text = text.lower()

    if "expensive" in text or "price" in text or "cost" in text:
        return "pricing_issue"
    elif "bug" in text or "error" in text or "issue" in text:
        return "technical_issue"
    elif "feature" in text or "add" in text or "missing" in text:
        return "feature_request"
    elif "bad" in text or "angry" in text or "frustrated" in text:
        return "complaint"
    elif "love" in text or "great" in text or "good" in text:
        return "positive_feedback"
    else:
        return "general"



# -------------------------------
# 6. APPLY TEXT CLEANING + NLP FEATURES
# -------------------------------
# This function:
# - cleans raw text
# - generates intent labels
# Adds structured NLP features into dataset

def preprocess_text(df):
    print("Cleaning text...")

    df["clean_text"] = df["all_feedback_text"].apply(clean_text)

    df["intent"] = df["clean_text"].apply(detect_intent)

    return df



# -------------------------------
# 7. BERT EMBEDDINGS (CORE NLP UPGRADE)
# -------------------------------
# Converts text into dense vector representations using Sentence-BERT
# Model used: 'all-MiniLM-L6-v2' (fast + efficient transformer model)

def create_embeddings(df):
    print("Generating BERT embeddings...")

    model = SentenceTransformer('all-MiniLM-L6-v2')

    embeddings = model.encode(
        df["clean_text"].tolist(),
        show_progress_bar=True
    )

    # Convert embeddings into tabular format (each dimension = feature)
    embedding_df = pd.DataFrame(embeddings)

    return embedding_df



# -------------------------------
# 8. COMBINE FEATURES
# -------------------------------
# Combines:
# - Numerical business features
# - Sentiment score
# - BERT embeddings (semantic meaning of text)

def combine_features(df, embedding_df):
    print("Combining NLP + numeric features...")

    numeric_cols = [
        "total_tickets",
        "avg_resolution_time",
        "avg_response_time",
        "avg_revenue"
    ]

    # Numeric business data
    X_numeric = df[numeric_cols].reset_index(drop=True)

    # Text embeddings
    X_text = embedding_df.reset_index(drop=True)

    # Sentiment score as a single numeric feature
    X_sentiment = df[["sentiment"]].reset_index(drop=True)

    # Final feature matrix (ML-ready input)
    X_final = pd.concat([X_numeric, X_sentiment, X_text], axis=1)

    # Target variable (churn prediction)
    y = df["churn_flag"]

    return X_final, y



# -------------------------------
# 9. SAVE FINAL ML DATASET
# -------------------------------
# Stores processed dataset for training ML models later

def save_ml_data(X, y):
    final_df = X.copy()
    final_df["churn_flag"] = y

    final_df.to_csv("ml_ready_dataset.csv", index=False)

    print("Saved: ml_ready_dataset.csv")



# -------------------------------
# 10. MAIN PIPELINE
# -------------------------------
# End-to-end execution pipeline:
# 1. Load data
# 2. Clean text
# 3. Add sentiment + intent
# 4. Generate embeddings
# 5. Combine features
# 6. Save final dataset

def run_nlp_pipeline():
    print("Starting NLP-heavy pipeline...")

    df = load_data()

    df = preprocess_text(df)

    df = add_sentiment(df)

    embedding_df = create_embeddings(df)

    X, y = combine_features(df, embedding_df)

    save_ml_data(X, y)

    print("NLP pipeline completed successfully!")



# ENTRY POINT
if __name__ == "__main__":
    run_nlp_pipeline()