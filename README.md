## 🚀 Overview

Retention is the lifeblood of SaaS. This project provides a sophisticated pipeline to:
1.  **Quantify Sentiment**: Use Deep Learning (BERT) to convert messy support ticket text into a numerical "Risk Score."
2.  **Predict Churn**: Combine behavioral metrics (Response times, Revenue, Ticket load) with sentiment to identify at-risk customers.
3.  **Prescribe Action**: Provide AI-driven recommendations and "What-If" analysis to help Customer Success teams intervene effectively.

## 🏗️ System Architecture

The project is divided into four main layers:

* **Data Engineering (`datapreprocessing.py`)**: Cleans raw CSV exports and aggregates data at the `account_id` level.
* **NLP Intelligence (`bertfeaturegen.py` & `nlp_layer.py`)**: 
    * Fine-tunes a **BERT** model to detect churn signals in text.
    * Utilizes **VADER** for sentiment polarity and rule-based intent detection.
* **Machine Learning (`mlmodel.py`)**: 
    * Features engineered: *Ticket Intensity* and *Response Delay Ratio*.
    * Uses **SMOTE** to handle class imbalance (churners are typically the minority).
    * Model: **XGBoost Classifier** with optimized thresholds for high recall.
* **Dashboard (`app.py`)**: A **Streamlit** application for real-time inference and sensitivity analysis.

## 🛠️ Tech Stack

* **Core**: Python 3.x
* **Deep Learning**: PyTorch, HuggingFace Transformers (BERT)
* **Machine Learning**: XGBoost, Scikit-learn, Imbalanced-learn (SMOTE)
* **Frontend**: Streamlit
* **Data Science**: Pandas, NumPy, Joblib

## 📂 File-Wise Technical Deep Dive

### 1. `datapreprocessing.py` — The ETL Pipeline
This script serves as the **Extract, Transform, Load (ETL)** engine. It handles the structural conversion of raw SaaS logs into a machine-learning-ready format.
* **Data Aggregation**: Merges disparate CSV files (Accounts, Subscriptions, Tickets, Churn, and Usage) into a single customer-centric dataset.
* **Text Processing**: Aggregates all historical support ticket text into a single string per account, delimited by `|`.
* **Metric Calculation**: Computes high-level behavioral features like `avg_resolution_time` and `avg_revenue` (MRR).

---

### 2. `bertfeaturegen.py` — Deep Learning NLP
This module utilizes a fine-tuned **BERT (Bidirectional Encoder Representations from Transformers)** model to quantify qualitative feedback.
* **Model Selection**: Leverages `bert-base-uncased` to classify text into churn-indicative or non-churn-indicative categories.
* **Probability Generation**: Instead of binary labels, it produces a `bert_score` (a probability float), which serves as a high-signal feature for the final model.
* **Training Logic**: Implements a PyTorch-based training loop with an `AdamW` optimizer and a custom `DatasetClass` for tokenization.

---

### 3. `nlp_layer.py` — Hybrid Sentiment & Intent
A secondary NLP module that adds rule-based and vector-based signals to the feature set.
* **VADER Sentiment**: Uses the NLTK `SentimentIntensityAnalyzer` to generate a "compound" score for every customer's aggregated feedback.
* **Intent Detection**: A keyword-based heuristic engine that tags text with specific categories such as `pricing_issue`, `technical_issue`, or `feature_request`.
* **BERT Embeddings**: Uses `SentenceTransformer` (`all-MiniLM-L6-v2`) to generate 384-dimensional dense vectors representing the semantic meaning of customer feedback.

---

### 4. `mlmodel.py` — The Predictive Brain
The core Machine Learning pipeline where behavioral data meets NLP intelligence.
* **Engineered Features**: 
    * **Ticket Intensity**: $\frac{\text{Total Tickets}}{\text{Revenue} + 1}$ — Highlights high-maintenance, low-value accounts.
    * **Response Delay Ratio**: $\frac{\text{Response Time}}{\text{Resolution Time} + 1}$ — Measures support efficiency relative to resolution.
* **Imbalance Handling**: Applies **SMOTE** (Synthetic Minority Over-sampling Technique) to ensure the XGBoost model learns patterns from the minority "churner" class.
* **Algorithm**: Trains an **XGBoost Classifier** and optimizes the decision threshold to 0.20 to maximize recall (catching at-risk customers).

---

### 5. `app.py` — Real-Time Intelligence Dashboard
The final application layer built with **Streamlit** for real-time risk assessment and "What-If" analysis.
* **Live Inference**: Loads `xgb_model.pkl` and `scaler.pkl` to transform user sidebar inputs into instant churn probabilities.
* **Sensitivity Analysis**: Generates dynamic line charts showing how varying specific metrics (like Response Time or Sentiment) mathematically impacts the churn risk.
* **Prescriptive AI**: Converts model outputs into human-readable alerts (🔴 High Risk, 🟠 Medium Risk, 🟢 Low Risk) and suggests specific retention actions.

