# 📊 Customer Experience Intelligence System
**SaaS Analytics powered by NLP (BERT) + Machine Learning (XGBoost)**

## 🌟 Project Overview
The **Customer Experience Intelligence System** is a strategic tool designed to reduce churn for SaaS platforms by bridging the gap between quantitative metrics and qualitative customer sentiment. While traditional models rely solely on usage statistics, this project utilizes **Deep Learning (BERT)** to extract the emotional context from thousands of messy support tickets and feedback logs.

### The Core Problem
In the SaaS industry, "Silent Churn" occurs when customers are unhappy but don't explicitly say so until it's too late. By the time a customer cancels, the opportunity to retain them has passed. This project aims to identify these customers in real-time by analyzing their language, support intensity, and revenue value.

---

## 🏗️ System Architecture
The project is architected into four distinct intelligence layers that transform raw logs into prescriptive actions:

* **Data Engineering Layer**: Ingests the **RavenStack Suite** (Accounts, Subscriptions, Tickets, Churn, and Usage) and cleans them for high-fidelity modeling.
* **NLP Intelligence Layer**: Uses **BERT** to detect subtle "at-risk" language and **VADER** to score emotional polarity.
* **Machine Learning Layer**: Combines behavioral data with NLP scores using **XGBoost** to calculate a precise churn probability.
* **Application Layer**: A **Streamlit** dashboard that provides Customer Success teams with a "Command Center" for risk assessment and sensitivity analysis.

---

## 🛠️ Tech Stack
* **Core**: Python 3.x
* **Deep Learning**: PyTorch, HuggingFace Transformers (BERT)
* **Machine Learning**: XGBoost, Scikit-learn, Imbalanced-learn (SMOTE)
* **Frontend**: Streamlit
* **Data Science**: Pandas, NumPy, NLTK, Joblib

---

## 📂 File-Wise Technical Deep Dive

### 1. `datapreprocessing.py` — The ETL Pipeline
This script serves as the engine for structural conversion.
* **Data Aggregation**: Merges relational CSV files into a unified dataset keyed by `account_id`.
* **Text Processing**: Consolidates historical support ticket text into a single string per account to allow for chronological sentiment analysis.
* **Metric Calculation**: Computes critical SaaS KPIs like `avg_resolution_time` and `avg_revenue` (MRR).

### 2. `bertfeaturegen.py` — Deep Learning NLP
This module fine-tunes a **BERT** (`bert-base-uncased`) model specifically for churn signal detection.
* **Probability Generation**: Produces a `bert_score` (0.0 to 1.0) representing the mathematical likelihood that a customer's language aligns with historical churn patterns.
* **Training**: Implements a PyTorch training loop with an `AdamW` optimizer for high-precision text classification.

### 3. `nlp_layer.py` — Hybrid Sentiment & Intent
Adds secondary rule-based and vector-based signals to enrich the feature set.
* **VADER Sentiment**: Generates a "compound" score for immediate emotional pulse-checking.
* **Intent Detection**: A keyword engine that categorizes tickets into `pricing_issue`, `technical_issue`, or `feature_request`.
* **Embeddings**: Uses `SentenceTransformer` to create 384-dimensional vectors for semantic search.

### 4. `mlmodel.py` — The Predictive Brain
The core ML pipeline where behavioral data meets NLP intelligence.
* **Custom Engineering**: 
    * **Ticket Intensity**: $\frac{\text{Total Tickets}}{\text{Revenue} + 1}$ — Measures the "noise" or maintenance cost of an account relative to its value.
    * **Response Delay Ratio**: $\frac{\text{Response Time}}{\text{Resolution Time} + 1}$ — Highlights friction in the support experience.
* **Imbalance Handling**: Applies **SMOTE** to ensure the model effectively learns the patterns of churners, who are typically the minority class.

### 5. `app.py` — Real-Time Intelligence Dashboard
The final decision-support layer for real-time risk mitigation.
* **Live Inference**: Loads `xgb_model.pkl` to convert live sidebar inputs into churn probabilities.
* **Sensitivity Analysis**: Renders dynamic charts showing how improving metrics (like Response Time) would mathematically reduce risk.
* **Prescriptive AI**: Generates human-readable alerts (🔴 High Risk) and specific retention recommendations based on "Health Signals".
