import pandas as pd
import numpy as np

# ML utilities
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler

# Handling imbalanced data
from imblearn.over_sampling import SMOTE

# Model
from xgboost import XGBClassifier



# -------------------------------
# 1. LOAD DATA
# -------------------------------
# Load the enriched dataset containing engineered + BERT features
df = pd.read_csv("bert_enriched_dataset.csv")

print("Dataset loaded:", df.shape)



# -------------------------------
# 2. FEATURE ENGINEERING
# -------------------------------
# Create additional business-relevant features to improve model learning

# Ticket intensity: how many tickets per unit revenue (indicates stress/load)
df["ticket_intensity"] = df["total_tickets"] / (df["avg_revenue"] + 1)

# Response delay ratio: compares response time vs resolution time efficiency
df["response_delay_ratio"] = df["avg_response_time"] / (df["avg_resolution_time"] + 1)



# -------------------------------
# 3. SELECT FEATURES
# -------------------------------
# Final feature set used for training the model
features = [
    "total_tickets",
    "avg_resolution_time",
    "avg_response_time",
    "avg_revenue",
    "ticket_intensity",
    "response_delay_ratio",
    "bert_score"   # NLP-derived sentiment/embedding score
]

# Handle missing values to avoid model training errors
X = df[features].fillna(0)

# Target variable (binary classification: churn or not churn)
y = df["churn_flag"].astype(int)



# -------------------------------
# 4. TRAIN TEST SPLIT
# -------------------------------
# Split dataset into training and testing sets
# Stratify ensures class distribution is preserved in both sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTrain shape:", X_train.shape)
print("Test shape :", X_test.shape)



# -------------------------------
# 5. SCALE FEATURES
# -------------------------------
# Standardization ensures all features contribute equally to model learning
# (mean = 0, standard deviation = 1)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)  # fit only on training data
X_test = scaler.transform(X_test)        # transform test data using same scaler



# -------------------------------
# 6. APPLY SMOTE (ONLY ON TRAIN)
# -------------------------------
# SMOTE (Synthetic Minority Oversampling Technique)
# Used to handle class imbalance by generating synthetic minority samples

print("\nBefore SMOTE:")
print(y_train.value_counts())

smote = SMOTE(random_state=42)
X_train, y_train = smote.fit_resample(X_train, y_train)

print("\nAfter SMOTE:")
print(pd.Series(y_train).value_counts())



# -------------------------------
# 7. MODEL (XGBOOST)
# -------------------------------
# XGBoost classifier - powerful gradient boosting model for tabular data

model = XGBClassifier(
    n_estimators=300,        # number of trees
    max_depth=6,             # tree depth control (prevents overfitting)
    learning_rate=0.03,      # step size shrinkage
    subsample=0.85,          # row sampling for each tree
    colsample_bytree=0.85,   # feature sampling for each tree
    random_state=42,
    eval_metric='logloss'    # evaluation metric during training
)

# Train model on balanced dataset
model.fit(X_train, y_train)



# -------------------------------
# 8. PREDICTIONS
# -------------------------------
# Predict probability of churn (not just class labels)
y_proba = model.predict_proba(X_test)[:, 1]

# Custom threshold instead of default 0.5
# Lower threshold increases recall (useful for churn detection)
threshold = 0.20
y_pred = (y_proba >= threshold).astype(int)



# -------------------------------
# 9. EVALUATION
# -------------------------------
# Confusion matrix: shows TP, FP, TN, FN
print("\n--- Confusion Matrix ---")
print(confusion_matrix(y_test, y_pred))

# Precision, recall, F1-score for classification performance
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred))

# ROC-AUC: measures model’s ability to separate classes
print("\n--- ROC-AUC Score ---")
print(roc_auc_score(y_test, y_proba))



# -------------------------------
# 10. SAVE MODEL + SCALER
# -------------------------------
# Save trained model and scaler for deployment or future inference
import joblib

joblib.dump(model, "xgb_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Model and scaler saved successfully")