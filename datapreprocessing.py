import pandas as pd

# -------------------------------
# 1. LOAD DATA
# -------------------------------
def load_data():
    accounts = pd.read_csv("ravenstack_accounts.csv")
    subscriptions = pd.read_csv("ravenstack_subscriptions.csv")
    tickets = pd.read_csv("ravenstack_support_tickets.csv")
    churn = pd.read_csv("ravenstack_churn_events.csv")
    usage = pd.read_csv("ravenstack_feature_usage.csv")

    return accounts, subscriptions, tickets, churn, usage


# -------------------------------
# 2. CLEAN COLUMN NAMES
# -------------------------------
def clean_columns(df):
    df.columns = df.columns.str.lower().str.strip()
    return df


# -------------------------------
# 3. BASIC CLEANING
# -------------------------------
def basic_cleaning(accounts, subscriptions, tickets, churn, usage):
    accounts = clean_columns(accounts)
    subscriptions = clean_columns(subscriptions)
    tickets = clean_columns(tickets)
    churn = clean_columns(churn)
    usage = clean_columns(usage)

    return accounts, subscriptions, tickets, churn, usage


# -------------------------------
# 4. HANDLE MISSING VALUES
# -------------------------------
def handle_missing(tickets, churn):
    if "ticket_text" in tickets.columns:
        tickets["ticket_text"] = tickets["ticket_text"].fillna("")

    if "feedback_text" in churn.columns:
        churn["feedback_text"] = churn["feedback_text"].fillna("")

    return tickets, churn


# -------------------------------
# 5. MERGE DATASETS
# -------------------------------
def merge_data(accounts, subscriptions, tickets, churn):
    df = tickets.merge(accounts, on="account_id", how="left")
    df = df.merge(subscriptions, on="account_id", how="left")
    df = df.merge(churn, on="account_id", how="left")

    return df


# -------------------------------
# 6. SAVE FINAL DATASET (ROW LEVEL)
# -------------------------------
def save_final_dataset(df):
    df.to_csv("final_dataset.csv", index=False)
    print("✅ Saved: final_dataset.csv (includes feedback_text)")


# -------------------------------
# 7. CREATE ENRICHED DATASET
# -------------------------------
def create_enriched_dataset(final_df):
    print("Creating enriched dataset...")

    important_cols = [
        "account_id",
        "ticket_id",
        "resolution_time_hours",
        "first_response_time_minutes",
        "mrr_amount",
        "churn_flag_y",
        "feedback_text"
    ]

    df = final_df[important_cols].copy()

    # Remove duplicate ticket entries
    df = df.drop_duplicates(subset=["ticket_id", "account_id"])

    # -------------------------------
    # 🔥 CLEAN TEXT PROPERLY
    # -------------------------------
    df["feedback_text"] = df["feedback_text"].astype(str)
    df["feedback_text"] = df["feedback_text"].str.strip()

    # Remove 'nan', empty strings
    df["feedback_text"] = df["feedback_text"].apply(
        lambda x: "" if x.lower() == "nan" else x
    )

    # -------------------------------
    # 🔥 TEXT AGGREGATION FUNCTION
    # -------------------------------
    def combine_texts(texts):
        clean = [
            t.strip() for t in texts
            if t and t.strip() != "" and t.lower() != "nan"
        ]

        # Remove duplicates while preserving order
        seen = set()
        unique = []
        for t in clean:
            if t not in seen:
                seen.add(t)
                unique.append(t)

        return " | ".join(unique)

    # -------------------------------
    # AGGREGATION
    # -------------------------------
    enriched_df = df.groupby("account_id").agg({
        "ticket_id": "count",
        "resolution_time_hours": "mean",
        "first_response_time_minutes": "mean",
        "mrr_amount": "mean",
        "churn_flag_y": "max",
        "feedback_text": combine_texts
    }).reset_index()

    # Rename columns
    enriched_df.columns = [
        "account_id",
        "total_tickets",
        "avg_resolution_time",
        "avg_response_time",
        "avg_revenue",
        "churn_flag",
        "all_feedback_text"
    ]

    # Fill empty text rows properly
    enriched_df["all_feedback_text"] = enriched_df["all_feedback_text"].fillna("")

    enriched_df.to_csv("enriched_dataset.csv", index=False)

    print("✅ Saved: enriched_dataset.csv (clean text + metrics)")

    return enriched_df


# -------------------------------
# MAIN FUNCTION
# -------------------------------
def run_preprocessing():
    print("Starting preprocessing...")

    accounts, subscriptions, tickets, churn, usage = load_data()

    accounts, subscriptions, tickets, churn, usage = basic_cleaning(
        accounts, subscriptions, tickets, churn, usage
    )

    tickets, churn = handle_missing(tickets, churn)

    final_df = merge_data(accounts, subscriptions, tickets, churn)

    save_final_dataset(final_df)

    create_enriched_dataset(final_df)

    print("✅ Preprocessing completed!")


# Run
if __name__ == "__main__":
    run_preprocessing()