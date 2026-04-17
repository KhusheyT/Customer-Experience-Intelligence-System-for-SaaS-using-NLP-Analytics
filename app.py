import streamlit as st
import numpy as np
import pandas as pd
import joblib

# -------------------------------
# LOAD MODEL
# -------------------------------
model = joblib.load("xgb_model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="Customer Experience Intelligence", layout="wide")

# -------------------------------
# HEADER
# -------------------------------
st.title("📊 Customer Experience Intelligence System")
st.markdown("""
This system predicts **customer churn risk** using a hybrid approach:

- 🧠 **BERT NLP Model** → analyzes customer feedback sentiment  
- ⚙️ **XGBoost Model** → analyzes behavioral & operational data  

Together, they provide **data-driven churn predictions and actionable insights**.
""")

st.markdown("---")

# -------------------------------
# SIDEBAR INPUT
# -------------------------------
st.sidebar.header("🔧 Customer Inputs")

st.sidebar.markdown("""
Provide customer-related metrics:

- **Support Tickets** → number of issues raised  
- **Resolution Time** → how quickly issues are solved  
- **Response Time** → how fast support replies  
- **Revenue** → customer value  
- **Sentiment Score** → feedback positivity (from NLP)
""")

total_tickets = st.sidebar.number_input("Support Tickets", value=5)
avg_resolution_time = st.sidebar.number_input("Resolution Time", value=30.0)
avg_response_time = st.sidebar.number_input("Response Time", value=80.0)
avg_revenue = st.sidebar.number_input("Customer Revenue", value=5000.0)

bert_score = st.sidebar.slider("Customer Sentiment Score", 0.0, 1.0, 0.2)

# -------------------------------
# FEATURE ENGINEERING
# -------------------------------
ticket_intensity = total_tickets / (avg_revenue + 1)
response_delay_ratio = avg_response_time / (avg_resolution_time + 1)

features = np.array([[ 
    total_tickets,
    avg_resolution_time,
    avg_response_time,
    avg_revenue,
    ticket_intensity,
    response_delay_ratio,
    bert_score
]])

features_scaled = scaler.transform(features)

# -------------------------------
# PREDICT
# -------------------------------
if st.sidebar.button("🚀 Analyze Customer"):

    prob = float(model.predict_proba(features_scaled)[0][1])
    churn_percentage = prob * 100

    # -------------------------------
    # RISK BANNER
    # -------------------------------
    st.subheader("🔍 Overall Risk Assessment")

    if prob < 0.3:
        st.success(f"🟢 LOW RISK CUSTOMER ({churn_percentage:.2f}%)")
        st.write("This customer is stable with a low likelihood of churn.")
    elif prob < 0.6:
        st.warning(f"🟠 MEDIUM RISK CUSTOMER ({churn_percentage:.2f}%)")
        st.write("This customer shows early signs of dissatisfaction and should be monitored.")
    else:
        st.error(f"🔴 HIGH RISK CUSTOMER ({churn_percentage:.2f}%)")
        st.write("This customer is highly likely to churn. Immediate action is recommended.")

    # -------------------------------
    # KPI SECTION
    # -------------------------------
    st.subheader("📈 Key Risk Indicators")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Churn Probability", f"{churn_percentage:.2f}%")
        st.caption("Model-estimated probability that the customer will churn.")

    with col2:
        if prob < 0.3:
            st.markdown("### 🟢 LOW RISK")
        elif prob < 0.6:
            st.markdown("### 🟠 MEDIUM RISK")
        else:
            st.markdown("### 🔴 HIGH RISK")
        st.caption("Categorized risk level based on probability thresholds.")

    with col3:
        if prob < 0.3:
            st.success("SAFE CUSTOMER")
        elif prob < 0.6:
            st.warning("WATCHLIST CUSTOMER")
        else:
            st.error("AT-RISK CUSTOMER")
        st.caption("Customer segmentation for business actions.")

    # -------------------------------
    # PROGRESS BAR
    # -------------------------------
    st.progress(int(prob * 100))
    st.caption("Visual representation of churn probability.")

    st.markdown("---")

    # -------------------------------
    # CUSTOMER HEALTH SIGNALS
    # -------------------------------
    st.subheader("📊 Customer Health Signals")
    st.markdown("Operational indicators that influence churn behavior.")

    col1, col2, col3 = st.columns(3)

    with col1:
        if total_tickets > 8:
            st.error(f"🔴 Tickets: {total_tickets} → High support demand")
        else:
            st.success(f"🟢 Tickets: {total_tickets} → Normal usage")

    with col2:
        if avg_response_time > 100:
            st.error(f"🔴 Response Time: {avg_response_time} → Slow support")
        else:
            st.success(f"🟢 Response Time: {avg_response_time} → Efficient")

    with col3:
        if avg_revenue < 1000:
            st.warning(f"🟠 Revenue: {avg_revenue} → Low-value customer")
        else:
            st.success(f"🟢 Revenue: {avg_revenue} → High-value customer")

    st.markdown("---")

    # -------------------------------
    # EXPERIENCE ANALYTICS
    # -------------------------------
    st.subheader("📊 Customer Experience Overview")
    st.markdown("Snapshot of key behavioral and sentiment metrics.")

    exp_df = pd.DataFrame({
        "Metric": ["Tickets", "Response Time", "Resolution Time", "Revenue", "Sentiment"],
        "Value": [total_tickets, avg_response_time, avg_resolution_time, avg_revenue, bert_score]
    })

    st.bar_chart(exp_df.set_index("Metric"))

    # -------------------------------
    # LINE GRAPHS
    # -------------------------------
    st.subheader("📈 Sensitivity Analysis")
    st.markdown("""
These graphs show how churn probability changes when key variables vary:

- Left: Impact of **response time**
- Right: Impact of **customer sentiment**
""")

    col1, col2 = st.columns(2)

    # Response Time vs Churn
    with col1:
        response_range = np.linspace(10, 200, 50)
        churn_probs = []

        for rt in response_range:
            temp_features = np.array([[ 
                total_tickets,
                avg_resolution_time,
                rt,
                avg_revenue,
                total_tickets/(avg_revenue+1),
                rt/(avg_resolution_time+1),
                bert_score
            ]])
            temp_scaled = scaler.transform(temp_features)
            churn_probs.append(float(model.predict_proba(temp_scaled)[0][1]))

        df_rt = pd.DataFrame({
            "Response Time": response_range,
            "Churn": churn_probs
        })

        st.line_chart(df_rt.set_index("Response Time"))

    # Sentiment vs Churn
    with col2:
        bert_range = np.linspace(0, 1, 50)
        churn_probs = []

        for bs in bert_range:
            temp_features = np.array([[ 
                total_tickets,
                avg_resolution_time,
                avg_response_time,
                avg_revenue,
                total_tickets/(avg_revenue+1),
                avg_response_time/(avg_resolution_time+1),
                bs
            ]])
            temp_scaled = scaler.transform(temp_features)
            churn_probs.append(float(model.predict_proba(temp_scaled)[0][1]))

        df_bs = pd.DataFrame({
            "Sentiment": bert_range,
            "Churn": churn_probs
        })

        st.line_chart(df_bs.set_index("Sentiment"))

    st.markdown("---")

    # -------------------------------
    # AI INSIGHTS
    # -------------------------------
    st.subheader("🧠 AI Insights & Recommendations")
    st.markdown("Key factors influencing churn risk and suggested actions.")

    if prob > 0.6:
        st.error("High churn risk detected. Immediate retention strategies required.")
    elif prob > 0.3:
        st.warning("Moderate churn risk. Monitor and engage proactively.")
    else:
        st.success("Customer is stable with low churn risk.")

    insights = []

    if total_tickets > 8:
        insights.append("🔺 High number of support tickets indicates dissatisfaction.")

    if avg_response_time > 100:
        insights.append("🔺 Slow response time negatively impacts customer experience.")

    if bert_score > 0.5:
        insights.append("🔺 Negative sentiment detected from feedback.")

    if avg_revenue > 4000:
        insights.append("🔻 High-value customer — prioritize retention efforts.")

    if avg_resolution_time < 25:
        insights.append("🔻 Fast issue resolution improves satisfaction.")

    if len(insights) == 0:
        insights.append("No major risk drivers detected.")

    for i in insights:
        st.write(i)