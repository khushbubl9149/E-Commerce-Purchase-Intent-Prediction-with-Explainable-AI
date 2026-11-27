import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import requests
st.set_page_config(
    page_title="Purchase Intent AI",
    page_icon="🛒",
    layout="wide"
)

st.title("E-Commerce Purchase Intent AI")
st.subheader(
    "Predict customer purchase behaviour using Machine Learning"
)
page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Live Prediction",
        "Funnel Analytics",
        "Model Comparison",
        "Explainability",
        "System Metrics"
    ]
)
df = pd.read_csv("dataset/ecommerce_sessions.csv")

total_sessions = len(df)
purchases = int(df["Converted"].sum())
conversion_rate = df["Converted"].mean() * 100

col1, col2, col3 = st.columns(3)

col1.metric("Total Sessions", total_sessions)
col2.metric("Purchases", purchases)
col3.metric("Conversion Rate", f"{conversion_rate:.2f}%")
with st.form("prediction_form"):

    product_pages = st.number_input(
        "Product Related Pages", min_value=0, value=10
    )

    product_duration = st.number_input(
        "Product Duration", min_value=0.0, value=300.0
    )

    page_values = st.number_input(
        "Page Values", min_value=0.0, value=10.0
    )

    exit_rate = st.number_input(
        "Exit Rate", min_value=0.0,
        max_value=1.0, value=0.05
    )

    submit = st.form_submit_button("Predict Purchase")

    if submit:
        st.info("Complete the form with all required session features before scoring.")
        fig = px.bar(
    df.groupby("Month")["Converted"].mean().reset_index(),
    x="Month",
    y="Converted",
    title="Monthly Conversion Rate"
)

st.plotly_chart(fig, use_container_width=True)
results_df = pd.read_csv(
    "models/model_comparison.csv"
)

st.dataframe(results_df, use_container_width=True)