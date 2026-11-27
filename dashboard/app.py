
import streamlit as st
from pathlib import Path
import pandas as pd
import plotly.express as px
import joblib
import shap
import matplotlib.pyplot as plt
import numpy as np

# --------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Purchase Intent AI",
    page_icon="🛒",
    layout="wide"
)

# --------------------------------
# 2. PROJECT PATHS
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

DATA_PATH = PROJECT_DIR / "dataset" / "ecommerce_sessions.csv"
MODEL_PATH = PROJECT_DIR / "models" / "best_purchase_model.pkl"
RESULTS_PATH = PROJECT_DIR / "models" / "model_comparison.csv"

# --------------------------------
# 3. LOAD DATA AND MODEL
# --------------------------------

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


if not DATA_PATH.exists():
    st.error(f"Dataset not found: {DATA_PATH}")
    st.stop()

if not MODEL_PATH.exists():
    st.error(f"Trained model not found: {MODEL_PATH}")
    st.stop()

df = load_data()
model = load_model()

# --------------------------------
# 4. TITLE AND NAVIGATION
# --------------------------------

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

# --------------------------------
# 5. OVERVIEW
# --------------------------------

if page == "Overview":

    st.header("Project Overview")

    total_sessions = len(df)
    purchases = int(df["Converted"].sum())
    conversion_rate = df["Converted"].mean() * 100

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Sessions", total_sessions)
    col2.metric("Purchases", purchases)
    col3.metric("Conversion Rate", f"{conversion_rate:.2f}%")

    st.subheader("Monthly Conversion Rate")

    monthly_data = (
        df.groupby("Month")["Converted"]
        .mean()
        .reset_index()
    )

    fig = px.bar(
        monthly_data,
        x="Month",
        y="Converted",
        title="Monthly Conversion Rate",
        labels={"Converted": "Conversion Rate"}
    )

    fig.update_layout(
        yaxis_tickformat=".0%",
        xaxis_title="Month",
        yaxis_title="Conversion Rate"
    )

    st.plotly_chart(fig, use_container_width=True)


# --------------------------------
# 6. LIVE PURCHASE PREDICTION
# --------------------------------

elif page == "Live Prediction":

    st.header("Live Purchase Prediction")

    with st.form("prediction_form"):

        st.write("Enter customer browsing session details")

        col1, col2 = st.columns(2)

        with col1:

            administrative = st.number_input(
                "Administrative Pages", min_value=0, value=1
            )

            administrative_duration = st.number_input(
                "Administrative Duration", min_value=0.0, value=10.0
            )

            informational = st.number_input(
                "Informational Pages", min_value=0, value=0
            )

            informational_duration = st.number_input(
                "Informational Duration", min_value=0.0, value=0.0
            )

            product_related = st.number_input(
                "Product Related Pages", min_value=0, value=10
            )

            product_duration = st.number_input(
                "Product Related Duration", min_value=0.0, value=300.0
            )

            bounce_rate = st.number_input(
                "Bounce Rate",
                min_value=0.0,
                max_value=1.0,
                value=0.02
            )

            exit_rate = st.number_input(
                "Exit Rate",
                min_value=0.0,
                max_value=1.0,
                value=0.05
            )

            page_values = st.number_input(
                "Page Values", min_value=0.0, value=10.0
            )

        with col2:

            special_day = st.number_input(
                "Special Day",
                min_value=0.0,
                max_value=1.0,
                value=0.0
            )

            month = st.selectbox(
                "Month",
                [
                    "Feb", "Mar", "May", "June", "Jul",
                    "Aug", "Sep", "Oct", "Nov", "Dec"
                ]
            )

            operating_system = st.selectbox(
                "Operating System", list(range(1, 9))
            )

            browser = st.selectbox(
                "Browser", list(range(1, 14))
            )

            region = st.selectbox(
                "Region", list(range(1, 10))
            )

            traffic_type = st.selectbox(
                "Traffic Type", list(range(1, 21))
            )

            visitor_type = st.selectbox(
                "Visitor Type",
                ["Returning_Visitor", "New_Visitor", "Other"]
            )

            weekend = st.selectbox(
                "Weekend",
                [False, True],
                format_func=lambda x: "Yes" if x else "No"
            )

        submit = st.form_submit_button("Predict Purchase")

    if submit:

        input_data = pd.DataFrame([{
            "Administrative": administrative,
            "Administrative_Duration": administrative_duration,
            "Informational": informational,
            "Informational_Duration": informational_duration,
            "ProductRelated": product_related,
            "ProductRelated_Duration": product_duration,
            "BounceRates": bounce_rate,
            "ExitRates": exit_rate,
            "PageValues": page_values,
            "SpecialDay": special_day,
            "Month": month,
            "OperatingSystems": operating_system,
            "Browser": browser,
            "Region": region,
            "TrafficType": traffic_type,
            "VisitorType": visitor_type,
            "Weekend": weekend
        }])

        try:

            prediction = model.predict(input_data)[0]
            probabilities = model.predict_proba(input_data)[0]

            positive_index = list(model.classes_).index(1)

            purchase_probability = (
                probabilities[positive_index] * 100
            )

            st.subheader("Prediction Result")

            if prediction == 1:
                st.success(
                    "Customer is likely to make a purchase!"
                )
            else:
                st.warning(
                    "Customer is unlikely to make a purchase."
                )

            st.metric(
                "Purchase Probability",
                f"{purchase_probability:.2f}%"
            )

            st.progress(
                float(purchase_probability / 100)
            )

        except Exception as e:
            st.error(f"Prediction Error: {e}")


# --------------------------------
# 7. FUNNEL ANALYTICS
# --------------------------------

elif page == "Funnel Analytics":

    st.header("Customer Funnel Analytics")

    total = len(df)

    product_browsing = int(
        (df["ProductRelated"] > 0).sum()
    )

    high_intent = int(
        (df["PageValues"] > 0).sum()
    )

    purchases = int(df["Converted"].sum())

    funnel_data = pd.DataFrame({
        "Stage": [
            "Total Sessions",
            "Product Browsing",
            "High Purchase Intent",
            "Completed Purchases"
        ],
        "Customers": [
            total,
            product_browsing,
            high_intent,
            purchases
        ]
    })

    fig = px.funnel(
        funnel_data,
        x="Customers",
        y="Stage",
        title="Customer Purchase Funnel"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        funnel_data,
        use_container_width=True
    )


# --------------------------------
# 8. MODEL COMPARISON
# --------------------------------

elif page == "Model Comparison":

    st.header("Machine Learning Model Comparison")

    if RESULTS_PATH.exists():

        results_df = pd.read_csv(RESULTS_PATH)

        st.dataframe(
            results_df,
            use_container_width=True
        )

        numeric_columns = results_df.select_dtypes(
            include="number"
        ).columns.tolist()

        if numeric_columns:

            metric = st.selectbox(
                "Select Evaluation Metric",
                numeric_columns
            )

            fig = px.bar(
                results_df,
                x=results_df.columns[0],
                y=metric,
                title=f"Model Comparison - {metric}"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    else:

        st.error(
            f"Model comparison file not found: {RESULTS_PATH}"
        )


# --------------------------------
# 9. EXPLAINABILITY
# --------------------------------


elif page == "Explainability":

    st.header("SHAP Explainability")
    st.write(
        "Understand which customer behaviours influence "
        "purchase predictions."
    )

    # Load original training data
    X = df.drop("Converted", axis=1)

    # Transform customer features
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    X_processed = preprocessor.transform(X)

    if hasattr(X_processed, "toarray"):
        X_processed = X_processed.toarray()

    feature_names = preprocessor.get_feature_names_out()

    X_processed_df = pd.DataFrame(
        X_processed,
        columns=feature_names
    )

    # Select a sample for explanation
    X_sample = X_processed_df.sample(
        min(200, len(X_processed_df)),
        random_state=42
    )

    # Create SHAP explainer
    explainer = shap.LinearExplainer(
        classifier,
        X_processed_df.sample(
            min(200, len(X_processed_df)),
            random_state=42
        )
    )

    shap_values = explainer.shap_values(X_sample)

    st.subheader("Global Feature Importance")

    fig, ax = plt.subplots(figsize=(10, 6))

    shap.summary_plot(
        shap_values,
        X_sample,
        plot_type="bar",
        show=False
    )

    st.pyplot(fig)
    plt.close(fig)


# --------------------------------
# 10. SYSTEM METRICS
# --------------------------------

elif page == "System Metrics":

    st.header("System Performance Metrics")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Dataset Rows",
        len(df)
    )

    col2.metric(
        "Dataset Features",
        len(df.columns) - 1
    )

    col3.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )

    st.subheader("Model Information")

    if hasattr(model, "named_steps"):

        st.write(
            "Pipeline Steps:",
            list(model.named_steps.keys())
        )

        classifier = list(model.named_steps.values())[-1]

        st.write(
            "Model Type:",
            type(classifier).__name__
        )

    else:

        st.write(
            "Model Type:",
            type(model).__name__
        )

    st.write(
        "Prediction Classes:",
        list(model.classes_)
    )

    st.write(
        "Dataset Shape:",
        df.shape
    )

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )
