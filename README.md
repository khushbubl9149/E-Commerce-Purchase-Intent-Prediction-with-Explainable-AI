# E-Commerce Purchase Intent Prediction with Explainable AI
# Project: E-Commerce Purchase Intent Prediction with Explainable AI

I developed this project to understand how Machine Learning can be used to predict customer purchasing behaviour on an e-commerce website.

The main objective was to predict whether a visitor would complete a purchase based on their browsing activities, such as the number of pages visited, time spent on different pages, bounce rate, exit rate, visitor type, and other session-related information.

I started by exploring and preparing the dataset, followed by data preprocessing and feature transformation. I trained and compared six Machine Learning algorithms: Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM, and CatBoost.

After model evaluation, I saved the selected model and built an interactive Streamlit dashboard. The dashboard provides different sections for purchase prediction, funnel analytics, model comparison, explainability, and system metrics.

I also developed a FastAPI application to expose the prediction functionality through a REST API. To understand model performance and maintain experiment records, I integrated MLflow.

Finally, I containerized the dashboard and API using Docker Compose so that both services can run in separate containers.

This project helped me understand how different components of a Machine Learning application work together in a practical, end-to-end workflow.

## Project Overview

This project uses Machine Learning to predict whether an online shopping visitor is likely to make a purchase. It also uses Explainable AI (SHAP) to help understand which customer behaviours influence the prediction.

The project includes an interactive Streamlit dashboard, a FastAPI prediction service, MLflow experiment tracking, and Docker deployment.

## Objectives

- Predict customer purchase intentions using Machine Learning.
- Analyse customer browsing behaviour.
- Compare multiple classification algorithms.
- Explain model predictions using SHAP.
- Provide an interactive dashboard for analysis and prediction.
- Track model experiments using MLflow.
- Deploy the application using Docker.

## Dataset

The project uses an e-commerce customer session dataset.

- Target variable: `Converted`
- `0`: No purchase
- `1`: Purchase

The dataset contains customer browsing and session-related information, including page visits, browsing duration, bounce rates, exit rates, visitor type, and weekend activity.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- LightGBM
- CatBoost
- Streamlit
- FastAPI
- SHAP
- Matplotlib and Plotly
- MLflow
- Docker

## Machine Learning Models

The project compares six classification algorithms:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. XGBoost
5. LightGBM
6. CatBoost

Models are evaluated using accuracy, precision, recall, and F1-score.

## Explainable AI

SHAP (SHapley Additive exPlanations) is used to understand feature importance and explain how input features influence model predictions.

## Application Features

- Overview dashboard
- Live purchase prediction
- Funnel analytics
- Model comparison
- SHAP explainability
- System metrics
- REST API for predictions
- MLflow experiment tracking
- Docker-based deployment

## Project Structure

```text
Ecommerce-Purchase-Intent-XAI/
│
├── dashboard/
│   └── app.py
│
├── dataset/
│   └── ecommerce_sessions.csv
│
├── models/
│   ├── best_purchase_model.pkl
│   └── model_comparison.csv
│
├── src/
│   └── api/
│       ├── main.py
│       └── schemas.py
│
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── requirements.txt
├── mlflow_tracking.py
└── README.md
```

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Ecommerce-Purchase-Intent-XAI
```

Create and activate a virtual environment:

```bash
python -m venv venv
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Streamlit Dashboard

```bash
streamlit run dashboard/app.py
```

Open:

`http://localhost:8501`

## Run the FastAPI Application

```bash
uvicorn src.api.main:app --reload
```

Open the API documentation:

`http://localhost:8000/docs`

## MLflow Tracking

Run:

```bash
python mlflow_tracking.py
```

Start the MLflow interface:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open:

`http://localhost:5000`

## Docker Deployment

Build the containers:

```bash
docker compose build
```

Start the application:

```bash
docker compose up -d
```

Stop the application:

```bash
docker compose down
```

Dashboard: `http://localhost:8501`

API documentation: `http://localhost:8000/docs`

## Future Improvements

- Add automated model retraining.
- Improve prediction monitoring.
- Add more advanced explainability techniques.
- Deploy the application to a cloud platform.
- Add automated testing and CI/CD.

## Author

**Khushabu Bansal**

