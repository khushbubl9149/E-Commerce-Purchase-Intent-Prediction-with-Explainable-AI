
import mlflow
import mlflow.sklearn
import joblib
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "best_purchase_model.pkl"
CSV_PATH = BASE_DIR / "models" / "model_comparison.csv"
DB_PATH = BASE_DIR / "mlflow.db"

mlflow.set_tracking_uri(f"sqlite:///{DB_PATH.as_posix()}")
mlflow.set_experiment("Ecommerce_Purchase_Intent")

model = joblib.load(MODEL_PATH)
results = pd.read_csv(CSV_PATH)

# Log all six model evaluation results
for _, row in results.iterrows():

    with mlflow.start_run(run_name=str(row["Model"])):

        mlflow.log_param("model_type", str(row["Model"]))

        mlflow.log_metric("accuracy", float(row["Accuracy"]))
        mlflow.log_metric("precision", float(row["Precision"]))
        mlflow.log_metric("recall", float(row["Recall"]))
        mlflow.log_metric("f1_score", float(row["F1 Score"]))

        print(f"Logged metrics for {row['Model']}")

# Log the saved best model separately
with mlflow.start_run(run_name="Best_Purchase_Model_Artifact"):

    classifier_name = type(
        model.named_steps["classifier"]
    ).__name__

    mlflow.log_param("model_type", classifier_name)
    mlflow.log_param("threshold", 0.5)

    mlflow.sklearn.log_model(
        model,
        name="purchase_intent_model",
        skops_trusted_types=["numpy.dtype"]
    )

print("All model metrics and model artifact logged successfully!")
