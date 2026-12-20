
import mlflow
from mlflow.tracking import MlflowClient

# ==================================
# 1. Connect to MLflow
# ==================================

mlflow.set_tracking_uri("sqlite:///mlflow.db")

client = MlflowClient()

experiment_name = "Customer-Churn-Prediction"

# ==================================
# 2. Find experiment
# ==================================

experiment = client.get_experiment_by_name(
    experiment_name
)

if experiment is None:
    raise ValueError("Experiment not found!")

# ==================================
# 3. Get all successful runs
# ==================================

runs = client.search_runs(
    experiment_ids=[experiment.experiment_id],
    filter_string="attributes.status = 'FINISHED'",
    order_by=["metrics.f1_score DESC"]
)

if not runs:
    raise ValueError("No successful training runs!")

# ==================================
# 4. Select best run
# ==================================

best_run = runs[0]

best_run_id = best_run.info.run_id
best_f1 = best_run.data.metrics["f1_score"]
best_algorithm = best_run.data.params["algorithm"]

print("Best model:", best_algorithm)
print("Best F1 Score:", best_f1)
print("Run ID:", best_run_id)

# ==================================
# 5. Register model
# ==================================

model_name = "CustomerChurnModel"

model_uri = f"runs:/{best_run_id}/churn_model"

registered_model = mlflow.register_model(
    model_uri=model_uri,
    name=model_name
)

print("Model registered successfully!")
print("Model version:", registered_model.version)

# ==================================
# 6. Assign champion alias
# ==================================

client.set_registered_model_alias(
    name=model_name,
    alias="champion",
    version=registered_model.version
)

print("Champion alias assigned!")
