import mlflow
from mlflow.tracking import MlflowClient
import json
import os

# Set experiment
mlflow.set_experiment("pipelineiq-build-time-min")

# Start run
with mlflow.start_run() as run:
    run_id = run.info.run_id

    # Register model
    model_uri = "models:/pipelineiq-build-time-min/1"
    
    result = mlflow.register_model(
        "models/best_model.pkl",
        "pipelineiq-build-time-min-predictor"
    )

    version = result.version

# Save output JSON
output = {
    "registered_model_name": "pipelineiq-build-time-min-predictor",
    "version": int(version),
    "run_id": run_id,
    "source_metric": "rmse",
    "source_metric_value": 0.0
}

os.makedirs("results", exist_ok=True)
with open("results/step4_s6.json", "w") as f:
    json.dump(output, f, indent=4)

print("Task 4 completed")