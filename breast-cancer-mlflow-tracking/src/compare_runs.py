import mlflow
from mlflow.tracking import MlflowClient
from pathlib import Path

# Connect to the tracking server
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# Retrieve an existing experiment by name
experiment = mlflow.get_experiment_by_name(
    "Breast Cancer Classification"
)

# Extract the experiment identifier
experiment_id = experiment.experiment_id

print("Experiment ID:", experiment_id)


# retrieve all runs belonging to the experiment 
runs = mlflow.search_runs(
    experiment_ids = [experiment_id]
)

# Display the first five records
print(runs.head())

# Inspect available columns
print(runs.columns.tolist())

# Count the retrieved runs
print("Total runs:", len(runs))

# Retrieve successfully completed manual runs
manual_runs = mlflow.search_runs(
    experiment_ids=[experiment_id],
    filter_string=(
        "attributes.status = 'FINISHED' AND "
        "tags.logging_method = 'manual'"
    ),
    order_by=["metrics.roc_auc DESC"]
)

print(manual_runs)


# Retrieve completed model training runs only
# This excludes our synthetic Phase 3 practice runs
results = mlflow.search_runs(
    experiment_ids=[experiment_id],
    filter_string=(
        "attributes.status = 'FINISHED' AND "
        "metrics.accuracy >= 0"
    )
)

# Select relevant columns
columns = [
    "run_id",
    "tags.mlflow.runName",
    "tags.logging_method",
    "metrics.accuracy",
    "metrics.sensitivity",
    "metrics.specificity",
    "metrics.precision",
    "metrics.f1_score",
    "metrics.roc_auc"
]

# Reindex prevents errors if a column is absent
comparison = results.reindex(columns=columns)

print(comparison.to_string(index=False))

# Initialize the tracking client
client = MlflowClient()

# Select a completed run
run_id = results.iloc[0]["run_id"]

# Retrieve the run object
run = client.get_run(run_id)

# Inspect individual components
print("Run name:", run.info.run_name)
print("Parameters:", run.data.params)
print("Metrics:", run.data.metrics)
print("Tags:", run.data.tags)


# Ensure the reports directory exists
Path("reports").mkdir(exist_ok=True)

# Export comparison results for GitHub documentation
comparison.to_csv(
    "reports/experiment_results.csv",
    index=False
)

print("Experiment results exported.")