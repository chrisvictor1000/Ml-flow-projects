import mlflow
import mlflow.sklearn

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from data import split_data
from evaluate import evaluate_model


# connect to the tracking server 
mlflow.set_tracking_uri('http://127.0.0.1:5000')

# set experiment 
mlflow.set_experiment('Breast Cancer Classification')


#Enable automatic tracking for scikit-learn
mlflow.sklearn.autolog()


# Load datasets
X_train, X_test, y_train, y_test = split_data()


params = {
    "C": 1.0,
    "max_iter": 1000,
    "random_state": 42
}

# Build the preprocessing and classification pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(**params))
])

with mlflow.start_run(run_name="lr-baseline-auto") as run:

    # Add custom metadata
    mlflow.set_tags({
        "logging_method": "automatic",
        "dataset": "Wisconsin Breast Cancer",
        "purpose": "baseline"
    })

    # Autologging captures training information
    model.fit(X_train, y_train)

    # Calculate our custom healthcare metrics
    metrics = evaluate_model(model, X_test, y_test)

    # Explicitly log standardized test metrics
    mlflow.log_metrics(metrics)

    print("Run ID:", run.info.run_id)