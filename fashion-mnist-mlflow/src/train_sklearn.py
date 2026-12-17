import time
import mlflow
import mlflow.sklearn 
import matplotlib.pyplot as plt 
from pathlib import Path


from mlflow.models import infer_signature
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


from data import get_tabular_data
from evaluate import evaluate_model, create_confusion_matrix
from tracking import set_up_tracking


# configure MLFLOW 
set_up_tracking()

# load the shared dataset 
X_train, X_val, X_test, y_train, y_val, y_test = get_tabular_data()


# define multiple model configurations


experiments = {
    'lr_baseline': LogisticRegression(
        C=1.0,
        max_iter=500,
        random_state=42
    ),

    'lr_regularized':LogisticRegression(
        C=0.1,
        max_iter=500,
        random_state=42
    ),
    'rf_50': RandomForestClassifier(
        n_estimators=50,
        random_state=42,
        n_jobs=-1
    ),
    "rf_100": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

}


# Iterate through the the experimental configurations 

for run_name, model in experiments.items():
    with mlflow.start_run(run_name=run_name):

        # Record the model configuration 
        mlflow.log_params(model.get_params())

        # ADD experiment metadata 
        mlflow.set_tags(
            {
                'famework':'scikit-learn',
                'model_type':type(model).__name__,
                'dataset':'Fashion-MNIST'
            }
        )

        # MEASURE THE TRAINING DURATION 
        start = time.perf_counter()

        model.fit(X_train, y_train)

        duration = time.perf_counter() - start 

        mlflow.log_metric('Training_time_Sec', duration)

        # generate validation predictions
        y_pred = model.predict(X_val)

        # calculate and log validation metrics

        metrics = evaluate_model(y_val, y_pred)


        mlflow.log_metrics({
            f"val_{key}": value for key, value in metrics.items()
        })

        # log the confusion matrix 
        fig = create_confusion_matrix(y_val, y_pred)

        mlflow.log_figure(fig, 'plots/confusion_matrix.png')
        plt.close(fig)


        # infer the expected model input and output schemas
        signature = infer_signature(X_val, y_pred)


        # Package the trained model using its native flavor
        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name=run_name,
            signature=signature,
            input_example=X_train[:5],
            skops_trusted_types=["sklearn.tree._tree.Tree"]
        )

        Path('reports').mkdir(exist_ok=True)
    

        # create a simple text artifact 
        artifact = Path('reports/tracking_notes.txt')

        artifact.write_text('First MLFlow tracking exercises')

        mlflow.log_artifact(str(artifact))
        

        # Display model information
        print("Run:", run_name)
        print("Model URI:", model_info.model_uri)
        print("Metrics:", metrics)