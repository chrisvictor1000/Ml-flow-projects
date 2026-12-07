import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay



from data import split_data
from evaluate import evaluate_model




# connect to the server 
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# select our existing experiment 
mlflow.set_experiment('Breast Cancer Classification')


# load the datasets 
X_train, X_test, y_train, y_test = split_data()

# define the  model configuration separately 

params = {
    "C": 1.0,
    "max_iter": 1000,
    "random_state": 42
}


#Unpack the parameter dictionary into the classifier 

model = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(**params))
])


with mlflow.start_run(run_name='lr-baseline') as run:

    # log multiple parameters
    mlflow.log_params(params)

    # log addition configuration details 
    mlflow.log_param('model_type', 'LogisticRegression')
    mlflow.log_param('test_size', 0.2)
    mlflow.log_param('scaler', 'StandardScaler')


    # add descriptive metadata
    mlflow.set_tags({
        'logging_method':'manual',
        'dataset':'wisconsin Breast Cancer',
        'purpose':'baseline'
    })

     # Train the model
    model.fit(X_train, y_train)

    # Evaluate model performance
    metrics = evaluate_model(model, X_test, y_test)

    # Log all evaluation metrics
    mlflow.log_metrics(metrics)

    #generate the confusion matrix 
    cm = ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, display_labels=['Benign', 'Malignant'])


    # log the figure directly in mlflow 
    mlflow.log_figure(cm.figure_, 'plots/confusion_matrix.png')

    plt.close(cm.figure_)

    #generate ROC curve
    roc = RocCurveDisplay.from_estimator(
        model, X_test, y_test
    )

    #Log the ROC curve
    mlflow.log_figure(
        roc.figure_,
        'plots/roc_curve.png'
    )

    plt.close(roc.figure_)


    # log the complete trained pipeline 
    model_info = mlflow.sklearn.log_model(
        sk_model=model,
        name='breast_cancer_model',
        input_example=X_train.head(5)
    )

    #displaty identifiers for future retrieval 
    print("Model URI:", model_info.model_uri)
    print("Run ID:", run.info.run_id)