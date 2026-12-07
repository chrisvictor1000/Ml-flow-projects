import mlflow
from pathlib import Path


# connect to the local tracking server 
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# create an experiment if it does not exists, 
# otherwise select existing experiment 

experiment = mlflow.set_experiment('Breast Cancer Classification')

# display experiment information 

print('Experiment name:', experiment.name)
print('Experiment ID:', experiment.experiment_id)
print('Artifact location:', experiment.artifact_location)


with mlflow.start_run(run_name='tracking-practice') as run:

    # retrieve the unique identifiers 
    print('Run ID', run.info.run_id)
    print('Experiment ID:', run.info.experiment_id)

    # we log the parameters 
    mlflow.log_param('model_type', 'LogisticRegression')
    mlflow.log_param('random_state', 100)

    # Log a descriptive term 
    mlflow.set_tag('purpose', 'learning')

    # log an example metric 
    mlflow.log_metric('demo_accuracy', 0.967)

    # create a directory for output files 
    Path('reports').mkdir(exist_ok=True)

    # create a simple artifact 
    artifact = Path('reports/tracking_notes.txt')

    artifact.write_text('First MLflow tracking exercises')

    #Upload the file to the artifact store
    mlflow.log_artifact(str(artifact))


# lets retrieve a completed run from the tracking server 
saved_run = mlflow.get_run(run.info.run_id)

# access the stored metadata 
print(saved_run.info.status)


# retrieve the logged parameters and metrics 
print(saved_run.data.params)
print(saved_run.data.metrics)
print(saved_run.data.tags)
