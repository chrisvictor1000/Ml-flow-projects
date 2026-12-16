import mlflow

# define the shared tracking configuration 

TRACKING_URI = 'http://127.0.0.1:5000'
EXPERIMENT_NAME = 'Fashion MNIST Classification'


def set_up_tracking():
    # connect to the tracking server 
    mlflow.set_tracking_uri(TRACKING_URI)

    #create or retrieve the experiment
    experiment = mlflow.set_experiment(EXPERIMENT_NAME)

    return experiment


if __name__ == '__main__':
    experiment = set_up_tracking()

    print(f'Experiment: {experiment.name}')
    print(f'Experiment ID: {experiment.experiment_id}')