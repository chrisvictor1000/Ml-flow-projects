from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


def load_data():
     # Load the dataset as a pandas DataFrame
    data = load_breast_cancer(as_frame=True)

    # Separate predictors and target
    X = data.data
    y = data.target

    # Recode target: malignant = 1, benign = 0
    y = 1 - y

    return X, y


def split_data():
    X, y = load_data()

    # split the data while preserving the class proportions
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)