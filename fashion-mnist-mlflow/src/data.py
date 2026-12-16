import numpy as np


from torchvision.datasets import FashionMNIST
from sklearn.model_selection import train_test_split



# shared experimental settings 

RANDOM_STATE = 42
SUBSET_SIZE = 10000


# map numerical targets to clothing categories

CLASS_NAMES =  [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]

def load_data():

    # download the official training dataset

    train = FashionMNIST(
        root='data',
        train=True,
        download=True
    )

    test = FashionMNIST(
        root='data',
        train=False,
        download=True
    )

    # convert to tensors into numpy arrays 
    X = train.data.numpy()
    y = train.targets.numpy()

    X_test = test.data.numpy()
    y_test = test.targets.numpy()

    return X, y, X_test, y_test


# create reproducible data splits 

def prepare_data():

    X, y, X_test, y_test = load_data()

    # select the representation subset for faster training 
    X, _, y, _ = train_test_split(
        X,
        y,
        train_size=SUBSET_SIZE,
        stratify=y,
        random_state=RANDOM_STATE
    )

    # Split the subset into training and validation
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE
    )


    # Normalize the pixel values from 0-255 to 0-1
    X_train = X_train.astype(np.float32) / 255.0
    X_val = X_val.astype(np.float32) / 255.0
    X_test = X_test.astype(np.float32) / 255.0 


    return X_train, X_val, X_test, y_train, y_val, y_test


# create a representation for requirements of each learning model 
def get_tabular_data():

    # retrieve the shared dataset

    X_train, X_val, X_test, y_train, y_val, y_test = prepare_data()


    # flatten each 28x28 into 784 features 
    X_train = X_train.reshape(-1, 784)
    X_val = X_val.reshape(-1, 784)
    X_test = X_test.reshape(-1, 784)


    return X_train, X_val, X_test, y_train, y_val, y_test


# create Image data for Pytorch representation 

def get_image_data():

    X_train, X_val, X_test, y_train, y_val, y_test = prepare_data()

    # Add the grayscale channel dimension
    X_train = X_train.reshape(-1, 1, 28, 28)
    X_val = X_val.reshape(-1, 1, 28, 28)
    X_test = X_test.reshape(-1, 1, 28, 28)

    return X_train, X_val, X_test, y_train, y_val, y_test


if __name__ == '__main__':

    X_train, X_val, X_test, y_train, y_val, y_test = get_tabular_data()

    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Testing:", X_test.shape)

    # Inspect normalized pixel range
    print("Minimum:", X_train.min())
    print("Maximum:", X_train.max())

    # Inspect class distribution

    print(f'Class counts: {np.bincount(y_train)}')

    # Verify image representation

    images, *_ = get_image_data()

    print('Image shape:', images.shape)




