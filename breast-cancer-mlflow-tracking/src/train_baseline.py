from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from data import split_data
from evaluate import evaluate_model


# Load training and testing datasets
X_train, X_test, y_train, y_test = split_data()

# Define preprocessing and model in one pipeline
model = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(C=1.0, max_iter=1000, random_state=42))
])

# Train the pipeline
model.fit(X_train, y_train)

# Evaluate model performance
metrics = evaluate_model(model, X_test, y_test)

# Display each evaluation metric
for name, value in metrics.items():
    print(f"{name}: {value:.4f}")