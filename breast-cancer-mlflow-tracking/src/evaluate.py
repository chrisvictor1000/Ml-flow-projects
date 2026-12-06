from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    f1_score,
    roc_auc_score
)




def evaluate_model(model, X_test, y_test):
    # generate class predictions
    y_pred = model.predict(X_test)

    # generate probabilities 
    y_prob = model.predict_proba(X_test)[:, 1]


    # Return metrics as a dictionary
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "sensitivity": recall_score(y_test, y_pred),
        "specificity": recall_score(y_test, y_pred, pos_label=0),
        "precision": precision_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }