import matplotlib.pyplot as plt 

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score, 
    ConfusionMatrixDisplay
)

from data import CLASS_NAMES



def evaluate_model(y_true, y_pred):

    # calculate framework-independent metrics

    return {
        'accuracy': accuracy_score(y_true, y_pred),
        
        "precision_macro": precision_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),

        "recall_macro": recall_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),

        "f1_macro": f1_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        )
    }



def create_confusion_matrix(y_true, y_pred):

    # create a figure 
    fig, ax = plt.subplots(figsize=(10,8))

    # Generate the confusion matrix
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=list(range(10)),
        display_labels=CLASS_NAMES,
        xticks_rotation=45,
        cmap="Blues",
        ax=ax
    )

    plt.tight_layout()

    return fig 


