
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from sentiment.online_learning.preprocess import vect
from sentiment.online_learning.data import get_minibatch


def evaluate(clf, doc_stream):

    X_test, y_test = get_minibatch(doc_stream, size=5000)

    X_test = vect.transform(X_test)

    # Predictions
    y_pred = clf.predict(X_test)

    # Confidence scores for ROC-AUC
    y_scores = clf.decision_function(X_test)

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision (Macro)": precision_score(
            y_test, y_pred, average="macro", zero_division=0
        ),
        "Recall (Macro)": recall_score(
            y_test, y_pred, average="macro", zero_division=0
        ),
        "F1 (Macro)": f1_score(
            y_test, y_pred, average="macro", zero_division=0
        ),
        "F1 (Weighted)": f1_score(
            y_test, y_pred, average="weighted", zero_division=0
        ),
        "Balanced Accuracy": balanced_accuracy_score(
            y_test, y_pred
        ),
        "ROC-AUC": roc_auc_score(
            (y_test == clf.classes_[1]).astype(int),
            y_scores
        )
    }

    print("\n========== EVALUATION RESULTS ==========")

    for metric, value in metrics.items():
        print(f"{metric:<22}: {value:.4f}")

    print("\n========== CLASSIFICATION REPORT ==========")
    print(classification_report(
        y_test, y_pred, zero_division=0
    ))

    print("\n========== CONFUSION MATRIX ==========")
    print(confusion_matrix(y_test, y_pred))

    return metrics
