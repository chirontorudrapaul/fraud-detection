from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report

def evaluate_model(y_test, preds, probs):
    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "f1": f1_score(y_test, preds),
        "roc_auc": roc_auc_score(y_test, probs)
    }

    report = classification_report(y_test, preds)
    return metrics, report