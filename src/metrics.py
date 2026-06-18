import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from src import config


def compute_weighted_metrics(y_true, y_pred):
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )
    return {
        "accuracy": accuracy,
        "precision_weighted": precision,
        "recall_weighted": recall,
        "f1_weighted": f1,
    }


def save_metrics(model_name, metrics, filename):
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    row = {"model": model_name, **metrics}
    pd.DataFrame([row]).to_csv(config.REPORT_DIR / filename, index=False)
    return row


def save_model_comparison(rows, filename="model_comparison.csv"):
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    comparison = pd.DataFrame(rows)
    comparison = comparison[
        ["model", "accuracy", "precision_weighted", "recall_weighted", "f1_weighted"]
    ]
    comparison.to_csv(config.REPORT_DIR / filename, index=False)
    return comparison
