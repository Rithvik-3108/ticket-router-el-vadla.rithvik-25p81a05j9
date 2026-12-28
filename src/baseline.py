
import json
import time
from pathlib import Path

import mlflow
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.pipeline import make_pipeline

from src.tracking import setup_mlflow


def main():
    train = pd.read_csv("data/prepared/train.csv")
    test = pd.read_csv("data/prepared/test.csv")

    setup_mlflow()

    with mlflow.start_run(run_name="baseline-tfidf-logreg"):

        start = time.time()

        # Build the TF-IDF + Logistic Regression model
        clf = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2),
            LogisticRegression(max_iter=1000)
        )

        # Train the model
        clf.fit(train["text"], train["label"])

        # Make predictions
        predictions = clf.predict(test["text"])
        probabilities = clf.predict_proba(test["text"])

        # Calculate evaluation metrics
        metrics = {
            "accuracy": accuracy_score(test["label"], predictions),

            "macro_precision": precision_score(
                test["label"], predictions,
                average="macro", zero_division=0
            ),

            "macro_recall": recall_score(
                test["label"], predictions,
                average="macro", zero_division=0
            ),

            "macro_f1": f1_score(
                test["label"], predictions,
                average="macro", zero_division=0
            ),

            "weighted_precision": precision_score(
                test["label"], predictions,
                average="weighted", zero_division=0
            ),

            "weighted_recall": recall_score(
                test["label"], predictions,
                average="weighted", zero_division=0
            ),

            "roc_auc_macro": roc_auc_score(
                test["label"],
                probabilities,
                labels=clf.classes_,
                multi_class="ovr",
                average="macro"
            ),

            "train_seconds": time.time() - start
        }

        # Generate confusion matrix
        cm = confusion_matrix(
            test["label"],
            predictions,
            labels=clf.classes_
        )

        confusion_data = {
            "labels": clf.classes_.tolist(),
            "matrix": cm.tolist()
        }

        # Log parameters and metrics to MLflow
        mlflow.log_params({
            "model": "tfidf+logreg",
            "ngram_range": "1-2"
        })

        mlflow.log_metrics(metrics)

        # Save confusion matrix as an MLflow artifact
        mlflow.log_dict(
            confusion_data,
            "confusion_matrix.json"
        )

    # Save evaluation metrics locally
    Path("metrics").mkdir(exist_ok=True)

    with open("metrics/baseline.json", "w") as file:
        json.dump(metrics, file, indent=2)

    # Save confusion matrix locally
    with open("metrics/baseline_confusion_matrix.json", "w") as file:
        json.dump(confusion_data, file, indent=2)

    print("Baseline evaluation:")
    print(json.dumps(metrics, indent=2))

    print("\nConfusion Matrix:")
    print(pd.DataFrame(
        cm,
        index=clf.classes_,
        columns=clf.classes_
    ))


if __name__ == "__main__":
    main()
