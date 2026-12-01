"""Train and evaluate a TF-IDF + Logistic Regression review classifier."""

import html
import json
import re
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "Reviews.csv"
ARTIFACTS = ROOT / "artifacts"
RANDOM_STATE = 42


def clean_text(text: str) -> str:
    """Normalize a review while retaining words useful for sentiment."""
    text = html.unescape(str(text)).lower()
    text = re.sub(r"<[^>]+>", " ", text)  # remove HTML tags
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)  # remove URLs
    text = re.sub(r"[^a-z\s]", " ", text)  # keep alphabetic words
    return re.sub(r"\s+", " ", text).strip()


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    print(f"Loading {DATA_PATH.relative_to(ROOT)} ...")
    reviews = pd.read_csv(DATA_PATH, usecols=["Score", "Text"])
    reviews = reviews.dropna(subset=["Score", "Text"])
    # Keep 3-star reviews as their own class instead of teaching the model that
    # every review must be either positive or negative. This fits ambiguous
    # feedback such as "somewhat ok" much better.
    reviews["Sentiment"] = reviews["Score"].map(
        {1: "Negative", 2: "Negative", 3: "Neutral", 4: "Positive", 5: "Positive"}
    )
    reviews = reviews.dropna(subset=["Sentiment"]).copy()
    reviews["Text"] = reviews["Text"].map(clean_text)
    reviews = reviews[reviews["Text"].str.len() > 0]

    print(f"Usable labeled reviews: {len(reviews):,}")
    print("Class counts:")
    print(reviews["Sentiment"].value_counts().to_string())

    X_train, X_test, y_train, y_test = train_test_split(
        reviews["Text"],
        reviews["Sentiment"],
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=reviews["Sentiment"],
    )

    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(
                max_features=150_000,
                ngram_range=(1, 2),
                min_df=2,
                sublinear_tf=True,
                strip_accents="unicode",
            )),
            ("classifier", LogisticRegression(
                max_iter=1000,
                solver="lbfgs",
                class_weight="balanced",
                random_state=RANDOM_STATE,
            )),
        ]
    )
    print("Training TF-IDF + Logistic Regression ...")
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    labels = ["Negative", "Neutral", "Positive"]
    metrics = {
        "dataset_rows_used": int(len(reviews)),
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_weighted": float(precision_score(y_test, predictions, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_test, predictions, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
        "class_report": classification_report(y_test, predictions, labels=labels, output_dict=True, zero_division=0),
        "confusion_matrix_labels": labels,
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=labels).tolist(),
    }

    ARTIFACTS.mkdir(exist_ok=True)
    joblib.dump(model, ARTIFACTS / "sentiment_model.joblib")
    with (ARTIFACTS / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    matrix = confusion_matrix(y_test, predictions, labels=labels)
    plt.figure(figsize=(6, 5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted sentiment")
    plt.ylabel("Actual sentiment")
    plt.tight_layout()
    plt.savefig(ARTIFACTS / "confusion_matrix.png", dpi=150)
    plt.close()

    print("\nEvaluation (weighted averages):")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision_weighted']:.4f}")
    print(f"Recall:    {metrics['recall_weighted']:.4f}")
    print(f"F1-score:  {metrics['f1_weighted']:.4f}")
    print("Confusion matrix (rows=actual, columns=predicted; Negative, Positive):")
    print(matrix)
    print(f"\nSaved model, metrics, and chart in {ARTIFACTS.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
