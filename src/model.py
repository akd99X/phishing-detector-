import json
import os

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from features import fit_transform, load_dataset, transform

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")


def get_model(name="logistic"):
    if name == "logistic":
        return LogisticRegression(max_iter=1000, class_weight="balanced")
    if name == "forest":
        return RandomForestClassifier(
            n_estimators=200, random_state=42, class_weight="balanced", n_jobs=-1
        )
    raise ValueError(f"Unknown model: {name}")


def evaluate(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "false_positive_rate": round(fp / (fp + tn), 4) if (fp + tn) else 0.0,
        "confusion_matrix": {
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)
        },
    }


def train(dataset_path, model_name="logistic", max_features=10000, test_size=0.2):
    texts, labels = load_dataset(dataset_path)
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        texts, labels, test_size=test_size, random_state=42, stratify=labels
    )
    X_train, vectorizer = fit_transform(X_train_text, max_features)
    X_test = transform(X_test_text, vectorizer)

    clf = get_model(model_name)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    metrics = evaluate(y_test, y_pred)

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(clf, os.path.join(MODEL_DIR, "classifier.joblib"))
    joblib.dump(vectorizer, os.path.join(MODEL_DIR, "vectorizer.joblib"))
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def load_model():
    clf = joblib.load(os.path.join(MODEL_DIR, "classifier.joblib"))
    vectorizer = joblib.load(os.path.join(MODEL_DIR, "vectorizer.joblib"))
    return clf, vectorizer


def predict(raw_text):
    clf, vectorizer = load_model()
    X = transform([raw_text], vectorizer)
    label = int(clf.predict(X)[0])
    proba = float(clf.predict_proba(X)[0][1])
    return label, proba


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/phishing_email.csv"
    name = sys.argv[2] if len(sys.argv) > 2 else "logistic"
    result = train(path, name)
    print(json.dumps(result, indent=2))