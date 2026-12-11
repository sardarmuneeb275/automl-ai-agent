"""
deep_learning.py — simple Deep Learning that runs anywhere.

Design choice (important for interviews):
  * ANN  -> scikit-learn MLPClassifier. It IS a real neural network
            (input -> hidden layers -> output) but needs no GPU and
            no TensorFlow install, so it runs on any student laptop.
  * Text -> TF-IDF + Logistic Regression: the classic, explainable
            NLP baseline for sentiment / text classification.
  * CNN  -> optional TensorFlow code path. If TensorFlow is not
            installed we say so clearly instead of crashing.
            Install later with:  pip install tensorflow
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"


def train_ann(df: pd.DataFrame, target: str) -> dict:
    """Train a small Artificial Neural Network (MLP) for classification."""
    X = df.drop(columns=[target]).select_dtypes(include="number")
    y = df[target]
    if y.dtype == object:
        y = LabelEncoder().fit_transform(y.astype(str))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    # One hidden layer of 64 neurons: big enough to learn, small enough
    # to train in seconds on a laptop and easy to explain.
    model = MLPClassifier(hidden_layer_sizes=(64,), max_iter=500, random_state=42)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    model_path = OUTPUTS / "ann_model.joblib"
    joblib.dump(model, model_path)
    return {
        "task": "ann (MLP neural network)", "target": target,
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "f1": round(float(f1_score(y_test, pred, average="weighted", zero_division=0)), 4),
        "architecture": f"Input({X.shape[1]}) -> Hidden(64, relu) -> Output({len(set(y))})",
        "model_path": str(model_path),
    }


def train_text_classification(texts, labels) -> dict:
    """TF-IDF + Logistic Regression pipeline for text / sentiment tasks."""
    X_train, X_test, y_train, y_test = train_test_split(
        list(texts), list(labels), test_size=0.25, random_state=42)
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=3000, ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    model_path = OUTPUTS / "text_classifier.joblib"
    joblib.dump(pipeline, model_path)
    return {
        "task": "text classification (TF-IDF + Logistic Regression)",
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "f1": round(float(f1_score(y_test, pred, average="weighted", zero_division=0)), 4),
        "model_path": str(model_path),
    }


def cnn_status() -> str:
    """Check whether the optional TensorFlow CNN path is available."""
    try:
        import tensorflow as tf  # noqa: F401
        return f"TensorFlow {tf.__version__} is installed — CNN training is available."
    except ImportError:
        return ("TensorFlow is not installed, so CNN image training is skipped. "
                "The ANN and text models above still work. "
                "To enable CNN later: pip install tensorflow")
