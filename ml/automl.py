"""
automl.py — the Machine Learning engine.

Everything here is plain scikit-learn that a BS student can explain:
  * clean_data()          -> fix missing values, duplicates, encoding, scaling
  * eda_summary()         -> describe the dataset + save charts
  * train_classification()-> Logistic Regression vs Decision Tree vs Random Forest
  * train_regression()    -> Linear Regression vs Random Forest Regressor
  * train_clustering()    -> KMeans with silhouette score
  * small GridSearchCV    -> a little hyperparameter tuning for the best model

Each training function returns a dict with a comparison table, the best
model name, its metrics, and the path where the model was saved.
"""

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # save charts to files; no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score,
                             roc_auc_score, silhouette_score)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"


# ---------------------------------------------------------------- cleaning
def clean_data(df: pd.DataFrame, target: str = None):
    """
    Clean a dataset in simple, explainable steps:
      1. drop exact duplicate rows
      2. numeric columns: fill missing with the median
      3. text columns: fill missing with the most common value, then
         label-encode them so models can use them
      4. scale numeric feature columns (helps Logistic Regression / KMeans)

    Returns (clean_df, report_dict). The target column is NOT scaled.
    """
    df = df.copy()
    report = {"rows_before": len(df)}

    df = df.drop_duplicates()
    report["duplicates_removed"] = report["rows_before"] - len(df)
    report["missing_filled"] = int(df.isna().sum().sum())

    for col in df.columns:
        if col == target:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mode().iloc[0] if not df[col].mode().empty else "unknown")
            df[col] = LabelEncoder().fit_transform(df[col].astype(str))

    # Scale feature columns only (not the target).
    feature_cols = [c for c in df.columns if c != target
                    and pd.api.types.is_numeric_dtype(df[c])]
    if feature_cols:
        df[feature_cols] = StandardScaler().fit_transform(df[feature_cols])

    report["rows_after"] = len(df)
    report["columns"] = list(df.columns)
    return df, report


def guess_target(df: pd.DataFrame) -> str:
    """Guess the target column: last column, or one named like target/label."""
    for name in ("target", "label", "class", "y", "churn", "price"):
        if name in df.columns:
            return name
    return df.columns[-1]


def guess_task_type(df: pd.DataFrame, target: str) -> str:
    """Few unique values -> classification, many numeric -> regression."""
    if df[target].dtype == object or df[target].nunique() <= 10:
        return "classification"
    return "regression"


# --------------------------------------------------------------------- EDA
def eda_summary(df: pd.DataFrame, target: str = None) -> dict:
    """Basic EDA numbers + 2 charts saved into outputs/."""
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    summary = {
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": list(df.columns),
        "missing_values": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "numeric_columns": list(df.select_dtypes(include="number").columns),
        "text_columns": list(df.select_dtypes(exclude="number").columns),
    }
    if target and target in df.columns:
        summary["target"] = target
        summary["target_distribution"] = (
            df[target].value_counts(normalize=True).round(3).to_dict()
            if df[target].nunique() <= 10 else "numeric target"
        )

    charts = []
    numeric = df.select_dtypes(include="number")
    if not numeric.empty:
        # Chart 1: distribution of the first numeric column.
        col = numeric.columns[0]
        plt.figure(figsize=(6, 4))
        plt.hist(df[col].dropna(), bins=20, color="#0ea5e9", edgecolor="white")
        plt.title(f"Distribution of {col}")
        plt.xlabel(col); plt.ylabel("Count"); plt.tight_layout()
        path = OUTPUTS / "eda_distribution.png"
        plt.savefig(path, dpi=110); plt.close()
        charts.append(str(path))

        # Chart 2: correlation heatmap (simple imshow, no seaborn needed).
        if numeric.shape[1] >= 2:
            corr = numeric.corr(numeric_only=True)
            plt.figure(figsize=(6, 5))
            plt.imshow(corr, cmap="RdYlGn", vmin=-1, vmax=1)
            plt.colorbar(label="correlation")
            plt.xticks(range(len(corr)), corr.columns, rotation=45, ha="left", fontsize=8)
            plt.yticks(range(len(corr)), corr.columns, fontsize=8)
            plt.title("Feature correlation"); plt.tight_layout()
            path = OUTPUTS / "eda_correlation.png"
            plt.savefig(path, dpi=110); plt.close()
            charts.append(str(path))

    summary["charts"] = charts
    return summary


# ------------------------------------------------------------------ models
def _split(df, target):
    X = df.drop(columns=[target])
    y = df[target]
    # Encode a text target (e.g. "yes"/"no") into numbers.
    if y.dtype == object:
        y = LabelEncoder().fit_transform(y.astype(str))
    stratify = y if len(np.unique(y)) <= 10 and min(np.bincount(y)) >= 2 else None
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=stratify)


def train_classification(df: pd.DataFrame, target: str) -> dict:
    """Compare 3 classifiers, tune the best a little, save it with joblib."""
    X_train, X_test, y_train, y_test = _split(df, target)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    }
    rows, fitted = [], {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        row = {
            "model": name,
            "accuracy": round(accuracy_score(y_test, pred), 4),
            "precision": round(precision_score(y_test, pred, average="weighted", zero_division=0), 4),
            "recall": round(recall_score(y_test, pred, average="weighted", zero_division=0), 4),
            "f1": round(f1_score(y_test, pred, average="weighted", zero_division=0), 4),
        }
        # ROC-AUC only makes sense for binary problems.
        if len(np.unique(y_test)) == 2 and hasattr(model, "predict_proba"):
            row["roc_auc"] = round(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]), 4)
        rows.append(row)
        fitted[name] = model

    comparison = pd.DataFrame(rows).sort_values("f1", ascending=False)
    best_name = comparison.iloc[0]["model"]

    # Small, fast tuning for the winner (kept tiny so it runs in seconds).
    tuned_note = "no tuning (kept simple)"
    if best_name == "Random Forest":
        grid = GridSearchCV(
            RandomForestClassifier(random_state=42),
            {"n_estimators": [100, 200], "max_depth": [None, 8]},
            cv=3, scoring="f1_weighted")
        grid.fit(X_train, y_train)
        fitted[best_name] = grid.best_estimator_
        tuned_note = f"GridSearchCV best params: {grid.best_params_}"

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    model_path = OUTPUTS / "best_classification_model.joblib"
    joblib.dump(fitted[best_name], model_path)

    # Confusion matrix chart for the best model.
    cm = confusion_matrix(y_test, fitted[best_name].predict(X_test))
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar(); plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.title(f"Confusion matrix — {best_name}")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.tight_layout()
    cm_path = OUTPUTS / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=110); plt.close()

    return {
        "task": "classification", "target": target,
        "comparison": comparison.to_dict("records"),
        "best_model": best_name,
        "best_metrics": comparison.iloc[0].to_dict(),
        "tuning": tuned_note,
        "model_path": str(model_path),
        "charts": [str(cm_path)],
    }


def train_regression(df: pd.DataFrame, target: str) -> dict:
    """Compare Linear Regression vs Random Forest Regressor."""
    X_train, X_test, y_train, y_test = _split(df, target)
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=200, random_state=42),
    }
    rows, fitted = [], {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rows.append({
            "model": name,
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, pred))), 4),
            "mae": round(float(mean_absolute_error(y_test, pred)), 4),
            "r2": round(float(r2_score(y_test, pred)), 4),
        })
        fitted[name] = model

    comparison = pd.DataFrame(rows).sort_values("r2", ascending=False)
    best_name = comparison.iloc[0]["model"]
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    model_path = OUTPUTS / "best_regression_model.joblib"
    joblib.dump(fitted[best_name], model_path)

    # Actual vs predicted scatter for the best model.
    pred = fitted[best_name].predict(X_test)
    plt.figure(figsize=(6, 4))
    plt.scatter(y_test, pred, alpha=0.6, color="#0ea5e9")
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
    plt.xlabel("Actual"); plt.ylabel("Predicted")
    plt.title(f"Actual vs Predicted — {best_name}"); plt.tight_layout()
    chart = OUTPUTS / "actual_vs_predicted.png"
    plt.savefig(chart, dpi=110); plt.close()

    return {
        "task": "regression", "target": target,
        "comparison": comparison.to_dict("records"),
        "best_model": best_name,
        "best_metrics": comparison.iloc[0].to_dict(),
        "model_path": str(model_path),
        "charts": [str(chart)],
    }


def train_clustering(df: pd.DataFrame, n_clusters: int = 3) -> dict:
    """KMeans clustering on numeric columns + silhouette score."""
    numeric = df.select_dtypes(include="number").dropna()
    if numeric.shape[1] < 2:
        raise ValueError("Clustering needs at least 2 numeric columns.")
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(numeric)
    score = silhouette_score(numeric, labels) if len(set(labels)) > 1 else 0.0

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    model_path = OUTPUTS / "kmeans_model.joblib"
    joblib.dump(model, model_path)

    # Scatter of the first two numeric columns, coloured by cluster.
    plt.figure(figsize=(6, 4))
    plt.scatter(numeric.iloc[:, 0], numeric.iloc[:, 1], c=labels, cmap="viridis", alpha=0.7)
    plt.xlabel(numeric.columns[0]); plt.ylabel(numeric.columns[1])
    plt.title(f"KMeans clusters (k={n_clusters})"); plt.tight_layout()
    chart = OUTPUTS / "clusters.png"
    plt.savefig(chart, dpi=110); plt.close()

    sizes = pd.Series(labels).value_counts().sort_index().to_dict()
    return {
        "task": "clustering", "n_clusters": n_clusters,
        "silhouette_score": round(float(score), 4),
        "cluster_sizes": {int(k): int(v) for k, v in sizes.items()},
        "model_path": str(model_path),
        "charts": [str(chart)],
    }
