"""Visualization utilities for model evaluation and data exploration."""

import io
import base64

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay


def fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return encoded


def plot_confusion_matrix(cm: list[list[int]], title: str = "Confusion Matrix") -> str:
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Pass", "Fail"], yticklabels=["Pass", "Fail"], ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    return fig_to_base64(fig)


def plot_model_comparison(results: dict) -> str:
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    models = list(results.keys())

    data = []
    for model in models:
        for metric in metrics:
            val = results[model].get(metric)
            if val is not None:
                data.append({"Model": model, "Metric": metric, "Score": val})

    df = pd.DataFrame(data)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=df, x="Metric", y="Score", hue="Model", ax=ax)
    ax.set_title("Model Comparison")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right")
    return fig_to_base64(fig)


def plot_class_distribution(labels: pd.Series) -> str:
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = labels.value_counts()
    colors = ["#2ecc71", "#e74c3c"]
    ax.bar(["Pass (-1)", "Fail (1)"], [counts.get(-1, 0), counts.get(1, 0)], color=colors)
    ax.set_title("Class Distribution")
    ax.set_ylabel("Count")
    for i, v in enumerate([counts.get(-1, 0), counts.get(1, 0)]):
        ax.text(i, v + 10, str(v), ha="center", fontweight="bold")
    return fig_to_base64(fig)


def plot_feature_importance(model, feature_names: list[str], top_n: int = 20) -> str:
    clf = model
    if hasattr(model, "named_steps"):
        clf = model.named_steps.get("clf", model)

    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        importances = np.abs(clf.coef_[0])
    else:
        return ""

    indices = np.argsort(importances)[-top_n:]
    fig, ax = plt.subplots(figsize=(8, max(6, top_n * 0.3)))
    ax.barh(
        [feature_names[i] for i in indices],
        importances[indices],
        color="#3498db",
    )
    ax.set_title(f"Top {top_n} Feature Importances")
    ax.set_xlabel("Importance")
    return fig_to_base64(fig)
