"""Model training with multiple classifiers and class imbalance handling."""

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

from src.config import MODELS_DIR, RANDOM_STATE, TARGET_COLUMN


CLASSIFIERS = {
    "logistic_regression": lambda: ImbPipeline([
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("clf", LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        )),
    ]),
    "random_forest": lambda: ImbPipeline([
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("clf", RandomForestClassifier(
            n_estimators=200, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1,
        )),
    ]),
    "gradient_boosting": lambda: ImbPipeline([
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("clf", GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05,
            max_depth=4, random_state=RANDOM_STATE,
        )),
    ]),
    "xgboost": lambda: ImbPipeline([
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("clf", XGBClassifier(
            n_estimators=200, learning_rate=0.05,
            max_depth=4, scale_pos_weight=14,
            random_state=RANDOM_STATE, eval_metric="logloss",
            use_label_encoder=False,
        )),
    ]),
}


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Compute a full set of classification metrics."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_test, y_pred)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
    }
    if y_proba is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_test, y_proba))

    return metrics


def train_single_model(
    name: str, X_train: pd.DataFrame, y_train: pd.Series,
    X_test: pd.DataFrame, y_test: pd.Series,
) -> tuple:
    """Train one model and return (model, metrics, duration)."""
    print(f"\n{'='*60}")
    print(f"Training: {name}")
    print(f"{'='*60}")

    model = CLASSIFIERS[name]()
    start = time.time()
    model.fit(X_train, y_train)
    duration = time.time() - start

    metrics = evaluate_model(model, X_test, y_test)
    metrics["training_time_seconds"] = round(duration, 2)

    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1 Score:  {metrics['f1']:.4f}")
    print(f"  MCC:       {metrics['mcc']:.4f}")
    if "roc_auc" in metrics:
        print(f"  ROC AUC:   {metrics['roc_auc']:.4f}")
    print(f"  Time:      {duration:.2f}s")

    return model, metrics, duration


def cross_validate_model(
    name: str, X: pd.DataFrame, y: pd.Series, cv: int = 5,
) -> dict:
    """Run stratified k-fold cross-validation."""
    model = CLASSIFIERS[name]()
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X, y, cv=skf, scoring="f1", n_jobs=-1)
    return {
        "mean_f1": float(scores.mean()),
        "std_f1": float(scores.std()),
        "fold_scores": scores.tolist(),
    }


def train_all_models(
    train_df: pd.DataFrame, test_df: pd.DataFrame,
) -> dict:
    """Train all classifiers, evaluate, and save the best one."""
    X_train = train_df.drop(columns=[TARGET_COLUMN])
    y_train = train_df[TARGET_COLUMN]
    X_test = test_df.drop(columns=[TARGET_COLUMN])
    y_test = test_df[TARGET_COLUMN]

    # Map labels: -1 -> 0, 1 -> 1 for models that expect 0/1
    y_train = y_train.map({-1: 0, 1: 1})
    y_test = y_test.map({-1: 0, 1: 1})

    results = {}
    best_model = None
    best_name = None
    best_f1 = -1

    for name in CLASSIFIERS:
        model, metrics, _ = train_single_model(name, X_train, y_train, X_test, y_test)
        results[name] = metrics

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_model = model
            best_name = name

    print(f"\n{'='*60}")
    print(f"Best model: {best_name} (F1={best_f1:.4f})")
    print(f"{'='*60}")

    model_path = MODELS_DIR / "best_model.joblib"
    joblib.dump(best_model, model_path)
    print(f"Best model saved to {model_path}")

    meta = {
        "best_model": best_name,
        "features": X_train.columns.tolist(),
        "results": {k: {kk: vv for kk, vv in v.items() if kk != "classification_report"} for k, v in results.items()},
    }
    meta_path = MODELS_DIR / "training_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    return results
