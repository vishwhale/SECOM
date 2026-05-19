"""Tests for the model trainer."""

import numpy as np
import pandas as pd
import pytest

from src.models.trainer import evaluate_model, CLASSIFIERS


@pytest.fixture
def binary_data():
    """Create a simple binary classification dataset."""
    np.random.seed(42)
    n = 200
    X = pd.DataFrame({
        "f1": np.random.randn(n),
        "f2": np.random.randn(n),
        "f3": np.random.randn(n),
    })
    y = pd.Series(np.concatenate([np.zeros(180), np.ones(20)]))
    return X, y


def test_all_classifiers_can_fit(binary_data):
    X, y = binary_data
    for name, factory in CLASSIFIERS.items():
        model = factory()
        model.fit(X, y)
        preds = model.predict(X)
        assert len(preds) == len(y), f"{name} failed to predict"


def test_evaluate_model(binary_data):
    X, y = binary_data
    model = CLASSIFIERS["random_forest"]()
    model.fit(X, y)
    metrics = evaluate_model(model, X, y)

    assert "accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1" in metrics
    assert "mcc" in metrics
    assert "roc_auc" in metrics
    assert "confusion_matrix" in metrics
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["roc_auc"] <= 1
