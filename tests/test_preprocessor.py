"""Tests for the SECOM data preprocessor."""

import numpy as np
import pandas as pd
import pytest

from src.data.preprocessor import SECOMPreprocessor


@pytest.fixture
def sample_data():
    """Create a small synthetic dataset mimicking SECOM structure."""
    np.random.seed(42)
    n = 100
    data = {
        "sensor_0": np.random.randn(n) * 100 + 3000,
        "sensor_1": np.random.randn(n) * 50 + 2500,
        "sensor_2": np.random.randn(n) * 10,
        "sensor_3": np.ones(n) * 5.0,  # constant - should be dropped
        "sensor_4": np.random.randn(n),
        "label": np.concatenate([np.full(93, -1), np.full(7, 1)]),
    }
    # Add many NaNs to sensor_2
    nan_idx = np.random.choice(n, size=50, replace=False)
    data["sensor_2"][nan_idx] = np.nan
    return pd.DataFrame(data)


def test_preprocessor_fit(sample_data):
    pp = SECOMPreprocessor()
    pp.fit(sample_data)
    assert pp._is_fitted
    assert len(pp.selected_features) > 0
    assert "label" not in pp.selected_features


def test_preprocessor_transform(sample_data):
    pp = SECOMPreprocessor()
    result = pp.fit_transform(sample_data)
    assert "label" in result.columns
    assert not result.drop(columns=["label"]).isnull().any().any()


def test_preprocessor_drops_constant_columns(sample_data):
    pp = SECOMPreprocessor()
    pp.fit(sample_data)
    assert "sensor_3" not in pp.selected_features


def test_preprocessor_drops_high_missing(sample_data):
    pp = SECOMPreprocessor()
    pp.fit(sample_data)
    assert "sensor_2" not in pp.selected_features


def test_preprocessor_save_load(sample_data, tmp_path):
    pp = SECOMPreprocessor()
    pp.fit_transform(sample_data)

    save_path = tmp_path / "test_pp.joblib"
    pp.save(save_path)

    loaded = SECOMPreprocessor.load(save_path)
    assert loaded._is_fitted
    assert loaded.selected_features == pp.selected_features
