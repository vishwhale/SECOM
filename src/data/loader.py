"""Download and load the SECOM dataset from the UCI ML Repository."""

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from src.config import RAW_DATA_DIR, SECOM_DATA_URL


def download_dataset(force: bool = False) -> Path:
    """Download the SECOM zip file and extract it."""
    data_file = RAW_DATA_DIR / "secom.data"
    labels_file = RAW_DATA_DIR / "secom_labels.data"

    if data_file.exists() and labels_file.exists() and not force:
        return RAW_DATA_DIR

    print(f"Downloading SECOM dataset from {SECOM_DATA_URL}...")
    response = requests.get(SECOM_DATA_URL, timeout=60)
    response.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        zf.extractall(RAW_DATA_DIR)

    print(f"Dataset extracted to {RAW_DATA_DIR}")
    return RAW_DATA_DIR


def load_raw_data() -> pd.DataFrame:
    """Load raw SECOM data and labels into a single DataFrame."""
    download_dataset()

    data_file = RAW_DATA_DIR / "secom.data"
    labels_file = RAW_DATA_DIR / "secom_labels.data"

    features = pd.read_csv(data_file, sep=r"\s+", header=None, na_values="NaN")
    feature_cols = [f"sensor_{i}" for i in range(features.shape[1])]
    features.columns = feature_cols

    labels_df = pd.read_csv(labels_file, sep=r"\s+", header=None)
    labels = labels_df.iloc[:, 0]

    df = features.copy()
    df["label"] = labels.values

    print(f"Loaded {len(df)} samples with {len(feature_cols)} features")
    print(f"  Pass: {(df['label'] == -1).sum()} | Fail: {(df['label'] == 1).sum()}")
    return df


def load_processed_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the processed train and test splits."""
    from src.config import PROCESSED_DATA_DIR

    train = pd.read_csv(PROCESSED_DATA_DIR / "train.csv")
    test = pd.read_csv(PROCESSED_DATA_DIR / "test.csv")
    return train, test
