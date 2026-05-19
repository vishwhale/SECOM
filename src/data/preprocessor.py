"""Data preprocessing pipeline for the SECOM dataset."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

from src.config import (
    MISSING_THRESHOLD,
    VARIANCE_THRESHOLD,
    CORRELATION_THRESHOLD,
    RANDOM_STATE,
    TEST_SIZE,
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    TARGET_COLUMN,
)


class SECOMPreprocessor:
    """End-to-end preprocessing for the SECOM semiconductor dataset."""

    def __init__(self):
        self.columns_to_drop: list[str] = []
        self.selected_features: list[str] = []
        self.scaler = StandardScaler()
        self._is_fitted = False

    def fit(self, df: pd.DataFrame) -> "SECOMPreprocessor":
        feature_df = df.drop(columns=[TARGET_COLUMN])

        drop_missing = feature_df.columns[
            feature_df.isnull().mean() > MISSING_THRESHOLD
        ].tolist()

        temp = feature_df.drop(columns=drop_missing).fillna(feature_df.drop(columns=drop_missing).median())
        drop_variance = temp.columns[temp.var() < VARIANCE_THRESHOLD].tolist()

        remaining = temp.drop(columns=drop_variance)
        corr_matrix = remaining.corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        drop_corr = [
            col for col in upper.columns
            if any(upper[col] > CORRELATION_THRESHOLD)
        ]

        self.columns_to_drop = list(set(drop_missing + drop_variance + drop_corr))
        self.selected_features = [
            c for c in feature_df.columns if c not in self.columns_to_drop
        ]

        clean = feature_df[self.selected_features].fillna(
            feature_df[self.selected_features].median()
        )
        self.scaler.fit(clean)
        self._is_fitted = True

        print(f"Preprocessing fit complete:")
        print(f"  Dropped {len(drop_missing)} cols (>{MISSING_THRESHOLD*100:.0f}% missing)")
        print(f"  Dropped {len(drop_variance)} cols (low variance)")
        print(f"  Dropped {len(drop_corr)} cols (high correlation)")
        print(f"  Retained {len(self.selected_features)} features")
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError("Preprocessor must be fit before transform")

        feature_df = df.drop(columns=[TARGET_COLUMN], errors="ignore")
        clean = feature_df[self.selected_features].fillna(
            feature_df[self.selected_features].median()
        )
        scaled = self.scaler.transform(clean)

        result = pd.DataFrame(scaled, columns=self.selected_features, index=df.index)
        if TARGET_COLUMN in df.columns:
            result[TARGET_COLUMN] = df[TARGET_COLUMN].values
        return result

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        self.fit(df)
        return self.transform(df)

    def save(self, path=None):
        path = path or MODELS_DIR / "preprocessor.joblib"
        joblib.dump(self, path)
        print(f"Preprocessor saved to {path}")

    @staticmethod
    def load(path=None) -> "SECOMPreprocessor":
        path = path or MODELS_DIR / "preprocessor.joblib"
        return joblib.load(path)


def run_preprocessing_pipeline() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Full preprocessing: load raw data, split, preprocess, and save."""
    from src.data.loader import load_raw_data

    df = load_raw_data()

    train_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE,
        stratify=df[TARGET_COLUMN],
    )

    preprocessor = SECOMPreprocessor()
    train_processed = preprocessor.fit_transform(train_df)
    test_processed = preprocessor.transform(test_df)

    train_processed.to_csv(PROCESSED_DATA_DIR / "train.csv", index=False)
    test_processed.to_csv(PROCESSED_DATA_DIR / "test.csv", index=False)
    preprocessor.save()

    print(f"\nSaved processed data to {PROCESSED_DATA_DIR}")
    print(f"  Train: {train_processed.shape}  |  Test: {test_processed.shape}")
    return train_processed, test_processed
