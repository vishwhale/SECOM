"""Inference module for making predictions on new semiconductor sensor data."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import MODELS_DIR


class SECOMPredictor:
    """Load trained model and preprocessor for inference."""

    def __init__(self, model_path=None, preprocessor_path=None, metadata_path=None):
        model_path = model_path or MODELS_DIR / "best_model.joblib"
        preprocessor_path = preprocessor_path or MODELS_DIR / "preprocessor.joblib"
        metadata_path = metadata_path or MODELS_DIR / "training_metadata.json"

        self.model = joblib.load(model_path)
        self.preprocessor = joblib.load(preprocessor_path)

        if metadata_path and Path(metadata_path).exists():
            with open(metadata_path) as f:
                self.metadata = json.load(f)
        else:
            self.metadata = {}

    def predict(self, sensor_data: dict | pd.DataFrame) -> dict:
        """Predict pass/fail for a single sample or batch.

        Args:
            sensor_data: dict of sensor values or DataFrame with sensor columns.

        Returns:
            Dict with prediction, probability, and label.
        """
        if isinstance(sensor_data, dict):
            df = pd.DataFrame([sensor_data])
        else:
            df = sensor_data.copy()

        features = self.preprocessor.selected_features
        missing_cols = [col for col in features if col not in df.columns]
        if missing_cols:
            missing_df = pd.DataFrame(
                np.nan, index=df.index, columns=missing_cols,
            )
            df = pd.concat([df, missing_df], axis=1)

        clean = df[features].fillna(df[features].median())
        scaled = self.preprocessor.scaler.transform(clean)
        scaled_df = pd.DataFrame(scaled, columns=features)

        predictions = self.model.predict(scaled_df)
        probabilities = self.model.predict_proba(scaled_df)

        results = []
        for i in range(len(predictions)):
            pred = int(predictions[i])
            results.append({
                "prediction": pred,
                "label": "FAIL" if pred == 1 else "PASS",
                "confidence": float(max(probabilities[i])),
                "fail_probability": float(probabilities[i][1]),
                "pass_probability": float(probabilities[i][0]),
            })

        return results[0] if len(results) == 1 else results

    def get_model_info(self) -> dict:
        return {
            "best_model": self.metadata.get("best_model", "unknown"),
            "n_features": len(self.preprocessor.selected_features),
            "features": self.preprocessor.selected_features[:10],
            "results_summary": {
                name: {
                    "f1": r.get("f1"),
                    "roc_auc": r.get("roc_auc"),
                    "accuracy": r.get("accuracy"),
                }
                for name, r in self.metadata.get("results", {}).items()
            },
        }
