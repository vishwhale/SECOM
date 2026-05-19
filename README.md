# SECOM - Semiconductor Manufacturing Defect Prediction

A machine learning system for predicting pass/fail outcomes in semiconductor manufacturing using sensor data from the [UCI SECOM dataset](https://archive.ics.uci.edu/dataset/179/secom). Includes a full ML pipeline, REST API, and interactive web dashboard.

## The Problem

Semiconductor manufacturing involves hundreds of sensor measurements at each stage. Identifying defective units early saves significant cost. The SECOM dataset contains **1,567 samples** with **590 sensor features** each, and the challenge is:

- **Extreme class imbalance**: only 6.7% of units fail (104/1,567)
- **High dimensionality**: 590 features with substantial noise
- **Missing data**: ~8% overall, some features >40% missing

## Project Structure

```
SECOM/
├── src/
│   ├── data/
│   │   ├── loader.py          # Dataset download and loading
│   │   └── preprocessor.py    # Cleaning, feature selection, scaling
│   ├── models/
│   │   ├── trainer.py         # Multi-model training with SMOTE
│   │   └── predictor.py       # Inference engine
│   ├── api/
│   │   └── app.py             # FastAPI web service
│   ├── utils/
│   │   └── visualization.py   # Plotting utilities
│   └── config.py              # Central configuration
├── static/                    # Frontend CSS and JS
├── templates/                 # Jinja2 HTML templates
├── tests/                     # Unit tests
├── notebooks/                 # Jupyter notebooks
├── train.py                   # Training CLI
├── serve.py                   # Server CLI
└── requirements.txt
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train Models

This downloads the dataset, preprocesses it, and trains all models:

```bash
python train.py
```

Train a specific model only:

```bash
python train.py --model xgboost
```

Skip preprocessing (reuse existing processed data):

```bash
python train.py --skip-preprocessing
```

### 3. Launch the Web Service

```bash
python serve.py
```

Then open [http://localhost:8000](http://localhost:8000) in your browser.

## ML Pipeline

### Preprocessing

1. **Drop high-missing features**: columns with >40% NaN values
2. **Drop low-variance features**: near-constant columns (variance < 0.01)
3. **Drop highly correlated features**: correlation > 0.95
4. **Impute** remaining missing values with column medians
5. **Scale** features with StandardScaler

### Models

All models use **SMOTE** (Synthetic Minority Oversampling) to handle the 14:1 class imbalance:

| Model | Description |
|-------|-------------|
| Logistic Regression | Baseline linear model with balanced class weights |
| Random Forest | Ensemble of 200 decision trees |
| Gradient Boosting | Sequential ensemble with learning rate 0.05 |
| XGBoost | Gradient boosting with scale_pos_weight=14 |

The best model is selected by **F1 score** on the held-out test set.

### Evaluation Metrics

- Accuracy, Precision, Recall, F1 Score
- Matthews Correlation Coefficient (MCC)
- ROC AUC
- Confusion Matrix

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Web dashboard |
| `GET` | `/api/health` | Health check |
| `GET` | `/api/model-info` | Model metadata and metrics |
| `POST` | `/api/predict` | Single-sample prediction |
| `POST` | `/api/predict/batch` | Batch prediction |
| `GET` | `/api/sample-data` | Random test sample for demos |
| `GET` | `/api/training-results` | Full training results |
| `GET` | `/docs` | Interactive API documentation (Swagger) |

### Prediction Request

```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"sensors": {"sensor_0": 3024.0, "sensor_1": 2538.5}}'
```

### Response

```json
{
  "prediction": 0,
  "label": "PASS",
  "confidence": 0.87,
  "fail_probability": 0.13,
  "pass_probability": 0.87
}
```

## Testing

```bash
pytest tests/ -v
```

## Configuration

All tunable parameters are in `src/config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `MISSING_THRESHOLD` | 0.4 | Drop features with >40% missing |
| `VARIANCE_THRESHOLD` | 0.01 | Drop near-constant features |
| `CORRELATION_THRESHOLD` | 0.95 | Drop highly correlated features |
| `TEST_SIZE` | 0.2 | 80/20 train-test split |
| `N_FEATURES_TO_SELECT` | 50 | Feature selection target |

## Tech Stack

- **ML**: scikit-learn, XGBoost, LightGBM, imbalanced-learn
- **API**: FastAPI, Uvicorn
- **Frontend**: Vanilla JS, CSS (dark/light theme)
- **Data**: pandas, NumPy
- **Visualization**: matplotlib, seaborn

## License

MIT
