from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models" / "saved"

SECOM_DATA_URL = "https://archive.ics.uci.edu/static/public/179/secom.zip"

RANDOM_STATE = 42
TEST_SIZE = 0.2

MISSING_THRESHOLD = 0.4
VARIANCE_THRESHOLD = 0.01
CORRELATION_THRESHOLD = 0.95

N_FEATURES_TO_SELECT = 50

TARGET_COLUMN = "label"
PASS_LABEL = -1
FAIL_LABEL = 1

for d in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)
