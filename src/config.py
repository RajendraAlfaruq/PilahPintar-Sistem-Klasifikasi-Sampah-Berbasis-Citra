from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "garbage_classification"
OUTPUT_DIR = ROOT_DIR / "outputs"

IMAGE_SIZE = (224, 224)
TARGET_PER_CLASS = 700
VAL_RATIO = 0.15
TEST_RATIO = 0.15
SEED = 42

MODEL_DIR = OUTPUT_DIR / "models"
REPORT_DIR = OUTPUT_DIR / "reports"

BATCH_SIZE = 32
CNN_EPOCHS = 40
HEAD_EPOCHS = 10
FINE_TUNE_EPOCHS = 15
FINE_TUNE_LAYERS = 30
