"""Where everything lives. Big files stay outside the project so OneDrive doesn't sync them."""
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
DATA_HOME = Path(os.environ.get("ESSA_OCR_HOME", Path.home() / "essa-ocr"))

DATASETS = DATA_HOME / "datasets"      # the original downloads, one folder per dataset
CACHE = DATA_HOME / "cache"            # the same data, prepared for training
STATUS_FILE = DATA_HOME / "training_status.json"
CHECKPOINT = DATA_HOME / "checkpoint.pt"

MODEL_FILE = PROJECT / "models" / "current.pt"
PREVIOUS_MODEL_FILE = PROJECT / "models" / "previous.pt"
MY_DATA = PROJECT / "my_data"

HEIGHT = 64        # every text line is scaled to this height
MAX_WIDTH = 1600   # longest training line, in pixels at that height
