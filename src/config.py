"""All hyperparameters, fixed up front.

None of these values were tuned on the labeled test anomalies. They come from
Hundman et al., "Detecting Spacecraft Anomalies Using LSTMs and Nonparametric
Dynamic Thresholding" (KDD 2018) and its reference implementation (telemanom),
or from the project guide. Changing them after looking at test results would
be test-set tuning; if you do, report it.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
TRAIN_DIR = DATA_DIR / "data" / "data" / "train"
TEST_DIR = DATA_DIR / "data" / "data" / "test"
LABELS_CSV = DATA_DIR / "labeled_anomalies.csv"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

# --- model (paper settings) ---
WINDOW = 250          # input history length l_s
HIDDEN = 80           # units per LSTM layer
LAYERS = 2
DROPOUT = 0.3
BATCH_SIZE = 64
LR = 1e-3
MAX_EPOCHS = 35
PATIENCE = 10
MIN_DELTA = 3e-4
VAL_FRAC = 0.2        # last 20% of the *training* file, chronological

# --- detection (unsupervised, no labels used) ---
EWMA_SPAN = 30                         # error smoothing (guide value)
Z_RANGE = (2.5, 10.0, 0.5)             # candidate thresholds: mean + z * std
PRUNE_P = 0.13                         # minimum % drop between sequence maxima

# --- baseline ---
ZSCORE_K = 3.0

SEEDS = [0, 1, 2]
