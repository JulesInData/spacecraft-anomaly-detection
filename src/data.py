"""Loading the NASA JPL SMAP / MSL telemetry and expert labels."""
import ast

import numpy as np
import pandas as pd

from config import LABELS_CSV, TEST_DIR, TRAIN_DIR


def load_labels() -> pd.DataFrame:
    """One row per channel. `seqs` = [[start, end], ...] inclusive, in test-file steps."""
    lab = pd.read_csv(LABELS_CSV)
    lab["seqs"] = lab.anomaly_sequences.apply(ast.literal_eval)
    lab["classes"] = lab["class"].str.strip("[]").str.split(",").apply(
        lambda xs: [x.strip() for x in xs])
    assert (lab.seqs.apply(len) == lab.classes.apply(len)).all()
    return lab.sort_values(["spacecraft", "chan_id"]).reset_index(drop=True)


def load_channel(chan_id: str):
    """Returns (train, test) float32 arrays of shape (T, n_inputs); column 0 = telemetry."""
    train = np.load(TRAIN_DIR / f"{chan_id}.npy").astype(np.float32)
    test = np.load(TEST_DIR / f"{chan_id}.npy").astype(np.float32)
    return train, test
