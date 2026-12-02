"""Unit tests for the parts where silent bugs change the numbers: offsets, scoring, pruning."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import config as C  # noqa: E402
from detect import detect, dynamic_threshold, flags_to_sequences, prune  # noqa: E402
from metrics import prf, score_channel  # noqa: E402
from model import windows  # noqa: E402


def test_flags_to_sequences_and_offset():
    f = np.array([0, 1, 1, 0, 0, 1, 0, 1, 1, 1], bool)
    assert flags_to_sequences(f) == [[1, 2], [5, 5], [7, 9]]
    assert flags_to_sequences(f, offset=250) == [[251, 252], [255, 255], [257, 259]]
    assert flags_to_sequences(np.zeros(5, bool)) == []


def test_window_alignment():
    x = np.arange(300 * 2, dtype=np.float32).reshape(300, 2)
    X, y = windows(x)
    assert X.shape == (300 - C.WINDOW, C.WINDOW, 2)
    # window 0 covers steps 0..W-1 and predicts step W
    assert X[0, 0, 0] == x[0, 0] and X[0, -1, 0] == x[C.WINDOW - 1, 0]
    assert y[0] == x[C.WINDOW, 0] and y[-1] == x[-1, 0]


def test_scoring_event_level():
    true = [[100, 200], [500, 510]]
    pred = [[150, 160], [190, 300], [700, 720]]   # two hits on event 1, one FP
    sc = score_channel(pred, true)
    assert (sc["tp"], sc["fp"], sc["fn"]) == (1, 1, 1)
    assert prf(1, 1, 1) == (0.5, 0.5, 0.5)


def test_threshold_finds_injected_spike():
    rng = np.random.default_rng(0)
    e = np.abs(rng.normal(0, 1, 5000)) * 0.1
    e[3000:3050] += 5
    eps = dynamic_threshold(e)
    seqs = flags_to_sequences(e > eps)
    assert len(seqs) == 1 and seqs[0][0] >= 3000 and seqs[0][1] <= 3049


def test_prune_drops_marginal_sequence():
    e = np.full(1000, 0.1)
    e[100:110] = 5.0     # strong
    e[500:505] = 1.02    # barely above eps; next-to-floor drop is small
    eps = 1.0
    e[700] = 0.95        # largest non-flagged error
    seqs = flags_to_sequences(e > eps)
    assert prune(seqs, e, eps) == [[100, 109]]


def test_detect_end_to_end_offset():
    rng = np.random.default_rng(1)
    y = rng.normal(0, 0.01, 3000)
    yhat = y.copy()
    yhat[2000:2050] += 1.0
    seqs, _, _ = detect(y, yhat, offset=C.WINDOW)
    assert any(s <= 2050 + C.WINDOW and t >= 2000 + C.WINDOW for s, t in seqs)
