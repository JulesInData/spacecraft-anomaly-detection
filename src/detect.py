"""Unsupervised detection: error smoothing, nonparametric dynamic threshold, pruning.

Nothing in this file sees labels.
"""
import numpy as np
import pandas as pd

from config import EWMA_SPAN, PRUNE_P, Z_RANGE


def smooth_errors(y_true, y_pred, span=EWMA_SPAN):
    return pd.Series(np.abs(y_true - y_pred)).ewm(span=span).mean().to_numpy()


def flags_to_sequences(flags, offset=0):
    """Boolean array -> list of inclusive [start, end], shifted by `offset`."""
    idx = np.flatnonzero(flags)
    if len(idx) == 0:
        return []
    groups = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    return [[int(g[0]) + offset, int(g[-1]) + offset] for g in groups]


def dynamic_threshold(e, z_range=Z_RANGE):
    """Hundman et al. eq. (argmax over z): pick eps = mean + z*std that removes the most
    mean/std from the errors while flagging few points and few contiguous sequences.
    Returns None when no candidate flags anything."""
    zs = np.arange(*z_range)
    mu, sd = e.mean(), e.std()
    if sd == 0:
        return None
    best, best_score = None, -np.inf
    for z in zs:
        eps = mu + z * sd
        above = e > eps
        if not above.any():
            continue
        below = e[~above]
        n_seq = len(flags_to_sequences(above))
        score = ((mu - below.mean()) / mu + (sd - below.std()) / sd) / (above.sum() + n_seq ** 2)
        if score > best_score:
            best, best_score = eps, score
    return best


def prune(seqs, e, eps, p=PRUNE_P):
    """Paper's false-positive pruning. Sort sequence maxima descending, append the
    largest non-flagged error, and keep sequences up to the last step-down > p.
    `seqs` must be in the same index space as `e` (no offset)."""
    if not seqs:
        return []
    maxes = np.array([e[s:t + 1].max() for s, t in seqs])
    order = np.argsort(-maxes)
    below = e[e <= eps]
    floor = below.max() if len(below) else 0.0
    m = np.append(maxes[order], floor)
    drops = (m[:-1] - m[1:]) / m[:-1]
    big = np.flatnonzero(drops > p)
    if len(big) == 0:
        return []
    keep = order[: big[-1] + 1]
    return [seqs[i] for i in sorted(keep)]


def detect(y_true, y_pred, offset, do_prune=True):
    """Full pipeline -> predicted anomaly sequences in test-file steps."""
    e = smooth_errors(y_true, y_pred)
    eps = dynamic_threshold(e)
    if eps is None:
        return [], e, None
    seqs = flags_to_sequences(e > eps)
    if do_prune:
        seqs = prune(seqs, e, eps)
    return [[s + offset, t + offset] for s, t in seqs], e, eps


def zscore_detect(train_values, test_values, k):
    """Baseline: flag raw test values > k train-std from the train mean (train stats only)."""
    mu, sd = train_values.mean(), train_values.std()
    z = np.abs(test_values - mu) / max(sd, 1e-8)
    return flags_to_sequences(z > k, offset=0)
