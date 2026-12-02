"""Event-level scoring as in Hundman et al.

A true anomaly is detected (TP) if any predicted sequence overlaps it.
A predicted sequence that overlaps no true anomaly is a false positive (FP).
A true anomaly with no overlapping prediction is a false negative (FN).
"""


def overlaps(a, b):
    return a[0] <= b[1] and b[0] <= a[1]


def score_channel(pred_seqs, true_seqs):
    hit = [any(overlaps(p, t) for p in pred_seqs) for t in true_seqs]
    fp = sum(not any(overlaps(p, t) for t in true_seqs) for p in pred_seqs)
    return {"tp": sum(hit), "fp": fp, "fn": len(true_seqs) - sum(hit), "hit": hit}


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f
