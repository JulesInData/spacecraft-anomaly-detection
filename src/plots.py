"""Figures for the README. Channels are chosen by a fixed rule from the results
(not hand-picked for looks): one LSTM hit the z-score baseline missed, one LSTM miss.

Usage: python src/plots.py [--seed 0]
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config as C  # noqa: E402
from data import load_channel, load_labels  # noqa: E402
from detect import dynamic_threshold, smooth_errors  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, RED = "#257de0", "#f47230", "#ec4647"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 150, "savefig.bbox": "tight",
})


def shade(ax, seqs, label="labeled anomaly (expert)"):
    for i, (s, e) in enumerate(seqs):
        ax.axvspan(s, e, color=RED, alpha=0.13, lw=0, label=label if i == 0 else None)


def detection_figure(chan, true_seqs, pred_seqs, seed, title, path):
    d = np.load(C.RESULTS_DIR / "preds" / f"seed{seed}" / f"{chan}.npz")
    y, yhat = d["y_true"], d["y_pred"]
    t = np.arange(len(y)) + C.WINDOW
    e = smooth_errors(y, yhat)
    eps = dynamic_threshold(e)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 5.2), sharex=True,
                                 gridspec_kw={"height_ratios": [1.4, 1]})
    shade(a1, true_seqs)
    a1.plot(t, y, color=INK2, lw=1.0, label="telemetry")
    a1.plot(t, yhat, color=BLUE, lw=1.0, label="LSTM prediction")
    a1.set_ylabel("scaled value")
    a1.legend(loc="upper left", ncol=3)
    shade(a2, true_seqs)
    a2.plot(t, e, color=ORANGE, lw=1.4, label="smoothed |error|")
    if eps is not None:
        a2.axhline(eps, color=INK, lw=1.0, ls="--", label=f"dynamic threshold ({eps:.3f})")
    for i, (s, en) in enumerate(pred_seqs):
        a2.axvspan(s, en, ymin=0.94, ymax=1.0, color=BLUE, lw=0,
                   label="flagged by model" if i == 0 else None)
    a2.set_ylabel("error")
    a2.set_xlabel("test time step")
    a2.legend(loc="upper left", ncol=3)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    fig.savefig(path)
    plt.close(fig)


def overview_figure(lab, path):
    """One point and one contextual anomaly (first channel of each class, sorted by id)."""
    pick = []
    for cls in ["point", "contextual"]:
        r = lab[lab.classes.apply(lambda c: c == [cls])].sort_values("chan_id").iloc[0]
        pick.append((cls, r))
    fig, axes = plt.subplots(2, 1, figsize=(11, 5), constrained_layout=True)
    for ax, (cls, r) in zip(axes, pick):
        tr, te = load_channel(r.chan_id)
        ax.plot(np.arange(len(tr)), tr[:, 0], color=INK2, lw=0.9, label="train (normal)")
        ax.plot(np.arange(len(te)) + len(tr), te[:, 0], color=BLUE, lw=0.9, label="test")
        shade(ax, [[s + len(tr), e + len(tr)] for s, e in r.seqs])
        ax.set_title(f"{r.chan_id} ({r.spacecraft}): {cls} anomaly", loc="left", fontsize=10.5)
        ax.legend(loc="upper left", ncol=3)
    axes[-1].set_xlabel("time step (train then test)")
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    s = ap.parse_args().seed
    C.FIG_DIR.mkdir(exist_ok=True)
    lab = load_labels()
    overview_figure(lab, C.FIG_DIR / "anomaly_types.png")

    ev = pd.read_csv(C.RESULTS_DIR / "events.csv")
    preds = json.load(open(C.RESULTS_DIR / "predicted_sequences.json"))
    lstm = ev[ev.method == f"lstm@{s}"].set_index(["chan_id", "start"])
    zs = ev[ev.method == "zscore"].set_index(["chan_id", "start"])
    both = lstm[["hit", "cls", "spacecraft"]].join(zs[["hit"]], rsuffix="_z").reset_index()
    single = lab.drop_duplicates("chan_id", keep=False).set_index("chan_id")   # skip duplicated P-2
    both = both[both.chan_id.isin(single.index)].sort_values(["chan_id", "start"])

    chosen = {
        "lstm_catch": both[both.hit & ~both.hit_z & (both.cls == "contextual")],
        "lstm_miss": both[~both.hit],
    }
    for name, df in chosen.items():
        if df.empty:
            continue
        r = df.iloc[0]
        verdict = "caught by LSTM, missed by z-score" if name == "lstm_catch" else "missed by LSTM"
        detection_figure(r.chan_id, single.loc[r.chan_id].seqs, preds[r.chan_id][f"lstm@{s}"], s,
                         f"{r.chan_id} ({r.spacecraft}), {r.cls} anomaly: {verdict}",
                         C.FIG_DIR / f"{name}.png")
        print(name, r.chan_id)


if __name__ == "__main__":
    main()
