"""Event-level evaluation of every method on all 82 channels.

Methods (all decided before looking at results):
  zscore          raw |x - mu_train| > 3 sd_train on telemetry, no smoothing   (guide baseline)
  persistence     predict x[t] = x[t-1], then the SAME smoothing + dynamic threshold + pruning
  lstm_noprune    LSTM errors + dynamic threshold, no pruning                  (ablation)
  lstm            LSTM errors + dynamic threshold + pruning                    (main model)

Labels are only read here, after all detections are fixed.
Writes results/per_channel.csv, results/summary.csv, results/summary.md
"""
import json

import numpy as np
import pandas as pd

import config as C
from data import load_channel, load_labels
from detect import detect, zscore_detect
from metrics import prf, score_channel


def run_methods(chan, seeds):
    train, test = load_channel(chan)
    out = {"zscore": zscore_detect(train[:, 0], test[:, 0], C.ZSCORE_K)}
    # persistence: prediction for step t is x[t-1]; same offset as the LSTM for comparability
    y = test[:, 0]
    out["persistence"], _, _ = detect(y[C.WINDOW:], y[C.WINDOW - 1:-1], offset=C.WINDOW)
    for s in seeds:
        f = C.RESULTS_DIR / "preds" / f"seed{s}" / f"{chan}.npz"
        if not f.exists():
            continue
        d = np.load(f)
        out[f"lstm@{s}"], _, _ = detect(d["y_true"], d["y_pred"], C.WINDOW, do_prune=True)
        out[f"lstm_noprune@{s}"], _, _ = detect(d["y_true"], d["y_pred"], C.WINDOW, do_prune=False)
    return out


def main():
    lab = load_labels()
    seeds = [s for s in C.SEEDS if (C.RESULTS_DIR / "preds" / f"seed{s}").exists()]
    rows, events, preds_dump = [], [], {}
    for r in lab.itertuples():
        res = run_methods(r.chan_id, seeds)
        preds_dump[r.chan_id] = res
        for method, pred in res.items():
            sc = score_channel(pred, r.seqs)
            rows.append(dict(chan_id=r.chan_id, spacecraft=r.spacecraft, method=method,
                             tp=sc["tp"], fp=sc["fp"], fn=sc["fn"], n_pred=len(pred)))
            for (s, e), cls, hit in zip(r.seqs, r.classes, sc["hit"]):
                events.append(dict(chan_id=r.chan_id, spacecraft=r.spacecraft, method=method,
                                   start=s, end=e, cls=cls, hit=hit,
                                   before_window=e < C.WINDOW))
    per = pd.DataFrame(rows)
    ev = pd.DataFrame(events)
    C.RESULTS_DIR.mkdir(exist_ok=True)
    per.to_csv(C.RESULTS_DIR / "per_channel.csv", index=False)
    ev.to_csv(C.RESULTS_DIR / "events.csv", index=False)
    with open(C.RESULTS_DIR / "predicted_sequences.json", "w") as f:
        json.dump(preds_dump, f)

    def agg(df, group):
        g = df.groupby(group)[["tp", "fp", "fn"]].sum().reset_index()
        g[["precision", "recall", "f1"]] = g.apply(
            lambda x: pd.Series(prf(x.tp, x.fp, x.fn)), axis=1)
        return g

    per["base"] = per.method.str.split("@").str[0]
    per["seed"] = per.method.str.split("@").str[1]
    ev["base"] = ev.method.str.split("@").str[0]

    tot = agg(per.assign(spacecraft="ALL"), ["base", "seed", "spacecraft"])
    by_sc = agg(per, ["base", "seed", "spacecraft"])
    allsc = pd.concat([tot, by_sc])
    # recall by anomaly class
    cls = ev.groupby(["method", "cls"]).hit.mean().unstack().add_prefix("recall_")
    allsc["method"] = allsc.base + allsc.seed.fillna("").map(lambda s: f"@{s}" if s else "")
    allsc = allsc.merge(cls, left_on="method", right_index=True, how="left")
    allsc.to_csv(C.RESULTS_DIR / "seed_level.csv", index=False)

    # mean ± std across seeds for stochastic methods
    num = ["tp", "fp", "fn", "precision", "recall", "f1"]
    summ = allsc.groupby(["base", "spacecraft"])[num].agg(["mean", "std", "count"])
    summ.to_csv(C.RESULTS_DIR / "summary.csv")
    lines = ["| method | spacecraft | precision | recall | F1 | TP | FP | FN | seeds |",
             "|---|---|---|---|---|---|---|---|---|"]
    order = ["zscore", "persistence", "lstm_noprune", "lstm"]
    for m in order:
        for sc in ["ALL", "SMAP", "MSL"]:
            if (m, sc) not in summ.index:
                continue
            x = summ.loc[(m, sc)]
            n = int(x[("tp", "count")])

            def fmt(k, pct=True):
                mu, sd = x[(k, "mean")], x[(k, "std")]
                s = f"{100 * mu:.1f}%" if pct else f"{mu:.1f}"
                if n > 1:
                    s += f" ± {100 * sd:.1f}" if pct else f" ± {sd:.1f}"
                return s
            lines.append(f"| {m} | {sc} | {fmt('precision')} | {fmt('recall')} | {fmt('f1')} | "
                         f"{fmt('tp', False)} | {fmt('fp', False)} | {fmt('fn', False)} | {n} |")
    cls_tab = ev.assign(seed=ev.method.str.split("@").str[1]).groupby(
        ["base", "seed", "cls"], dropna=False).hit.mean().groupby(["base", "cls"]).agg(["mean", "std"])
    lines += ["", "Recall by anomaly class (mean ± std over seeds):", "",
              "| method | point | contextual |", "|---|---|---|"]
    for m in order:
        if m not in cls_tab.index.get_level_values(0):
            continue
        cells = []
        for c in ["point", "contextual"]:
            mu, sd = cls_tab.loc[(m, c)]
            cells.append(f"{100 * mu:.1f}%" + ("" if np.isnan(sd) else f" ± {100 * sd:.1f}"))
        lines.append(f"| {m} | {cells[0]} | {cells[1]} |")
    n_early = ev[(ev.method == "zscore")].before_window.sum()
    lines += ["", f"Labeled anomalies: {len(ev[ev.method == 'zscore'])} "
                  f"({n_early} end before step {C.WINDOW}, unreachable for windowed models)."]
    md = "\n".join(lines)
    (C.RESULTS_DIR / "summary.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
