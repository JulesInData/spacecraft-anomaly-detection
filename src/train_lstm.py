"""Train one LSTM per channel per seed; save test-set predictions.

Usage: python src/train_lstm.py [--seeds 0 1 2] [--channels P-1 A-1]
Outputs results/preds/seed{S}/{chan}.npz with y_true, y_pred (aligned to test steps WINDOW..end)
and results/preds/seed{S}/train_log.csv. Labels are never read here.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

import config as C
from data import load_channel, load_labels
from model import DEVICE, predict, train_channel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=C.SEEDS)
    ap.add_argument("--channels", nargs="+", default=None)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    print(f"device: {DEVICE}" + (f" ({torch.cuda.get_device_name()})" if DEVICE.type == "cuda" else ""))

    chans = args.channels or load_labels().chan_id.tolist()   # only the channel list is used
    for seed in args.seeds:
        out = C.RESULTS_DIR / "preds" / f"seed{seed}"
        out.mkdir(parents=True, exist_ok=True)
        log_path = out / "train_log.csv"
        log = pd.read_csv(log_path).to_dict("records") if log_path.exists() else []
        done = {r["chan_id"] for r in log}
        for chan in chans:
            if chan in done and (out / f"{chan}.npz").exists():
                continue
            t0 = time.time()
            train, test = load_channel(chan)
            model, info = train_channel(train, seed)
            y_pred, y_true = predict(model, test)
            np.savez_compressed(out / f"{chan}.npz", y_true=y_true, y_pred=y_pred)
            info.update(chan_id=chan, seed=seed, n_train=len(train), n_test=len(test),
                        n_inputs=train.shape[1], seconds=round(time.time() - t0, 1))
            log.append(info)
            pd.DataFrame(log).to_csv(log_path, index=False)
            print(f"seed {seed} {chan:6s} epochs={info['epochs']:2d} "
                  f"val_mse={info['best_val_mse']:.5f} {info['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
