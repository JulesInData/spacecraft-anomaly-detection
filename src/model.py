"""Per-channel LSTM forecaster: last WINDOW steps of all inputs -> next telemetry value."""
import random

import numpy as np
import torch
from torch import nn

import config as C

# Use an NVIDIA GPU when one is visible (Kaggle/Colab), otherwise the CPU. Results are
# comparable but not bit-identical across devices (cuDNN LSTM kernels differ).
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class Forecaster(nn.Module):
    def __init__(self, n_inputs):
        super().__init__()
        self.lstm = nn.LSTM(n_inputs, C.HIDDEN, num_layers=C.LAYERS,
                            dropout=C.DROPOUT, batch_first=True)
        self.drop = nn.Dropout(C.DROPOUT)
        self.head = nn.Linear(C.HIDDEN, 1)

    def forward(self, x):                      # x: (B, WINDOW, n_inputs)
        out, _ = self.lstm(x)
        return self.head(self.drop(out[:, -1])).squeeze(-1)


def windows(x, device=DEVICE):
    """Zero-copy windows. Window i = x[i:i+W], target = x[i+W, 0].
    Returns (X view of shape (N-W, W, d), y). Target for window i sits at step i+W.
    The series is moved to `device` once; windows are views, so no per-batch copies."""
    t = torch.from_numpy(np.ascontiguousarray(x)).to(device)
    X = t.unfold(0, C.WINDOW, 1)[:-1].transpose(1, 2)   # (N-W, W, d)
    y = t[C.WINDOW:, 0]
    return X, y


def _batches(X, y, idx, bs):
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        yield X[b].contiguous(), y[b]


def train_channel(train, seed):
    """Fit on the first 80% of the training file, early-stop on the last 20% (chronological)."""
    set_seed(seed)
    X, y = windows(train)
    n_val = int(len(y) * C.VAL_FRAC)
    tr_idx = torch.arange(0, len(y) - n_val, device=DEVICE)
    va_idx = torch.arange(len(y) - n_val, len(y), device=DEVICE)

    model = Forecaster(train.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=C.LR)
    loss_fn = nn.MSELoss()
    best, best_state, wait, history = np.inf, None, 0, []
    for epoch in range(C.MAX_EPOCHS):
        model.train()
        perm = tr_idx[torch.randperm(len(tr_idx), device=DEVICE)]
        for xb, yb in _batches(X, y, perm, C.BATCH_SIZE):
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
        val = _mse(model, X, y, va_idx)
        history.append(val)
        if val < best - C.MIN_DELTA:
            best, wait = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= C.PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, {"best_val_mse": float(best), "epochs": len(history)}


@torch.no_grad()
def _mse(model, X, y, idx):
    model.eval()
    se, n = 0.0, 0
    for xb, yb in _batches(X, y, idx, 512):
        se += ((model(xb) - yb) ** 2).sum().item()
        n += len(yb)
    return se / n


@torch.no_grad()
def predict(model, x):
    """Predictions for steps WINDOW..N-1 of x."""
    model.eval()
    X, y = windows(x)
    idx = torch.arange(len(y), device=DEVICE)
    y_pred = torch.cat([model(xb) for xb, _ in _batches(X, y, idx, 512)])
    return y_pred.cpu().numpy(), y.cpu().numpy()
