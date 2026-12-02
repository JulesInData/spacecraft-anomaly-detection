# Spacecraft Telemetry Anomaly Detection

Unsupervised anomaly detection on NASA spacecraft telemetry: SMAP (a satellite) and MSL (the Curiosity rover), 82 channels in all. For each channel, an LSTM learns to forecast the next sensor value from normal operation. Periods where the forecast is badly wrong are flagged by a threshold that is set automatically, without labels.

This is a from-scratch reproduction of Hundman et al., [*Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding*](https://arxiv.org/abs/1802.04431) (KDD 2018). The goal is a reproduction that can be trusted, and an honest comparison against simple baselines.

> **Status:** the pipeline is complete and tested. The full benchmark (all 82 channels × 3 seeds) is **pending**. The only results so far come from a 2-channel smoke run, which is far too small to draw conclusions from, so none are reported here.

## How it works

```
telemetry ──► LSTM forecaster ──► |error| ──► EWMA smoothing ──► dynamic threshold ──► pruning ──► alarms
 (250-step window,                                              (chosen per channel,   (drop weak
  sensor + commands)                                             no labels)             episodes)
```

1. **Forecast.** One 2-layer LSTM (80 units) per channel reads the last 250 steps: the sensor value plus one-hot command inputs. It predicts the next value.
2. **Smooth.** Absolute prediction errors are smoothed with an exponentially weighted moving average (EWMA, span 30).
3. **Threshold.** For each candidate threshold `ε = μ + zσ`, with `z ∈ [2.5, 9.5]`, the method measures how much removing the flagged points lowers the mean and standard deviation of the remaining errors, then divides by a penalty: the number of flagged points plus the number of flagged episodes squared. It picks the threshold with the best score.
4. **Prune.** Flagged episodes whose peak error is not clearly above the largest unflagged error are dropped. "Clearly" means there is no drop of more than 13% at or below them in the sorted list of peak errors.

## Methodology

Rules this project follows:

- **No tuning on the test set.** Every hyperparameter is fixed in [`src/config.py`](src/config.py), taken from the paper and its reference implementation before any results existed.
- **Labels are isolated.** Training and detection code never reads anomaly labels. They are loaded only in the evaluation step.
- **Validation follows time order.** Early stopping uses the *last* 20% of each training file, never a random split.
- **Comparisons isolate one change at a time.**
  - `zscore` flags raw values more than 3 standard deviations from the training mean.
  - `persistence` forecasts each value as the previous one and uses the *same* smoothing, threshold and pruning as the LSTM.
  - An ablation runs the LSTM without the pruning step.
- **Variance is reported.** The LSTM is trained with 3 seeds, and metrics are given as mean ± std.
- **Event-level scoring**, as in the paper. A labelled anomaly counts as found (TP) if any predicted episode overlaps it. A predicted episode that overlaps no labelled anomaly is a false positive (FP).
- **Unit tests** cover the parts where a bug would silently change the numbers rather than crash: window/target alignment, index offsets, scoring, thresholding and pruning.

## Results

_Pending the full run. They will cover precision, recall and F1 per method and per spacecraft, and recall separately for point and contextual anomalies._

## Repository layout

```
spacecraft_anomaly_detection.ipynb   end-to-end walkthrough with explanations (runs locally or on Kaggle)
src/
  config.py          all hyperparameters, fixed up front
  download_data.py   fetches the dataset (Kaggle mirror of the NASA JPL release)
  data.py            loads channels and expert labels
  model.py           LSTM forecaster, chronological early stopping, GPU/CPU
  train_lstm.py      trains every channel × seed; cached and resumable
  detect.py          smoothing, dynamic threshold, pruning, z-score baseline
  metrics.py         event-level TP / FP / FN, precision / recall / F1
  evaluate.py        scores all methods → results/summary.md
  plots.py           figures (examples picked by a fixed rule, not by hand)
tests/test_detect.py
```

## Running it

```bash
python -m venv .venv && .venv/Scripts/activate      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt                       # CPU torch: --index-url https://download.pytorch.org/whl/cpu
python src/download_data.py
pytest -q

python src/train_lstm.py --seeds 0 1 2                # resumable; --channels P-1 A-1 for a subset
python src/evaluate.py                                # writes results/summary.md
python src/plots.py                                   # writes figures/
```

Or open **`spacecraft_anomaly_detection.ipynb`** and run all cells:

- `RUN_MODE = "quick"` trains one channel per spacecraft.
- `RUN_MODE = "full"` trains everything.

The notebook and the scripts share the same prediction cache (`results/preds/`).

**Compute.** Training on a laptop CPU takes roughly 15–60 minutes per channel, so the full run is better suited to a GPU. The notebook runs unchanged on a free **Kaggle** GPU: import it, add the dataset `nasa-anomaly-detection-dataset-smap-msl` as input, and enable the GPU. Step-by-step instructions are in the notebook.

## Known limitations

- Anomalies that end before step 250 of the test file can't be reached by any windowed model, and they count as misses.
- Event-level scoring rewards any overlap, so long predicted episodes can "hit" anomalies cheaply. Read recall alongside the FP counts.
- Hyperparameters are the paper's and are not tuned for this data. Tuning them would need a separate validation protocol, such as held-out channels, so the test set isn't reused.
- GPU and CPU runs give statistically equivalent but not bit-identical results, because the cuDNN LSTM kernels differ from the CPU ones.

## Data and credit

Telemetry and expert labels come from NASA JPL's [telemanom](https://github.com/khundman/telemanom) release, via a [Kaggle mirror](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl) because the original S3 link is no longer available. Only the raw data is used: JPL's pretrained models and saved predictions in the archive are deliberately not extracted.

Hundman, K., Constantinou, V., Laporte, C., Colwell, I., & Soderstrom, T. (2018). *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding.* KDD '18.

## License

The code is released under the [MIT License](LICENSE). The dataset is not covered by this license; it remains subject to its original terms from NASA JPL.
