"""95% bootstrap intervals (2,000 resamples, as in heldout_test.py) for per-subtype recall and for
calibration (Brier score, expected calibration error), from the stored test predictions.
Writes results/extra_confidence_intervals/extra_ci.csv.

Run: python pipeline/extra_confidence_intervals.py
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "results", "extra_confidence_intervals")
C = ["Basal", "Her2", "LumA", "LumB"]
N_BOOT = 2000


def recall(y, p, k):
    m = y == k
    return float((p[m].argmax(1) == k).mean()) if m.any() else np.nan


def brier(y, p):
    return float(np.mean(np.sum((p - np.eye(4)[y]) ** 2, 1)))


def ece(y, p, bins=10):
    conf, pred = p.max(1), p.argmax(1)
    e = 0.0
    for lo, hi in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def main():
    os.makedirs(OUT, exist_ok=True)
    t = np.load(os.path.join(HERE, "results", "heldout_test", "test_predictions.npz"))
    y = t["y"].astype(int)
    rng = np.random.default_rng(0)
    boot = [rng.integers(0, len(y), len(y)) for _ in range(N_BOOT)]
    rows = []

    def add(model, metric, f, p):
        est = f(y, p)
        vals = np.array([f(y[b], p[b]) for b in boot])
        vals = vals[~np.isnan(vals)]
        rows.append({"model": model, "metric": metric, "value": est,
                     "lo": float(np.percentile(vals, 2.5)), "hi": float(np.percentile(vals, 97.5)), "n_boot_used": len(vals)})

    for model in ("all7", "mrna_noPAM50_noProxy"):
        p = t["proba_" + model]
        for k, c in enumerate(C):
            add(model, "recall_" + c, lambda yy, pp, k=k: recall(yy, pp, k), p)
    add("all7", "brier", brier, t["proba_all7"])
    add("all7", "ece", ece, t["proba_all7"])
    add("mrna_noPAM50_noProxy", "ece", ece, t["proba_mrna_noPAM50_noProxy"])
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "extra_ci.csv"), index=False)
    print(D.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
