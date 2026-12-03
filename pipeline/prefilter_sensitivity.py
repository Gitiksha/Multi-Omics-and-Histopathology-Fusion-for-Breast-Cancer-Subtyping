"""Sensitivity of the dense L2 omics models to the ANOVA prefilter size (500, 1,000, 2,000 and 5,000
features), 5-fold CV on training patients. k = 1,000 reproduces the stored predictions.
Writes results/prefilter_sensitivity/.

Run: python pipeline/prefilter_sensitivity.py
"""
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import omics_feature_selection as s1
import omics_model_comparison as s1b

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "results", "prefilter_sensitivity")
VARIANTS = ["mrna_noPAM50_noProxy", "methylation", "mirna", "cnv", "mutation"]
KS = [500, 1000, 2000, 5000]
N_BOOT = 2000


def bal(y, p):
    pr = p.argmax(1)
    return float(np.mean([(pr[y == k] == k).mean() for k in range(4) if (y == k).any()]))


def run(name, k):
    view, rule = s1.VARIANTS[name]
    d = s1.load_view(view)
    a = d["avail"]
    X, y, fold, names = d["X"][a], d["y"][a], d["fold"][a], d["names"]
    old = s1.PARAMS["prefilter_k"]
    s1.PARAMS["prefilter_k"] = k
    try:
        P = np.full((len(y), 4), np.nan)
        nfeat = []
        for f in range(5):
            tr, va = np.where(fold != f)[0], np.where(fold == f)[0]
            prep = s1b.prepare(X[tr], y[tr], names, rule)
            nfeat.append(len(prep["cols"]))
            P[va] = s1b.m_l2(s1b.apply(X[tr], prep), y[tr], s1b.apply(X[va], prep), s1.PARAMS["seed"] + f)
    finally:
        s1.PARAMS["prefilter_k"] = old
    return y, fold, P, int(np.median(nfeat))


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, checks = [], {}
    rng = np.random.default_rng(0)
    for name in VARIANTS:
        res = {}
        for k in KS:
            t = time.time()
            y, fold, P, nf = run(name, k)
            res[k] = P
            fb = [bal(y[fold == f], P[fold == f]) for f in range(5)]
            rows.append({"variant": name, "k": k, "n_features_used": nf, "n": len(y), "cv_acc": float((P.argmax(1) == y).mean()),
                         "cv_bal_acc": bal(y, P), "cv_bal_acc_fold_sd": float(np.std(fb, ddof=1)),
                         "cv_macro_auc": float(roc_auc_score(y, P, multi_class="ovr", average="macro")),
                         "seconds": round(time.time() - t, 1)})
            print("{} k={} ({} features): bal {:.3f} auc {:.3f}  [{:.0f}s]".format(name, k, nf, rows[-1]["cv_bal_acc"],
                                                                                   rows[-1]["cv_macro_auc"], rows[-1]["seconds"]), flush=True)
        stored = np.load(os.path.join(HERE, "results", "omics_model_comparison", name, "oof_L2_dense.npz"))
        sp = stored["proba"][stored["available"].astype(bool)]
        checks[name] = float(np.abs(sp - res[1000]).max())
        assert checks[name] < 1e-4, "{}: k=1000 does not reproduce the stored predictions ({})".format(name, checks[name])
        boot = [rng.integers(0, len(y), len(y)) for _ in range(N_BOOT)]
        for r in rows:
            if r["variant"] == name:
                if r["k"] == 1000:
                    r.update(d_vs_1000=0.0, d_lo=0.0, d_hi=0.0)
                    continue
                dd = np.array([bal(y[b], res[r["k"]][b]) - bal(y[b], res[1000][b]) for b in boot])
                r.update(d_vs_1000=r["cv_bal_acc"] - bal(y, res[1000]), d_lo=float(np.percentile(dd, 2.5)), d_hi=float(np.percentile(dd, 97.5)))
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "prefilter_k_cv.csv"), index=False)
    json.dump({"check_k1000_max_abs_diff_vs_stored": checks, "ks": KS, "n_boot": N_BOOT, "seed": 0,
               "test_set_read": False}, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print(D.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
