"""Post hoc checks on stored predictions (nothing refitted): methylation platform (450K vs 27K) and
tissue-source site as confounders of errors, and calibration (Brier score, expected calibration error).
Writes results/confounders_calibration/.

Run: python pipeline/confounders_calibration.py
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(HERE, "results")
OUT = os.path.join(R, "confounders_calibration")
MIN_SITE = {"cv": 20, "test": 10}
RIDGE = 1e-3


def bal(y, p):
    pr = p.argmax(1)
    return float(np.mean([(pr[y == k] == k).mean() for k in range(4) if (y == k).any()]))


def logit_fit(X, yb, ridge=RIDGE, iters=100):
    b = np.zeros(X.shape[1])
    P = np.eye(X.shape[1]) * ridge
    P[0, 0] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b))
        H = X.T @ (X * (p * (1 - p))[:, None]) + P
        step = np.linalg.solve(H, X.T @ (yb - p) - P @ b)
        b += step
        if np.abs(step).max() < 1e-10:
            break
    p = np.clip(1 / (1 + np.exp(-X @ b)), 1e-12, 1 - 1e-12)
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]) + P)))
    ll = float(np.sum(yb * np.log(p) + (1 - yb) * np.log(1 - p)))
    return b, se, ll


def subtype_dummies(y):
    return np.column_stack([(y == k).astype(float) for k in (1, 2, 3)])


def brier(y, p):
    return float(np.mean(np.sum((p - np.eye(4)[y]) ** 2, 1)))


def ece(y, p, bins=10):
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def main():
    os.makedirs(OUT, exist_ok=True)
    coh = pd.read_csv(os.path.join(HERE, "out", "cohort.csv")).set_index("patient_id")
    cv = np.load(os.path.join(R, "late_fusion", "oof_all7.npz"))
    t = np.load(os.path.join(R, "heldout_test", "test_predictions.npz"))
    sets = {"cv": (cv["patient_ids"].astype(str), cv["y"].astype(int), cv["proba"]),
            "test": (t["patient_ids"].astype(str), t["y"].astype(int), t["proba_all7"])}
    plat_rows, site_rows, tests = [], [], {}
    for sp, (pid, y, p) in sets.items():
        err = (p.argmax(1) != y).astype(float)
        plat = coh.loc[pid, "meth_platform"].to_numpy()
        for pl in ("450K", "27K"):
            m = plat == pl
            plat_rows.append({"split": sp, "platform": pl, "n": int(m.sum()), "acc": float(1 - err[m].mean()), "bal_acc": bal(y[m], p[m])})
        X = np.column_stack([np.ones(len(y)), subtype_dummies(y), (plat == "27K").astype(float)])
        b, se, _ = logit_fit(X, err)
        tests[sp + "_platform"] = {"OR_27K_vs_450K_adj_subtype": float(np.exp(b[-1])),
                                   "CI": [float(np.exp(b[-1] - 1.96 * se[-1])), float(np.exp(b[-1] + 1.96 * se[-1]))],
                                   "p": float(2 * norm.sf(abs(b[-1] / se[-1])))}
        tss = pd.Series([x[5:7] for x in pid])
        big = tss.value_counts()
        keep = set(big[big >= MIN_SITE[sp]].index)
        site = tss.where(tss.isin(keep), "other").to_numpy()
        for s in sorted(set(site)):
            m = site == s
            site_rows.append({"split": sp, "site": s, "n": int(m.sum()), "acc": float(1 - err[m].mean())})
        levels = [s for s in sorted(set(site)) if s != "other"]
        D = np.column_stack([(site == s).astype(float) for s in levels])
        X0 = np.column_stack([np.ones(len(y)), subtype_dummies(y)])
        _, _, ll0 = logit_fit(X0, err)
        _, _, ll1 = logit_fit(np.column_stack([X0, D]), err)
        lr = 2 * (ll1 - ll0)
        accs = [r["acc"] for r in site_rows if r["split"] == sp and r["site"] != "other"]
        tests[sp + "_site"] = {"n_sites_total": int(tss.nunique()), "n_sites_tested": len(levels), "min_patients": MIN_SITE[sp],
                               "acc_min": float(min(accs)), "acc_max": float(max(accs)),
                               "LR_stat": float(lr), "df": len(levels), "p": float(chi2.sf(lr, len(levels)))}
    pid, y, p = sets["cv"]
    err = (p.argmax(1) != y).astype(float)
    plat = (coh.loc[pid, "meth_platform"].to_numpy() == "27K").astype(float)
    tss = pd.Series([x[5:7] for x in pid]); big = tss.value_counts()
    site = tss.where(tss.isin(big[big >= MIN_SITE["cv"]].index), "other").to_numpy()
    D = np.column_stack([(site == s).astype(float) for s in sorted(set(site)) if s != "other"])
    base = np.column_stack([np.ones(len(y)), subtype_dummies(y)])
    _, _, l0 = logit_fit(np.column_stack([base, D]), err)
    b, se, l1 = logit_fit(np.column_stack([base, D, plat]), err)
    tests["cv_platform_adj_site"] = {"OR_27K_vs_450K_adj_subtype_site": float(np.exp(b[-1])),
                                     "CI": [float(np.exp(b[-1] - 1.96 * se[-1])), float(np.exp(b[-1] + 1.96 * se[-1]))],
                                     "p": float(2 * norm.sf(abs(b[-1] / se[-1])))}
    _, _, m0 = logit_fit(np.column_stack([base, plat]), err)
    _, _, m1 = logit_fit(np.column_stack([base, plat, D]), err)
    tests["cv_site_adj_platform"] = {"LR_stat": float(2 * (m1 - m0)), "df": int(D.shape[1]), "p": float(chi2.sf(2 * (m1 - m0), D.shape[1]))}
    cal = []
    for sp, src in (("cv", "oof"), ("test", "test")):
        for m in ("all7", "omics6", "mrna_noPAM50_noProxy"):
            if sp == "cv":
                z = np.load(os.path.join(R, "late_fusion", "oof_{}.npz".format(m)))
                y, p = z["y"].astype(int), z["proba"]
            else:
                y, p = t["y"].astype(int), t["proba_" + m]
            cal.append({"split": sp, "model": m, "n": int(len(y)), "brier": brier(y, p), "ece": ece(y, p)})
    pd.DataFrame(plat_rows).to_csv(os.path.join(OUT, "A_platform.csv"), index=False)
    pd.DataFrame(site_rows).to_csv(os.path.join(OUT, "B_site.csv"), index=False)
    pd.DataFrame(cal).to_csv(os.path.join(OUT, "C_calibration.csv"), index=False)
    json.dump({"posthoc": True, "tests": tests}, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print(pd.DataFrame(plat_rows).round(3).to_string(index=False))
    print(json.dumps(tests, indent=1))
    print(pd.DataFrame(cal).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
