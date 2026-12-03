"""Post hoc: leave-one-data-type-out and incremental fusion subsets scored on the test set. Only the
fusion weights are refitted, on training predictions; base-model predictions are the stored ones.
Data types are added in order of their single-view cross-validated balanced accuracy.
Writes results/posthoc_view_subsets/.

Run: python pipeline/posthoc_view_subsets.py
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import late_fusion as s2

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(HERE, "results")
OUT = os.path.join(R, "posthoc_view_subsets")
VIEWS = ["mrna_noPAM50_noProxy", "methylation", "mirna", "cnv", "mutation", "rppa", "image"]
N_BOOT = 2000


def bal(y, p):
    pr = p.argmax(1)
    return float(np.mean([(pr[y == k] == k).mean() for k in range(4) if (y == k).any()]))


def metrics(y, p):
    return {"bal_acc": bal(y, p), "acc": float((p.argmax(1) == y).mean()),
            "macro_auc": float(roc_auc_score(y, p, multi_class="ovr", average="macro"))}


def fused_test(vs, outer, ytr, test):
    w, b, ok = s2.fit_meta(np.stack([s2.centred_logp(outer[v]) for v in vs], 1), ytr)
    F = np.stack([s2.centred_logp(test["proba_" + v]) for v in vs], 1)
    return s2.predict_meta(F, w, b), dict(zip(vs, w)), ok


def main():
    os.makedirs(OUT, exist_ok=True)
    outer = {v: s2.outer_pred(v)[0] for v in VIEWS}
    ytr = np.load(os.path.join(R, "late_fusion", "oof_all7.npz"))["y"].astype(int)
    t = np.load(os.path.join(R, "heldout_test", "test_predictions.npz"))
    y = t["y"].astype(int)
    full, wfull, _ = fused_test(VIEWS, outer, ytr, t)
    diff = float(np.abs(full - t["proba_all7"]).max())
    agree = float((full.argmax(1) == t["proba_all7"].argmax(1)).mean())
    assert agree == 1.0 and diff < 1e-3, "all-7 refit does not reproduce the stored test predictions"
    rng = np.random.default_rng(0)
    boot = [rng.integers(0, len(y), len(y)) for _ in range(N_BOOT)]

    def ci(f):
        v = np.array([f(bi) for bi in boot])
        return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

    loo = []
    for v in VIEWS:
        P, w, ok = fused_test([u for u in VIEWS if u != v], outer, ytr, t)
        m = metrics(y, P)
        d = bal(y, full) - m["bal_acc"]
        lo, hi = ci(lambda bi: bal(y[bi], full[bi]) - bal(y[bi], P[bi]))
        ok_f, ok_p = full.argmax(1) == y, P.argmax(1) == y
        loo.append({"removed": v, "test_bal_acc_without": m["bal_acc"], "test_acc_without": m["acc"], "test_auc_without": m["macro_auc"],
                    "delta_bal_acc": d, "lo": lo, "hi": hi, "lost_when_removed": int((ok_f & ~ok_p).sum()),
                    "gained_when_removed": int((~ok_f & ok_p).sum()), "converged": ok})
    single = {v: bal(ytr[~np.isnan(outer[v]).any(1)], outer[v][~np.isnan(outer[v]).any(1)]) for v in VIEWS}
    cvorder = sorted(VIEWS, key=lambda v: -single[v])
    inc = []
    for i in range(1, len(cvorder) + 1):
        vs = cvorder[:i]
        P = t["proba_" + vs[0]] if i == 1 else fused_test(vs, outer, ytr, t)[0]
        ok = ~np.isnan(P).any(1)
        m = metrics(y[ok], P[ok])
        lo, hi = ci(lambda bi: bal(y[bi][ok[bi]], P[bi][ok[bi]]))
        inc.append({"step": i, "added": vs[-1], "views": "+".join(vs), "n": int(ok.sum()), "test_bal_acc": m["bal_acc"],
                    "lo": lo, "hi": hi, "test_acc": m["acc"], "test_auc": m["macro_auc"]})
    L, I = pd.DataFrame(loo), pd.DataFrame(inc)
    L.to_csv(os.path.join(OUT, "loo_test.csv"), index=False)
    I.to_csv(os.path.join(OUT, "incremental_test.csv"), index=False)
    json.dump({"posthoc": True, "check_all7_max_abs_diff": diff, "check_all7_argmax_agreement": agree,
               "n_boot": N_BOOT, "seed": 0, "full_test_bal_acc": bal(y, full)}, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print("check: all-7 refit vs stored test predictions, max diff {:.1e}, argmax agreement {:.3f}".format(diff, agree))
    print(L.round(3).to_string(index=False))
    print(I.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
