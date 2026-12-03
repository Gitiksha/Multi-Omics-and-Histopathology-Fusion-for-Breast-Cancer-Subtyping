"""Early-fusion baseline on the same folds: concatenate the preprocessed omics blocks and the slide
embedding (each block scaled by the inverse square root of its width, with an RPPA missing-indicator) and
fit one class-balanced L2 logistic regression. Writes results/late_fusion/early_fusion_*.

Run: python pipeline/early_fusion.py
"""
import json
import os
import sys
import time
import warnings

import h5py
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "pipeline"))
import omics_feature_selection as s1
import omics_model_comparison as s1b

OUT = os.path.join(HERE, "results", "late_fusion")
OMICS = ["mrna_noPAM50_noProxy", "methylation", "mirna", "cnv", "mutation", "rppa"]
CS = np.logspace(-3, 4, 15).round(6).tolist()
N_BOOT = 2000
RULE = s1b.RULE


def image_pooled():
    with h5py.File(os.path.join(HERE, "out", "dataset_v2.h5"), "r") as h:
        split = np.array([x.decode() for x in h["split"][:]])
        tr = np.where(split == "train")[0]
        pid = np.array([x.decode() for x in h["patient_ids"][:]])[tr]
        w = h["image/kmeans_weights"][:][tr].astype(np.float64)
        mask = (h["image/kmeans_idx"][:] >= 0)[tr]
    with h5py.File(os.path.join(HERE, "out", "uni_kmeans_v2.h5"), "r") as u:
        assert np.array_equal(u["mask"][:].astype(bool)[tr], mask)
        E = u["emb_norm"]
        w = np.where(mask, w, 0.0)
        w = w / w.sum(1, keepdims=True)
        Z = np.zeros((len(tr), E.shape[2]))
        for i, r in enumerate(tr):
            Z[i] = w[i] @ E[r].astype(np.float64)
    return pid, Z


def main():
    warnings.filterwarnings("ignore")
    t0 = time.time()
    views = {}
    for name in OMICS:
        view, rule = s1.VARIANTS[name]
        d = s1.load_view(view)
        views[name] = (d, rule)
    d0 = views[OMICS[0]][0]
    pid, y, fold = d0["pid"], d0["y"], d0["fold"]
    for name, (d, _) in views.items():
        assert np.array_equal(d["pid"], pid) and np.array_equal(d["fold"], fold)
    ipid, IMG = image_pooled()
    assert np.array_equal(ipid, pid)
    rppa_avail = views["rppa"][0]["avail"]
    print("loaded in {:.0f}s".format(time.time() - t0), flush=True)

    configs = {"early_all7": OMICS + ["image"], "early_omics6": OMICS}
    P = {c: np.zeros((len(y), 4)) for c in configs}
    fold_log = []
    for f in range(5):
        tr, va = np.where(fold != f)[0], np.where(fold == f)[0]
        blocks_tr, blocks_va, sizes = {}, {}, {}
        for name, (d, rule) in views.items():
            a = d["avail"]
            prep = s1b.prepare(d["X"][tr[a[tr]]], y[tr[a[tr]]], d["names"], rule)
            Ztr, Zva = s1b.apply(d["X"][tr], prep), s1b.apply(d["X"][va], prep)
            if name == "rppa":
                Ztr[~a[tr]] = 0.0
                Zva[~a[va]] = 0.0
            blocks_tr[name], blocks_va[name], sizes[name] = Ztr, Zva, Ztr.shape[1]
        mu, sd = IMG[tr].mean(0), IMG[tr].std(0) + 1e-8
        blocks_tr["image"], blocks_va["image"] = (IMG[tr] - mu) / sd, (IMG[va] - mu) / sd
        sizes["image"] = IMG.shape[1]
        for cname, vs in configs.items():
            Xtr = np.hstack([blocks_tr[v] / np.sqrt(sizes[v]) for v in vs] + [(~rppa_avail[tr]).astype(float)[:, None]])
            Xva = np.hstack([blocks_va[v] / np.sqrt(sizes[v]) for v in vs] + [(~rppa_avail[va]).astype(float)[:, None]])
            t = time.time()
            clf = LogisticRegressionCV(Cs=CS, cv=3, penalty="l2", class_weight="balanced", scoring="neg_log_loss",
                                       max_iter=5000, random_state=s1.PARAMS["seed"] + f).fit(Xtr, y[tr])
            P[cname][va] = clf.predict_proba(Xva)
            m = s1.metrics(y[va], P[cname][va])
            C = float(np.atleast_1d(clf.C_)[0])
            fold_log.append({"config": cname, "fold": f, "n_features": Xtr.shape[1], "C": C,
                             "C_at_grid_edge": C in (CS[0], CS[-1]), "acc": m["accuracy"], "auc": m["macro_auc"],
                             "seconds": round(time.time() - t, 1)})
            print("  fold {} {:13s} | {} features | C {:.3g} | acc {:.3f} auc {:.3f} | {:.0f}s".format(
                f, cname, Xtr.shape[1], C, m["accuracy"], m["macro_auc"], time.time() - t), flush=True)
    for c in configs:
        np.savez_compressed(os.path.join(OUT, "oof_{}.npz".format(c)), patient_ids=pid, y=y, fold=fold, proba=P[c])

    late = {n: np.load(os.path.join(OUT, "oof_{}.npz".format(n)))["proba"] for n in ("all7", "omics6", "mrna_noPAM50_noProxy")}
    for n in late:
        z = np.load(os.path.join(OUT, "oof_{}.npz".format(n)))
        assert np.array_equal(z["patient_ids"], pid) and np.array_equal(z["fold"], fold)
    allp = {**P, **late}
    rng = np.random.default_rng(0)
    boot = [rng.integers(0, len(y), len(y)) for _ in range(N_BOOT)]
    perf = []
    for n, p in allp.items():
        m = s1.metrics(y, p)
        perf.append({"model": n, "acc": m["accuracy"], "bal_acc": m["balanced_accuracy"], "macro_f1": m["macro_f1"],
                     "macro_auc": m["macro_auc"], **{"recall_" + c: m["per_class_recall"][c] for c in s1.CLASSES}})
    comp = []
    for a_name, b_name in [("all7", "early_all7"), ("omics6", "early_omics6"),
                           ("early_all7", "mrna_noPAM50_noProxy"), ("early_all7", "early_omics6")]:
        pa, pb = allp[a_name], allp[b_name]
        da, du, db = [], [], []
        for bi in boot:
            ma, mb = s1.metrics(y[bi], pa[bi]), s1.metrics(y[bi], pb[bi])
            da.append(ma["accuracy"] - mb["accuracy"]); du.append(ma["macro_auc"] - mb["macro_auc"])
            db.append(ma["balanced_accuracy"] - mb["balanced_accuracy"])
        A, B = s1.metrics(y, pa), s1.metrics(y, pb)
        r = {"model": a_name, "vs": b_name,
             "d_acc": A["accuracy"] - B["accuracy"], "d_acc_lo": np.percentile(da, 2.5), "d_acc_hi": np.percentile(da, 97.5),
             "d_bal_acc": A["balanced_accuracy"] - B["balanced_accuracy"],
             "d_bal_acc_lo": np.percentile(db, 2.5), "d_bal_acc_hi": np.percentile(db, 97.5),
             "d_auc": A["macro_auc"] - B["macro_auc"], "d_auc_lo": np.percentile(du, 2.5), "d_auc_hi": np.percentile(du, 97.5)}
        r["clearly_better"] = bool((r["d_acc"] >= RULE["min_delta_acc"] and r["d_acc_lo"] > 0)
                                   or (r["d_auc"] >= RULE["min_delta_auc"] and r["d_auc_lo"] > 0))
        comp.append(r)
    perf, comp, fl = pd.DataFrame(perf), pd.DataFrame(comp), pd.DataFrame(fold_log)
    perf.to_csv(os.path.join(OUT, "early_fusion_performance.csv"), index=False)
    comp.to_csv(os.path.join(OUT, "early_fusion_comparison.csv"), index=False)
    fl.to_csv(os.path.join(OUT, "early_fusion_folds.csv"), index=False)
    json.dump({"Cs": CS, "rule": RULE, "n_bootstrap": N_BOOT, "configs": configs,
               "block_scaling": "each view / sqrt(n_features)", "rppa_missing": "0 after z-score + indicator column"},
              open(os.path.join(OUT, "early_fusion_config.json"), "w"), indent=2)
    pd.set_option("display.width", 220)
    print(perf.round(3).to_string(index=False)); print(); print(comp.round(3).to_string(index=False))
    print("total {:.1f} min".format((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
