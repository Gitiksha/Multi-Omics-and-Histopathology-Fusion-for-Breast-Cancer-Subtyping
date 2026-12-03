"""The single evaluation on the 248 held-out test patients. Every model is refitted once on all 576
training patients with the cross-validated settings and predicts the test patients. Metrics carry 95%
bootstrap intervals (2,000 patient resamples); models are compared with the paired bootstrap.
Writes results/heldout_test/.

Run: python pipeline/heldout_test.py check   (training data only: refits on folds 1-4 and reproduces fold 0)
     python pipeline/heldout_test.py test
"""
import hashlib
import json
import os
import sys
import time
import warnings
from datetime import datetime

import h5py
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import confusion_matrix, log_loss, roc_auc_score

import omics_feature_selection as s1
import omics_model_comparison as s1b

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(HERE, "results")
OUT = os.path.join(R, "heldout_test")
H5 = os.path.join(HERE, "out", "dataset_v2.h5")
UNI_H5 = os.path.join(HERE, "out", "uni_kmeans_v2.h5")
CLASSES = s1.CLASSES
SEED = s1.PARAMS["seed"]
EPS = 1e-6
EARLY_CS = np.logspace(-3, 4, 15).round(6).tolist()
DENSE = ["mrna_noPAM50_noProxy", "mrna_full", "methylation", "mirna", "cnv", "mutation", "rppa"]
OMICS6 = ["mrna_noPAM50_noProxy", "methylation", "mirna", "cnv", "mutation", "rppa"]
CONFIGS = {"all7": OMICS6 + ["image"], "omics6": OMICS6,
           "all7_mrnafull": ["mrna_full", "methylation", "mirna", "cnv", "mutation", "rppa", "image"],
           "noMrna_all6": ["methylation", "mirna", "cnv", "mutation", "rppa", "image"]}
COMPARISONS = [("all7", "mrna_noPAM50_noProxy"), ("all7", "omics6"), ("all7", "early_all7"),
               ("all7", "all7_equal"), ("noMrna_all6", "mrna_noPAM50_noProxy"), ("all7", "image")]
RULE = {"min_delta_acc": 0.02, "min_delta_auc": 0.01}
N_BOOT = 2000


def read(rows):
    gm = pd.read_csv(s1.GENE_MAP).set_index("gene_id")["gene_name"]
    d = {"omics": {}}
    with h5py.File(H5, "r") as h:
        d["pid"] = np.array([x.decode() for x in h["patient_ids"][:]])[rows]
        d["y"] = h["labels"][:].astype(np.int64)[rows]
        d["fold"] = h["cv_fold"][:].astype(int)[rows]
        d["split"] = np.array([x.decode() for x in h["split"][:]])[rows]
        for v in ["mrna", "methylation", "mirna", "cnv", "mutation", "rppa"]:
            g = h["omics"][v]
            feats = np.array([f.decode() for f in g["features"][:]])
            names = np.array([gm.get(f, f) for f in feats]) if v in ("mrna", "cnv") else feats.copy()
            d["omics"][v] = {"X": g["X"][rows, :].astype(np.float32), "avail": g["available"][rows].astype(bool),
                             "feats": feats, "names": names}
        d["w"] = h["image/kmeans_weights"][rows, :].astype(np.float64)
        d["mask"] = h["image/kmeans_idx"][rows, :] >= 0
    with h5py.File(UNI_H5, "r") as u:
        assert np.array_equal(u["mask"][rows, :].astype(bool), d["mask"])
        d["img"] = u["emb_norm"][rows]
    return d


def dense_view(d, name, tr, ev, seed):
    view, rule = s1.VARIANTS[name]
    o = d["omics"][view]
    a = o["avail"]
    trA, evA = tr[a[tr]], ev[a[ev]]
    prep = s1b.prepare(o["X"][trA], d["y"][trA], o["names"], rule)
    clf = s1.fit_final(s1b.apply(o["X"][trA], prep), d["y"][trA], seed)
    P = np.full((len(ev), 4), np.nan)
    P[a[ev]] = clf.predict_proba(s1b.apply(o["X"][evA], prep))
    return P, prep, o["feats"][prep["cols"]], float(np.atleast_1d(clf.C_)[0])


def panel_view(d, name, tr, ev, stable, seed):
    view, rule = s1.VARIANTS[name]
    o = d["omics"][view]
    a = o["avail"]
    trA, evA = tr[a[tr]], ev[a[ev]]
    prep = s1b.prepare(o["X"][trA], d["y"][trA], o["names"], rule)
    pf = {f: i for i, f in enumerate(o["feats"][prep["cols"]])}
    idx = np.array([pf[f] for f in stable])
    sub = {k: prep[k][idx] for k in ("cols", "med", "mu", "sd")}
    clf = s1.fit_final(s1.transform(o["X"][trA], sub, np.arange(len(idx))), d["y"][trA], seed)
    P = np.full((len(ev), 4), np.nan)
    P[a[ev]] = clf.predict_proba(s1.transform(o["X"][evA], sub, np.arange(len(idx))))
    return P


def image_view(d, tr, ev, seed):
    import torch
    import slide_model as it
    torch.set_num_threads(max(1, os.cpu_count() - 1))
    p, info = it.run_abmil(d["img"], d["mask"], d["y"], tr, ev, seed)
    return p, info


def early_fusion(d, tr, ev, seed, img_pool):
    rppa_a = d["omics"]["rppa"]["avail"]
    btr, bev, size = {}, {}, {}
    for name in OMICS6:
        view, rule = s1.VARIANTS[name]
        o = d["omics"][view]
        a = o["avail"]
        prep = s1b.prepare(o["X"][tr[a[tr]]], d["y"][tr[a[tr]]], o["names"], rule)
        Ztr, Zev = s1b.apply(o["X"][tr], prep), s1b.apply(o["X"][ev], prep)
        if name == "rppa":
            Ztr[~a[tr]] = 0.0; Zev[~a[ev]] = 0.0
        btr[name], bev[name], size[name] = Ztr, Zev, Ztr.shape[1]
    mu, sd = img_pool[tr].mean(0), img_pool[tr].std(0) + 1e-8
    btr["image"], bev["image"], size["image"] = (img_pool[tr] - mu) / sd, (img_pool[ev] - mu) / sd, img_pool.shape[1]
    vs = OMICS6 + ["image"]
    Xtr = np.hstack([btr[v] / np.sqrt(size[v]) for v in vs] + [(~rppa_a[tr]).astype(float)[:, None]])
    Xev = np.hstack([bev[v] / np.sqrt(size[v]) for v in vs] + [(~rppa_a[ev]).astype(float)[:, None]])
    clf = LogisticRegressionCV(Cs=EARLY_CS, cv=3, penalty="l2", class_weight="balanced", scoring="neg_log_loss",
                               max_iter=5000, random_state=seed).fit(Xtr, d["y"][tr])
    return clf.predict_proba(Xev), float(np.atleast_1d(clf.C_)[0])


def pool_image(d):
    w = np.where(d["mask"], d["w"], 0.0)
    w = w / w.sum(1, keepdims=True)
    return np.stack([w[i] @ d["img"][i].astype(np.float64) for i in range(len(w))])


def centred_logp(p):
    L = np.log(np.clip(p, EPS, 1.0))
    L = L - L.mean(1, keepdims=True)
    return np.where(np.isnan(L), 0.0, L)


def late_fusion(P, fit):
    W = pd.read_csv(os.path.join(R, "late_fusion", "weights.csv"))
    out = {}
    for c, vs in CONFIGS.items():
        row = W[(W.config == c) & (W.fit == fit)].iloc[0]
        F = np.stack([centred_logp(P[v]) for v in vs], 1)
        s = row[["b_" + k for k in CLASSES]].to_numpy(float) + np.einsum("nvc,v->nc", F, row[vs].to_numpy(float))
        s = np.exp(s - s.max(1, keepdims=True)); out[c] = s / s.sum(1, keepdims=True)
    F = np.stack([centred_logp(P[v]) for v in CONFIGS["all7"]], 1)
    s = F.sum(1); s = np.exp(s - s.max(1, keepdims=True)); out["all7_equal"] = s / s.sum(1, keepdims=True)
    return out


def predict_all(d, tr, ev, seeds, fusion_fit, stable_sets):
    P, log = {}, {}
    for name in DENSE:
        t = time.time()
        P[name], _, _, C = dense_view(d, name, tr, ev, seeds["dense"])
        log[name] = {"C": C, "seconds": round(time.time() - t, 1)}
        print("  {:22s} C {:.4g}  {:.0f}s".format(name, C, time.time() - t), flush=True)
    for name, st in stable_sets.items():
        P["panel_" + name] = panel_view(d, name, tr, ev, st, seeds["panel"])
    t = time.time()
    P["image"], info = image_view(d, tr, ev, seeds["image"])
    log["image"] = {"best_epoch": int(info["best_epoch"]), "seconds": round(time.time() - t, 1)}
    print("  image ABMIL best epoch {}  {:.0f}s".format(info["best_epoch"], time.time() - t), flush=True)
    P["early_all7"], C = early_fusion(d, tr, ev, seeds["early"], pool_image(d))
    log["early_all7"] = {"C": C}
    P.update(late_fusion(P, fusion_fit))
    return P, log, info["attention"]


def metrics(y, p):
    m = s1.metrics(y, p)
    pred = p.argmax(1)
    pc_auc = roc_auc_score(np.eye(4)[y], p, average=None)
    return {"n": len(y), "acc": m["accuracy"], "bal_acc": m["balanced_accuracy"], "macro_f1": m["macro_f1"],
            "macro_auc": m["macro_auc"], "log_loss": log_loss(y, np.clip(p, 1e-15, 1), labels=range(4)),
            **{"recall_" + c: m["per_class_recall"][c] for c in CLASSES},
            **{"auc_" + c: float(a) for c, a in zip(CLASSES, pc_auc)},
            "confusion": confusion_matrix(y, pred, labels=range(4)).tolist()}


def boot_ci(y, p, boot, keys=("acc", "bal_acc", "macro_f1", "macro_auc")):
    vals = {k: [] for k in keys}
    for b in boot:
        if len(np.unique(y[b])) < 4:
            continue
        m = s1.metrics(y[b], p[b])
        for k, mk in zip(("acc", "bal_acc", "macro_f1", "macro_auc"),
                         ("accuracy", "balanced_accuracy", "macro_f1", "macro_auc")):
            vals[k].append(m[mk])
    return {k + "_lo": float(np.percentile(v, 2.5)) for k, v in vals.items()} | \
           {k + "_hi": float(np.percentile(v, 97.5)) for k, v in vals.items()}


def check():
    with h5py.File(H5, "r") as h:
        split = np.array([x.decode() for x in h["split"][:]])
    rows = np.where(split == "train")[0]
    d = read(rows)
    assert (d["split"] == "train").all()
    tr, ev = np.where(d["fold"] != 0)[0], np.where(d["fold"] == 0)[0]
    stable = {n: json.load(open(os.path.join(R, "omics_feature_selection", n, "summary.json")))["folds"][0]["stable_features"]
              for n in OMICS6}
    P, log, _ = predict_all(d, tr, ev, {"dense": SEED, "panel": SEED, "image": SEED, "early": SEED},
                            "outer_fold_0", stable)
    pid0 = d["pid"][ev]
    res = []

    def cmp(name, path, key="proba"):
        z = np.load(path)
        ref = pd.DataFrame(z[key].astype(float), index=z["patient_ids"].astype(str)).loc[pid0].to_numpy()
        m = ~np.isnan(P[name]).any(1)
        assert np.array_equal(m, ~np.isnan(ref).any(1)), name + ": availability differs"
        res.append({"model": name, "n": int(m.sum()), "max_abs_diff": float(np.abs(P[name][m] - ref[m]).max()),
                    "argmax_agree": float((P[name][m].argmax(1) == ref[m].argmax(1)).mean())})

    for n in DENSE:
        cmp(n, os.path.join(R, "omics_model_comparison", n, "oof_L2_dense.npz"))
    for n in OMICS6:
        cmp("panel_" + n, os.path.join(R, "omics_feature_selection", n, "oof_proba.npz"))
    cmp("image", os.path.join(R, "slide_model_uni", "oof_B_gated_abmil_norm.npz"))
    cmp("early_all7", os.path.join(R, "late_fusion", "oof_early_all7.npz"))
    for c in list(CONFIGS) + ["all7_equal"]:
        cmp(c, os.path.join(R, "late_fusion", "oof_{}.npz".format(c)))
    df = pd.DataFrame(res)
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, "check_fold0_reproduction.csv"), index=False)
    print(df.round(5).to_string(index=False))


def test():
    os.makedirs(OUT, exist_ok=True)
    marker = os.path.join(OUT, "TEST_RUN_DONE.json")
    assert not os.path.exists(marker), "The test set has already been evaluated once (see TEST_RUN_DONE.json)."
    sha = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
    proto_sha = hashlib.sha256(open(os.path.join(OUT, "TEST_PROTOCOL.md"), "rb").read()).hexdigest()
    t0 = time.time()
    d = read(np.arange(824))
    tr, ev = np.where(d["split"] == "train")[0], np.where(d["split"] == "test")[0]
    assert len(tr) == 576 and len(ev) == 248
    stable = {n: pd.read_csv(os.path.join(R, "omics_feature_selection", n, "biomarkers.csv")).query("stable_final").feature.tolist()
              for n in OMICS6}
    P, log, att = predict_all(d, tr, ev, {"dense": SEED, "panel": SEED + 100, "image": SEED, "early": SEED},
                              "final_all576", stable)
    y = d["y"][ev]; pid = d["pid"][ev]
    np.savez_compressed(os.path.join(OUT, "test_predictions.npz"), patient_ids=pid, y=y,
                        attention=att, **{"proba_" + k: v for k, v in P.items()})

    rng = np.random.default_rng(0)
    boot = [rng.integers(0, len(y), len(y)) for _ in range(N_BOOT)]
    rows = []
    for name, p in P.items():
        m = ~np.isnan(p).any(1)
        bt = boot if m.all() else [np.where(m)[0][rng.integers(0, m.sum(), m.sum())] for _ in range(N_BOOT)]
        mt = metrics(y[m], p[m])
        rows.append({"model": name, **{k: v for k, v in mt.items() if k != "confusion"},
                     **boot_ci(y, p, bt), "confusion": json.dumps(mt["confusion"])})
    perf = pd.DataFrame(rows)
    perf.to_csv(os.path.join(OUT, "test_performance.csv"), index=False)

    comp = []
    for a_name, b_name in COMPARISONS:
        pa, pb = P[a_name], P[b_name]
        D = {"acc": [], "bal_acc": [], "macro_auc": []}
        for b in boot:
            ma, mb = s1.metrics(y[b], pa[b]), s1.metrics(y[b], pb[b])
            D["acc"].append(ma["accuracy"] - mb["accuracy"])
            D["bal_acc"].append(ma["balanced_accuracy"] - mb["balanced_accuracy"])
            D["macro_auc"].append(ma["macro_auc"] - mb["macro_auc"])
        A, B = s1.metrics(y, pa), s1.metrics(y, pb)
        r = {"model": a_name, "vs": b_name}
        for k, mk in (("acc", "accuracy"), ("bal_acc", "balanced_accuracy"), ("macro_auc", "macro_auc")):
            r["d_" + k] = A[mk] - B[mk]
            r["d_" + k + "_lo"], r["d_" + k + "_hi"] = np.percentile(D[k], 2.5), np.percentile(D[k], 97.5)
        ca, cb = pa.argmax(1) == y, pb.argmax(1) == y
        r["fixed"], r["broken"] = int((ca & ~cb).sum()), int((~ca & cb).sum())
        r["clearly_better"] = bool((r["d_acc"] >= RULE["min_delta_acc"] and r["d_acc_lo"] > 0)
                                   or (r["d_macro_auc"] >= RULE["min_delta_auc"] and r["d_macro_auc_lo"] > 0))
        comp.append(r)
    comp = pd.DataFrame(comp)
    comp.to_csv(os.path.join(OUT, "test_comparisons.csv"), index=False)
    json.dump({"run_at": datetime.now().isoformat(timespec="seconds"), "script_sha256": sha,
               "protocol_sha256": proto_sha, "n_train": 576, "n_test": 248, "fit_log": log,
               "minutes": round((time.time() - t0) / 60, 1)}, open(marker, "w"), indent=2)
    pd.set_option("display.width", 250)
    print(perf[["model", "n", "acc", "acc_lo", "acc_hi", "bal_acc", "bal_acc_lo", "bal_acc_hi", "macro_auc",
                "macro_auc_lo", "macro_auc_hi", "log_loss"]].round(3).to_string(index=False))
    print(); print(comp.round(3).to_string(index=False))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    {"check": check, "test": test}[sys.argv[1]]()
