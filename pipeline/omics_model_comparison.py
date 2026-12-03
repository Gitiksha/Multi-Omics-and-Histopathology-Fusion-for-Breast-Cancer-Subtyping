"""Compare models for each omics data type on the same folds and preprocessing (median imputation,
z-score and ANOVA top-1,000, fitted inside each training fold): elastic net on the stable features,
dense L2 logistic regression, XGBoost, RealMLP (stable and dense) and TabPFN-Wide (GPU, omics_tabpfnwide.py).
Writes out-of-fold predictions to results/omics_model_comparison/.

Run: python pipeline/omics_model_comparison.py
     python pipeline/omics_model_comparison.py --export-kaggle   (fold inputs for TabPFN-Wide)
     python pipeline/omics_model_comparison.py --summarize       (comparison table)
"""
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.feature_selection import f_classif
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "pipeline"))
import omics_feature_selection as s1

OUT = os.path.join(HERE, "results", "omics_model_comparison")
S1 = os.path.join(HERE, "results", "omics_feature_selection")
KAGGLE_DIR = os.path.join(HERE, "kaggle_upload_tabpfnwide")
N_THREADS = max(1, os.cpu_count() - 1)
LOCAL_MODELS = ["L2_dense", "XGB_dense", "RealMLP_dense", "RealMLP_stable"]
ALL_MODELS = ["EN_stable"] + LOCAL_MODELS + ["TabPFNWide_dense"]
XGB_PARAMS = dict(n_estimators=2000, learning_rate=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.5,
                  tree_method="hist", early_stopping_rounds=50, eval_metric="mlogloss")
N_BOOT = 2000
RULE = {"min_delta_acc": 0.02, "min_delta_auc": 0.01}


def prepare(X, y, names, rule):
    keep = np.arange(X.shape[1])
    if rule in ("drop_pam50", "drop_pam50_and_proxies"):
        is_p50 = np.isin(names, s1.PAM50)
        if rule == "drop_pam50_and_proxies":
            Xi = np.where(np.isnan(X), np.nanmedian(X, 0), X)
            sd = Xi.std(0)
            Zc = (Xi - Xi.mean(0)) / np.where(sd > 0, sd, 1)
            r = (Zc.T @ Zc[:, is_p50]) / len(Zc)
            proxy = (np.abs(r).max(1) > s1.PARAMS["proxy_abs_r"]) & ~is_p50
            is_p50 = is_p50 | proxy
        keep = keep[~is_p50]
    Xk = X[:, keep]
    med = np.nanmedian(Xk, 0)
    Xk = np.where(np.isnan(Xk), med, Xk)
    if rule == "mutation":
        is_tmb = names[keep] == "TMB_log2"
        ok = is_tmb | ((Xk > 0).mean(0) >= s1.PARAMS["min_mutation_freq"])
        keep, Xk, med = keep[ok], Xk[:, ok], med[ok]
    sd = Xk.std(0)
    ok = sd > 0
    keep, Xk, med, sd = keep[ok], Xk[:, ok], med[ok], sd[ok]
    mu = Xk.mean(0)
    F, _ = f_classif((Xk - mu) / sd, y)
    top = np.argsort(-np.nan_to_num(F))[:min(s1.PARAMS["prefilter_k"], Xk.shape[1])]
    return {"cols": keep[top], "med": med[top], "mu": mu[top], "sd": sd[top]}


def apply(X, prep):
    return s1.transform(X, prep, np.arange(len(prep["cols"]))).astype(np.float32)


def m_l2(Ztr, ytr, Zva, seed):
    return s1.fit_final(Ztr, ytr, seed).predict_proba(Zva)


def m_xgb(Ztr, ytr, Zva, seed):
    from xgboost import XGBClassifier
    i_fit, i_es = train_test_split(np.arange(len(ytr)), test_size=0.15, stratify=ytr, random_state=seed)
    w = compute_sample_weight("balanced", ytr)
    clf = XGBClassifier(**XGB_PARAMS, n_jobs=N_THREADS, random_state=seed)
    clf.fit(Ztr[i_fit], ytr[i_fit], sample_weight=w[i_fit], eval_set=[(Ztr[i_es], ytr[i_es])],
            sample_weight_eval_set=[w[i_es]], verbose=False)
    return clf.predict_proba(Zva)


def m_realmlp(Ztr, ytr, Zva, seed):
    from pytabkit import RealMLP_TD_Classifier
    clf = RealMLP_TD_Classifier(device="cpu", random_state=seed, n_threads=N_THREADS, verbosity=0)
    return clf.fit(Ztr, ytr).predict_proba(Zva)


def fold_inputs(name):
    view, rule = s1.VARIANTS[name]
    d = s1.load_view(view)
    a = d["avail"]
    X, y, fold, names = d["X"][a], d["y"][a], d["fold"][a], d["names"]
    s1sum = json.load(open(os.path.join(S1, name, "summary.json")))
    fin = np.load(os.path.join(S1, name, "selection_final.npz"), allow_pickle=True)
    assert np.array_equal(d["feats"][prepare(X, y, names, rule)["cols"]], fin["feature"]), name + ": prefilter mismatch"
    for f in range(5):
        tr, va = np.where(fold != f)[0], np.where(fold == f)[0]
        prep = prepare(X[tr], y[tr], names, rule)
        pf = list(d["feats"][prep["cols"]])
        stable = s1sum["folds"][f]["stable_features"]
        pos = {g: i for i, g in enumerate(pf)}
        assert all(g in pos for g in stable), "{} fold {}: stable feature not in prefilter".format(name, f)
        yield {"f": f, "tr": tr, "va": va, "Ztr": apply(X[tr], prep), "Zva": apply(X[va], prep),
               "ytr": y[tr], "yva": y[va], "stable_pos": np.array([pos[g] for g in stable])}, d, a


def run_variant(name, models):
    od = os.path.join(OUT, name)
    os.makedirs(od, exist_ok=True)
    todo = [m for m in models if not os.path.exists(os.path.join(od, "oof_{}.npz".format(m)))]
    if not todo:
        print("skip (done):", name, flush=True)
        return
    print("\n=== {} | models {}".format(name, todo), flush=True)
    oof, sec, meta = {}, {m: 0.0 for m in todo}, None
    for fi, d, a in fold_inputs(name):
        if meta is None:
            meta = (d, a)
            oof = {m: np.full((len(d["y"]), 4), np.nan, np.float32) for m in todo}
        rows = np.where(a)[0][fi["va"]]
        line = []
        for m in todo:
            seed = s1.PARAMS["seed"] + fi["f"]
            t = time.time()
            if m == "L2_dense":
                p = m_l2(fi["Ztr"], fi["ytr"], fi["Zva"], seed)
            elif m == "XGB_dense":
                p = m_xgb(fi["Ztr"], fi["ytr"], fi["Zva"], seed)
            elif m == "RealMLP_dense":
                p = m_realmlp(fi["Ztr"], fi["ytr"], fi["Zva"], seed)
            elif m == "RealMLP_stable":
                s = fi["stable_pos"]
                p = m_realmlp(fi["Ztr"][:, s], fi["ytr"], fi["Zva"][:, s], seed)
            sec[m] += time.time() - t
            oof[m][rows] = p
            mm = s1.metrics(fi["yva"], p)
            line.append("{} acc {:.3f} auc {:.3f}".format(m, mm["accuracy"], mm["macro_auc"]))
        print("  fold {} | ".format(fi["f"]) + " | ".join(line), flush=True)
    d, a = meta
    for m in todo:
        np.savez_compressed(os.path.join(od, "oof_{}.npz".format(m)), patient_ids=d["pid"], y=d["y"],
                            fold=d["fold"], available=a, proba=oof[m], seconds=sec[m])


def export_kaggle():
    os.makedirs(KAGGLE_DIR, exist_ok=True)
    for name in s1.ORDER:
        arr = {}
        for fi, d, a in fold_inputs(name):
            for k in ("Ztr", "Zva", "ytr", "yva", "tr", "va"):
                arr["f{}_{}".format(fi["f"], k)] = fi[k]
        arr.update(patient_ids=d["pid"], y=d["y"], fold=d["fold"], available=a)
        np.savez_compressed(os.path.join(KAGGLE_DIR, "inputs_{}.npz".format(name)), **arr)
        print("exported", name, flush=True)


def load_oof(name, m):
    if m == "EN_stable":
        p = os.path.join(S1, name, "oof_proba.npz")
    else:
        p = os.path.join(OUT, name, "oof_{}.npz".format(m))
    return np.load(p) if os.path.exists(p) else None


def summarize():
    rng = np.random.default_rng(0)
    rows = []
    for name in s1.ORDER:
        ref = load_oof(name, "EN_stable")
        a = ref["available"].astype(bool)
        y, fold, p_ref = ref["y"][a], ref["fold"][a], ref["proba"][a]
        boot = [rng.integers(0, len(y), len(y)) for _ in range(N_BOOT)]
        for m in ALL_MODELS:
            z = load_oof(name, m)
            if z is None:
                continue
            assert np.array_equal(z["patient_ids"], ref["patient_ids"]) and np.array_equal(z["available"], ref["available"])
            p = z["proba"][a]
            pooled = s1.metrics(y, p)
            per_fold = [s1.metrics(y[fold == f], p[fold == f]) for f in range(5)]
            row = {"variant": name, "model": m, "n": int(len(y)),
                   "acc": pooled["accuracy"], "bal_acc": pooled["balanced_accuracy"],
                   "macro_f1": pooled["macro_f1"], "macro_auc": pooled["macro_auc"],
                   "acc_fold_sd": float(np.std([r["accuracy"] for r in per_fold])),
                   "seconds": float(z["seconds"]) if "seconds" in z.files else np.nan}
            if m != "EN_stable":
                d_acc, d_auc = [], []
                for b in boot:
                    if len(np.unique(y[b])) < 4:
                        continue
                    mb, rb = s1.metrics(y[b], p[b]), s1.metrics(y[b], p_ref[b])
                    d_acc.append(mb["accuracy"] - rb["accuracy"])
                    d_auc.append(mb["macro_auc"] - rb["macro_auc"])
                ref_m = s1.metrics(y, p_ref)
                row.update(d_acc=pooled["accuracy"] - ref_m["accuracy"],
                           d_acc_lo=float(np.percentile(d_acc, 2.5)), d_acc_hi=float(np.percentile(d_acc, 97.5)),
                           d_auc=pooled["macro_auc"] - ref_m["macro_auc"],
                           d_auc_lo=float(np.percentile(d_auc, 2.5)), d_auc_hi=float(np.percentile(d_auc, 97.5)))
                row["clearly_better_than_EN"] = bool(
                    (row["d_acc"] >= RULE["min_delta_acc"] and row["d_acc_lo"] > 0)
                    or (row["d_auc"] >= RULE["min_delta_auc"] and row["d_auc_lo"] > 0))
            rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(OUT, "comparison_table.csv"), index=False)
    verdict = {}
    for name, g in tab.groupby("variant", sort=False):
        better = g.loc[g.get("clearly_better_than_EN", pd.Series(False, index=g.index)).fillna(False).astype(bool), "model"].tolist()
        verdict[name] = {"models_compared": g["model"].tolist(), "clearly_better_than_EN": better,
                         "verdict": "elastic net adequate" if not better else "alternative clearly better: " + ", ".join(better)}
    with open(os.path.join(OUT, "verdict.json"), "w") as fh:
        json.dump({"rule": RULE, "n_bootstrap": N_BOOT, "per_variant": verdict}, fh, indent=2)
    pd.set_option("display.width", 220)
    show = ["variant", "model", "acc", "macro_f1", "macro_auc", "d_acc", "d_acc_lo", "d_acc_hi", "d_auc", "d_auc_lo",
            "d_auc_hi", "clearly_better_than_EN"]
    print(tab[[c for c in show if c in tab]].round(3).to_string(index=False))
    for k, v in verdict.items():
        print("{:22s} {}".format(k, v["verdict"]))


def main():
    os.makedirs(OUT, exist_ok=True)
    warnings.filterwarnings("ignore")
    torch.set_num_threads(N_THREADS)
    if "--export-kaggle" in sys.argv:
        export_kaggle()
        return
    if "--summarize" not in sys.argv:
        with open(os.path.join(OUT, "run_config.json"), "w") as fh:
            import sklearn, xgboost, pytabkit
            json.dump({"models": ALL_MODELS, "xgb_params": XGB_PARAMS, "decision_rule": RULE, "n_bootstrap": N_BOOT,
                       "step1_params": s1.PARAMS, "n_threads": N_THREADS,
                       "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "torch": torch.__version__,
                                    "sklearn": sklearn.__version__, "xgboost": xgboost.__version__,
                                    "pytabkit": getattr(pytabkit, "__version__", "1.8.0")}}, fh, indent=2)
        for name in s1.ORDER:
            run_variant(name, LOCAL_MODELS)
    summarize()


if __name__ == "__main__":
    main()
