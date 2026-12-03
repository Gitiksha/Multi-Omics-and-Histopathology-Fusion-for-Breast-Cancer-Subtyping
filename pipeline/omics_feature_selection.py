"""Biomarker discovery for each omics data type on the 576 training patients: decoy-calibrated
elastic-net stability selection, inside each of the 5 CV folds and once on all training patients.
mRNA is run with all genes, without the PAM50 genes, and without the PAM50 genes and their correlated
proxies. Writes results/omics_feature_selection/.

Run: python pipeline/omics_feature_selection.py [variant ...]
"""
import json
import os
import sys
import time
import warnings
from datetime import datetime

import h5py
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H5 = os.path.join(HERE, "out", "dataset_v2.h5")
GENE_MAP = os.path.join(HERE, "out", "gene_id_to_name.csv")
OUT = os.path.join(HERE, "results", "omics_feature_selection")
CLASSES = ["Basal", "Her2", "LumA", "LumB"]

PARAMS = {
    "seed": 42,
    "prefilter_k": 1000,
    "n_subsamples": 100,
    "subsample_fraction": 0.5,
    "l1_ratio": 0.5,
    "C_grid": [0.005, 0.01, 0.02, 0.05],
    "threshold_grid": [round(0.5 + 0.05 * i, 2) for i in range(10)],
    "target_fdp": 0.10,
    "fallback_threshold": 0.95,
    "min_mutation_freq": 0.01,
    "proxy_abs_r": 0.8,
    "final_model_Cs": np.logspace(-3, 2, 10).round(6).tolist(),
    "saga_max_iter": 1000,
    "saga_tol": 1e-3,
}

PAM50 = ("ACTR3B ANLN BAG1 BCL2 BIRC5 BLVRA CCNB1 CCNE1 CDC20 CDC6 CDH3 CENPF CEP55 CXXC5 EGFR "
         "ERBB2 ESR1 EXO1 FGFR4 FOXA1 FOXC1 GPR160 GRB7 KIF2C KRT14 KRT17 KRT5 MAPT MDM2 MELK MIA "
         "MKI67 MLPH MMP11 MYBL2 MYC NAT1 NDC80 NUF2 ORC6 PGR PHGDH PTTG1 RRM2 SFRP1 SLC39A6 TMEM45B "
         "TYMS UBE2C UBE2T").split()

VARIANTS = {
    "mrna_full": ("mrna", None),
    "mrna_noPAM50": ("mrna", "drop_pam50"),
    "mrna_noPAM50_noProxy": ("mrna", "drop_pam50_and_proxies"),
    "methylation": ("methylation", None),
    "mirna": ("mirna", None),
    "cnv": ("cnv", None),
    "mutation": ("mutation", "mutation"),
    "rppa": ("rppa", None),
}
ORDER = ["rppa", "mirna", "mutation", "mrna_full", "mrna_noPAM50", "mrna_noPAM50_noProxy",
         "methylation", "cnv"]


def load_view(view):
    with h5py.File(H5, "r") as h:
        split = np.array([x.decode() for x in h["split"][:]])
        tr = np.where(split == "train")[0]
        g = h["omics"][view]
        X = g["X"][:][tr].astype(np.float32)
        avail = g["available"][:].astype(bool)[tr]
        feats = np.array([f.decode() for f in g["features"][:]])
        d = {"pid": np.array([x.decode() for x in h["patient_ids"][:]])[tr],
             "y": h["labels"][:].astype(np.int64)[tr], "fold": h["cv_fold"][:].astype(int)[tr]}
    names = feats.copy()
    if view in ("mrna", "cnv"):
        gm = pd.read_csv(GENE_MAP).set_index("gene_id")["gene_name"]
        names = np.array([gm.get(f, f) for f in feats])
    d.update(X=X, avail=avail, feats=feats, names=names)
    return d


def _subsample_fit(Z, y, idx, Cs, l1, max_iter, tol, seed):
    sel = np.zeros((len(Cs), Z.shape[1]), dtype=bool)
    n_warn = 0
    lr = LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=l1, C=Cs[0], max_iter=max_iter,
                            tol=tol, class_weight="balanced", warm_start=True, random_state=seed)
    for k, C in enumerate(Cs):
        lr.set_params(C=C)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            lr.fit(Z[idx], y[idx])
            n_warn += sum(issubclass(x.category, ConvergenceWarning) for x in w)
        sel[k] = np.abs(lr.coef_).max(0) > 1e-10
    return sel, n_warn


def select_features(X, y, names, rule, seed, n_jobs):
    rng = np.random.default_rng(seed)
    info = {"n_input": int(X.shape[1])}
    keep = np.arange(X.shape[1])

    if rule in ("drop_pam50", "drop_pam50_and_proxies"):
        is_p50 = np.isin(names, PAM50)
        info["n_pam50_removed"] = int(is_p50.sum())
        if rule == "drop_pam50_and_proxies":
            Xi = np.where(np.isnan(X), np.nanmedian(X, 0), X)
            sd = Xi.std(0)
            Zc = (Xi - Xi.mean(0)) / np.where(sd > 0, sd, 1)
            r = (Zc.T @ Zc[:, is_p50]) / len(Zc)
            proxy = (np.abs(r).max(1) > PARAMS["proxy_abs_r"]) & ~is_p50
            info["n_proxies_removed"] = int(proxy.sum())
            info["proxies_removed"] = sorted(names[proxy].tolist())
            is_p50 = is_p50 | proxy
        keep = keep[~is_p50]

    Xk = X[:, keep]
    med = np.nanmedian(Xk, 0)
    Xk = np.where(np.isnan(Xk), med, Xk)
    if rule == "mutation":
        is_tmb = names[keep] == "TMB_log2"
        freq = (Xk > 0).mean(0)
        ok = is_tmb | (freq >= PARAMS["min_mutation_freq"])
        info["n_removed_rare_mutation"] = int((~ok).sum())
        keep, Xk, med = keep[ok], Xk[:, ok], med[ok]
    sd = Xk.std(0)
    ok = sd > 0
    info["n_removed_constant"] = int((~ok).sum())
    keep, Xk, med, sd = keep[ok], Xk[:, ok], med[ok], sd[ok]
    mu = Xk.mean(0)
    Z = (Xk - mu) / sd

    F, p = f_classif(Z, y)
    F = np.nan_to_num(F)
    K = min(PARAMS["prefilter_k"], Z.shape[1])
    top = np.argsort(-F)[:K]
    info["n_after_cleaning"] = int(Z.shape[1])
    info["n_prefiltered"] = int(K)
    Zp = Z[:, top]
    D = np.column_stack([rng.permutation(Zp[:, j]) for j in range(K)])
    ZZ = np.hstack([Zp, D]).astype(np.float64)

    sss = StratifiedShuffleSplit(n_splits=PARAMS["n_subsamples"], train_size=PARAMS["subsample_fraction"],
                                 random_state=seed)
    jobs = [delayed(_subsample_fit)(ZZ, y, idx, PARAMS["C_grid"], PARAMS["l1_ratio"], PARAMS["saga_max_iter"],
                                    PARAMS["saga_tol"], seed + b)
            for b, (idx, _) in enumerate(sss.split(ZZ, y))]
    res = Parallel(n_jobs=n_jobs)(jobs)
    S = np.stack([r[0] for r in res])
    info["convergence_warnings"] = int(sum(r[1] for r in res))
    freq_C = S.mean(0)
    freq = freq_C.max(0)
    f_real, f_dec = freq[:K], freq[K:]

    fdp = {}
    t_star = None
    for t in PARAMS["threshold_grid"]:
        n_r, n_d = int((f_real >= t).sum()), int((f_dec >= t).sum())
        fdp[str(t)] = {"n_real": n_r, "n_decoy": n_d, "fdp_hat": n_d / max(1, n_r)}
        if t_star is None and n_r > 0 and n_d / n_r <= PARAMS["target_fdp"]:
            t_star = t
    info["threshold_flag"] = "ok" if t_star is not None else "no threshold met target FDP; used fallback"
    if t_star is None:
        t_star = PARAMS["fallback_threshold"]
    stable = np.where(f_real >= t_star)[0]
    if len(stable) == 0:
        stable = np.argsort(-f_real)[:5]
        info["threshold_flag"] += "; no feature reached t*, kept top 5 by frequency"
    info.update(t_star=t_star, fdp_curve=fdp, n_stable=int(len(stable)),
                fdp_at_t_star=fdp.get(str(t_star), {}).get("fdp_hat"))
    return {"info": info, "cols": keep[top],
            "freq_real": f_real, "freq_decoy": f_dec, "freq_by_C": freq_C[:, :K], "F": F[top],
            "stable": stable, "mu": mu[top], "sd": sd[top], "med": med[top]}


def transform(X, sel, which):
    c = sel["cols"][which]
    Xc = X[:, c]
    Xc = np.where(np.isnan(Xc), sel["med"][which], Xc)
    return (Xc - sel["mu"][which]) / sel["sd"][which]


def fit_final(Z, y, seed):
    return LogisticRegressionCV(Cs=PARAMS["final_model_Cs"], cv=3, penalty="l2", class_weight="balanced",
                                scoring="neg_log_loss", max_iter=5000, random_state=seed).fit(Z, y)


def metrics(y, p):
    pred = p.argmax(1)
    present = np.unique(y)
    return {"accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro"),
            "macro_auc": roc_auc_score(y, p, multi_class="ovr", average="macro", labels=list(range(4)))
            if len(present) == 4 else float("nan"),
            "per_class_recall": dict(zip(CLASSES, (confusion_matrix(y, pred, labels=range(4)).diagonal()
                                                   / np.maximum(1, np.bincount(y, minlength=4))).round(4).tolist()))}


def _fdp(x):
    return float("nan") if x is None else x


def run_variant(name, n_jobs):
    view, rule = VARIANTS[name]
    od = os.path.join(OUT, name)
    os.makedirs(od, exist_ok=True)
    t0 = time.time()
    d = load_view(view)
    a = d["avail"]
    X, y, fold, names = d["X"][a], d["y"][a], d["fold"][a], d["names"]
    print("\n=== {} | view={} | patients {} | features {}".format(name, view, len(y), X.shape[1]), flush=True)

    oof = np.full((len(d["y"]), 4), np.nan, np.float32)
    fold_rows, fold_sets = [], {}
    for f in range(5):
        tr, va = np.where(fold != f)[0], np.where(fold == f)[0]
        t1 = time.time()
        sel = select_features(X[tr], y[tr], names, rule, PARAMS["seed"] + f, n_jobs)
        Ztr, Zva = transform(X[tr], sel, sel["stable"]), transform(X[va], sel, sel["stable"])
        clf = fit_final(Ztr, y[tr], PARAMS["seed"] + f)
        p = clf.predict_proba(Zva)
        oof[np.where(a)[0][va]] = p
        m = metrics(y[va], p)
        feats = d["feats"][sel["cols"][sel["stable"]]].tolist()
        fold_sets[f] = set(feats)
        fold_rows.append({"fold": f, **{k: sel["info"][k] for k in sel["info"] if k not in ("fdp_curve", "proxies_removed")},
                          "fdp_curve": sel["info"]["fdp_curve"], **m, "stable_features": feats})
        print("  fold {} | stable {:4d} (t*={:.2f}, FDP {:.3f}) | acc {:.3f} mF1 {:.3f} mAUC {:.3f} | {:.0f}s".format(
            f, sel["info"]["n_stable"], sel["info"]["t_star"], _fdp(sel["info"]["fdp_at_t_star"]),
            m["accuracy"], m["macro_f1"], m["macro_auc"], time.time() - t1), flush=True)

    t1 = time.time()
    sel = select_features(X, y, names, rule, PARAMS["seed"] + 100, n_jobs)
    Zs = transform(X, sel, sel["stable"])
    clf = fit_final(Zs, y, PARAMS["seed"] + 100)
    coef = np.zeros((len(sel["cols"]), 4))
    coef[sel["stable"]] = clf.coef_.T
    raw = X[:, sel["cols"]]
    class_means = np.stack([np.nanmean(raw[y == c], 0) for c in range(4)], 1)
    tab = pd.DataFrame({
        "feature": d["feats"][sel["cols"]], "name": names[sel["cols"]],
        "selection_frequency": sel["freq_real"].round(3),
        "stable_final": np.isin(np.arange(len(sel["cols"])), sel["stable"]),
        "n_cv_folds_stable": [sum(f_ in s for s in fold_sets.values()) for f_ in d["feats"][sel["cols"]]],
        "anova_F": sel["F"].round(2),
        **{"coef_" + c: coef[:, k].round(4) for k, c in enumerate(CLASSES)},
        **{"mean_" + c: class_means[:, k].round(4) for k, c in enumerate(CLASSES)},
    })
    tab["highest_in"] = [CLASSES[k] for k in np.nanargmax(class_means, 1)]
    tab["pushes_toward"] = np.where(tab["stable_final"], [CLASSES[k] for k in coef.argmax(1)], "")
    if view == "mrna":
        tab["is_pam50"] = tab["name"].isin(PAM50)
    tab = tab.sort_values(["stable_final", "selection_frequency", "anova_F"], ascending=False)
    tab.to_csv(os.path.join(od, "biomarkers.csv"), index=False)
    np.savez_compressed(os.path.join(od, "selection_final.npz"), freq_real=sel["freq_real"], freq_decoy=sel["freq_decoy"],
                        freq_by_C=sel["freq_by_C"], feature=d["feats"][sel["cols"]], name=names[sel["cols"]])
    np.savez_compressed(os.path.join(od, "oof_proba.npz"), patient_ids=d["pid"], y=d["y"], fold=d["fold"],
                        available=a, proba=oof)
    plot_stability(sel, names, d["feats"], name, od)

    agg = {k: [float(np.nanmean([r[k] for r in fold_rows])), float(np.nanstd([r[k] for r in fold_rows]))]
           for k in ("accuracy", "balanced_accuracy", "macro_f1", "macro_auc")}
    pooled = metrics(d["y"][a], oof[a])
    inter = set.intersection(*fold_sets.values()) if fold_sets else set()
    union = set.union(*fold_sets.values()) if fold_sets else set()
    summary = {
        "variant": name, "view": view, "rule": rule, "n_patients": int(len(y)),
        "class_counts": dict(zip(CLASSES, np.bincount(y, minlength=4).tolist())),
        "cv_mean_sd": agg, "cv_pooled_oof": pooled,
        "cv_confusion_oof": confusion_matrix(d["y"][a], oof[a].argmax(1), labels=range(4)).tolist(),
        "cv_stable_set_sizes": [r["n_stable"] for r in fold_rows],
        "cv_stable_overlap": {"in_all_5_folds": len(inter), "in_any_fold": len(union),
                              "mean_pairwise_jaccard": float(np.mean([len(fold_sets[i] & fold_sets[j]) / max(1, len(fold_sets[i] | fold_sets[j]))
                                                                      for i in range(5) for j in range(i + 1, 5)]))},
        "final": {**{k: v for k, v in sel["info"].items() if k != "proxies_removed"},
                  "n_stable_in_ge3_cv_folds": int((tab["stable_final"] & (tab["n_cv_folds_stable"] >= 3)).sum())},
        "folds": fold_rows, "seconds": round(time.time() - t0, 1),
    }
    if "proxies_removed" in sel["info"]:
        pd.Series(sel["info"]["proxies_removed"], name="proxy_gene").to_csv(os.path.join(od, "proxies_removed_final.csv"), index=False)
    with open(os.path.join(od, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=float)
    print("  FINAL | stable {} (t*={:.2f}, FDP {:.3f}) | CV acc {:.3f}±{:.3f} mF1 {:.3f}±{:.3f} mAUC {:.3f}±{:.3f} | {:.1f} min".format(
        sel["info"]["n_stable"], sel["info"]["t_star"], _fdp(sel["info"]["fdp_at_t_star"]),
        *agg["accuracy"], *agg["macro_f1"], *agg["macro_auc"], (time.time() - t0) / 60), flush=True)
    return summary


def plot_stability(sel, names, feats, title, od):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fr, fd = sel["freq_real"], sel["freq_decoy"]
    o = np.argsort(-fr)[:40]
    fig, ax = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [3, 1]})
    lab = [str(names[sel["cols"][i]]) for i in o]
    col = ["#1f6fb2" if i in set(sel["stable"]) else "#9db8d2" for i in o]
    ax[0].bar(range(len(o)), fr[o], color=col)
    ax[0].axhline(sel["info"]["t_star"], color="#c0392b", ls="--", lw=1, label="t* = {:.2f}".format(sel["info"]["t_star"]))
    ax[0].axhline(np.max(fd), color="#7f8c8d", ls=":", lw=1, label="max decoy = {:.2f}".format(np.max(fd)))
    ax[0].set_xticks(range(len(o)))
    ax[0].set_xticklabels(lab, rotation=90, fontsize=7)
    ax[0].set_ylabel("selection frequency (max over C)")
    ax[0].set_ylim(0, 1.02)
    ax[0].set_title("{}: top 40 features (dark = stable)".format(title))
    ax[0].legend(fontsize=8)
    bins = np.linspace(0, 1, 21)
    ax[1].hist(fr, bins=bins, alpha=0.7, label="real", color="#1f6fb2")
    ax[1].hist(fd, bins=bins, alpha=0.7, label="decoy", color="#7f8c8d")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("selection frequency")
    ax[1].set_title("real vs decoy")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(od, "stability.png"), dpi=130)
    plt.close(fig)


def main():
    todo = sys.argv[1:] or ORDER
    os.makedirs(OUT, exist_ok=True)
    n_jobs = max(1, (os.cpu_count() or 2) - 1)
    with open(os.path.join(OUT, "run_config.json"), "w") as fh:
        json.dump({"started": datetime.now().isoformat(timespec="seconds"), "params": PARAMS, "pam50_genes": PAM50,
                   "variants": {k: list(v) for k, v in VARIANTS.items()}, "n_jobs": n_jobs,
                   "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                                "sklearn": sklearn.__version__, "h5py": h5py.__version__}}, fh, indent=2)
    for name in todo:
        if os.path.exists(os.path.join(OUT, name, "summary.json")):
            print("skip (done):", name)
            continue
        run_variant(name, n_jobs)
    rows = []
    for name in ORDER:
        p = os.path.join(OUT, name, "summary.json")
        if os.path.exists(p):
            s = json.load(open(p))
            rows.append({"variant": name, "patients": s["n_patients"], "features_in": s["final"]["n_input"],
                         "stable_final": s["final"]["n_stable"], "t_star": s["final"]["t_star"],
                         "fdp_final": s["final"]["fdp_at_t_star"], "acc": s["cv_mean_sd"]["accuracy"][0],
                         "acc_sd": s["cv_mean_sd"]["accuracy"][1], "macro_f1": s["cv_mean_sd"]["macro_f1"][0],
                         "macro_auc": s["cv_mean_sd"]["macro_auc"][0],
                         "jaccard_folds": s["cv_stable_overlap"]["mean_pairwise_jaccard"]})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "summary_table.csv"), index=False)
    print("\n", pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
