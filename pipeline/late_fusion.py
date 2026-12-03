"""Late fusion of the seven data types with nested cross-validation: one non-negative weight per data type
and one intercept per class on centred log-probabilities, class-balanced; a missing data type
contributes zero. Base models are refitted inside each outer fold, the fusion is fitted on inner
predictions only, configurations are compared with the paired bootstrap, and the final weights are
fitted on all training predictions. Writes results/late_fusion/.

Run: python pipeline/late_fusion.py --inner
     python pipeline/late_fusion.py --import-image <folder with the nested slide predictions>
     python pipeline/late_fusion.py --fuse
"""
import glob
import json
import os
import shutil
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "pipeline"))
import omics_feature_selection as s1
import omics_model_comparison as s1b

OUT = os.path.join(HERE, "results", "late_fusion")
INNER = os.path.join(OUT, "inner")
OMICS = ["mrna_noPAM50_noProxy", "methylation", "mirna", "cnv", "mutation", "rppa", "mrna_full"]
IMAGE_OOF = os.path.join(HERE, "results", "slide_model_uni", "oof_B_gated_abmil_norm.npz")
CONFIGS = {
    "all7": ["mrna_noPAM50_noProxy", "methylation", "mirna", "cnv", "mutation", "rppa", "image"],
    "omics6": ["mrna_noPAM50_noProxy", "methylation", "mirna", "cnv", "mutation", "rppa"],
    "all7_mrnafull": ["mrna_full", "methylation", "mirna", "cnv", "mutation", "rppa", "image"],
    "noMrna_all6": ["methylation", "mirna", "cnv", "mutation", "rppa", "image"],
}
EQUAL = {"all7_equal": "all7"}
PRIMARY, REFERENCE = "all7", "mrna_noPAM50_noProxy"
COMPARISONS = [("all7", "mrna_noPAM50_noProxy"), ("all7", "omics6"), ("all7", "all7_equal"),
               ("omics6", "mrna_noPAM50_noProxy"), ("noMrna_all6", "mrna_noPAM50_noProxy")]
N_BOOT = 2000
RULE = s1b.RULE
EPS = 1e-6


def inner_fits(name):
    od = os.path.join(INNER, name)
    os.makedirs(od, exist_ok=True)
    view, rule = s1.VARIANTS[name]
    d = s1.load_view(view)
    a = d["avail"]
    X, y, fold, names = d["X"][a], d["y"][a], d["fold"][a], d["names"]
    rows_a = np.where(a)[0]

    chk = os.path.join(od, "repro_outer0.json")
    if not os.path.exists(chk):
        tr, va = np.where(fold != 0)[0], np.where(fold == 0)[0]
        prep = s1b.prepare(X[tr], y[tr], names, rule)
        p = s1b.m_l2(s1b.apply(X[tr], prep), y[tr], s1b.apply(X[va], prep), s1.PARAMS["seed"] + 0)
        ref = np.load(os.path.join(HERE, "results", "omics_model_comparison", name, "oof_L2_dense.npz"))["proba"][rows_a[va]]
        r = {"max_abs_diff": float(np.abs(p - ref).max()), "argmax_agreement": float((p.argmax(1) == ref.argmax(1)).mean())}
        json.dump(r, open(chk, "w"), indent=2)
        print("  {} repro outer fold 0: {}".format(name, r), flush=True)

    for k in range(5):
        dst = os.path.join(od, "inner_outer{}.npz".format(k))
        if os.path.exists(dst):
            continue
        t = time.time()
        proba = np.full((len(d["y"]), 4), np.nan, np.float32)
        for j in range(5):
            if j == k:
                continue
            tr = np.where((fold != k) & (fold != j))[0]
            va = np.where(fold == j)[0]
            prep = s1b.prepare(X[tr], y[tr], names, rule)
            proba[rows_a[va]] = s1b.m_l2(s1b.apply(X[tr], prep), y[tr], s1b.apply(X[va], prep),
                                         s1.PARAMS["seed"] + 100 + 10 * k + j)
        np.savez_compressed(dst, outer=k, proba=proba, patient_ids=d["pid"], y=d["y"], fold=d["fold"], available=a)
        acc = (proba[np.where(a & (d["fold"] != k))[0]].argmax(1) == d["y"][a & (d["fold"] != k)]).mean()
        print("  {} outer {} done | inner acc {:.3f} | {:.0f}s".format(name, k, acc, time.time() - t), flush=True)


def import_image(src):
    ref = np.load(IMAGE_OOF)
    od = os.path.join(INNER, "image")
    os.makedirs(od, exist_ok=True)
    files = sorted(glob.glob(os.path.join(src, "**", "inner_outer*.npz"), recursive=True))
    assert len(files) == 5, "expected 5 inner_outer*.npz, found {}".format(len(files))
    for fp in files:
        z = np.load(fp, allow_pickle=False)
        k = int(z["outer"])
        assert np.array_equal(z["patient_ids"], ref["patient_ids"]) and np.array_equal(z["fold"], ref["fold"])
        assert np.array_equal(z["y"], ref["y"])
        p, f = z["proba"], z["fold"]
        assert np.isnan(p[f == k]).all() and not np.isnan(p[f != k]).any(), "NaN pattern wrong, outer {}".format(k)
        assert np.allclose(p[f != k].sum(1), 1, atol=1e-3)
        np.savez_compressed(os.path.join(od, "inner_outer{}.npz".format(k)), outer=k, proba=p,
                            patient_ids=z["patient_ids"], y=z["y"], fold=f, available=np.ones(len(f), bool))
        acc = (p[f != k].argmax(1) == z["y"][f != k]).mean()
        print("  image outer {} | inner acc {:.3f}".format(k, acc))
    rp = glob.glob(os.path.join(src, "**", "repro_fold0.json"), recursive=True)
    if rp:
        shutil.copy(rp[0], os.path.join(od, "repro_fold0.json"))
        print("  image reproduction check:", json.load(open(rp[0])))


def centred_logp(p):
    L = np.log(np.clip(p, EPS, 1.0))
    L = L - L.mean(1, keepdims=True)
    return np.where(np.isnan(L), 0.0, L)


def fit_meta(F, y):
    n, V, C = F.shape
    Y = np.eye(C)[y]
    sw = (n / (C * np.bincount(y, minlength=C)))[y]
    sw = sw / sw.sum()

    def f(theta):
        w, b = theta[:V], theta[V:]
        s = b + np.einsum("nvc,v->nc", F, w)
        s = s - s.max(1, keepdims=True)
        logP = s - np.log(np.exp(s).sum(1, keepdims=True))
        loss = -(sw * (Y * logP).sum(1)).sum()
        G = (np.exp(logP) - Y) * sw[:, None]
        return loss, np.concatenate([np.einsum("nc,nvc->v", G, F), G.sum(0)])

    theta0 = np.concatenate([np.ones(V), np.zeros(C)])
    res = minimize(f, theta0, jac=True, method="L-BFGS-B", bounds=[(0, None)] * V + [(None, None)] * C)
    return res.x[:V], res.x[V:], bool(res.success)


def predict_meta(F, w, b):
    s = b + np.einsum("nvc,v->nc", F, w)
    s = s - s.max(1, keepdims=True)
    P = np.exp(s)
    return P / P.sum(1, keepdims=True)


def outer_pred(v):
    fp = IMAGE_OOF if v == "image" else os.path.join(HERE, "results", "omics_model_comparison", v, "oof_L2_dense.npz")
    z = np.load(fp)
    p = z["proba"].astype(np.float64)
    if "available" in z.files:
        p[~z["available"].astype(bool)] = np.nan
    return p, z


def inner_pred(v, k):
    z = np.load(os.path.join(INNER, v, "inner_outer{}.npz".format(k)))
    p = z["proba"].astype(np.float64)
    p[~z["available"].astype(bool)] = np.nan
    return p


def fuse():
    ref_p, ref_z = outer_pred(REFERENCE)
    pid, y, fold = ref_z["patient_ids"], ref_z["y"].astype(int), ref_z["fold"].astype(int)
    views = sorted({v for c in CONFIGS.values() for v in c})
    outer = {}
    for v in views:
        p, z = outer_pred(v)
        assert np.array_equal(z["patient_ids"], pid) and np.array_equal(z["fold"], fold) and np.array_equal(z["y"], y), v
        outer[v] = p
    preds, weights = {}, []
    for cname, vs in CONFIGS.items():
        P = np.zeros((len(y), 4))
        for k in range(5):
            tr, te = fold != k, fold == k
            Fin = np.stack([centred_logp(inner_pred(v, k)) for v in vs], 1)
            assert not np.isnan(Fin[tr]).any()
            w, b, ok = fit_meta(Fin[tr], y[tr])
            Fout = np.stack([centred_logp(outer[v]) for v in vs], 1)
            P[te] = predict_meta(Fout[te], w, b)
            weights.append({"config": cname, "fit": "outer_fold_{}".format(k), "converged": ok,
                            **dict(zip(vs, w.round(4))), **{"b_" + c: x for c, x in zip(s1.CLASSES, b.round(4))}})
        Fall = np.stack([centred_logp(outer[v]) for v in vs], 1)
        w, b, ok = fit_meta(Fall, y)
        weights.append({"config": cname, "fit": "final_all576", "converged": ok,
                        **dict(zip(vs, w.round(4))), **{"b_" + c: x for c, x in zip(s1.CLASSES, b.round(4))}})
        preds[cname] = P
    for ename, base in EQUAL.items():
        Fall = np.stack([centred_logp(outer[v]) for v in CONFIGS[base]], 1)
        preds[ename] = predict_meta(Fall, np.ones(Fall.shape[1]), np.zeros(4))
    for v in views:
        preds[v] = outer[v]

    rows = []
    for name, P in preds.items():
        m = ~np.isnan(P).any(1)
        pooled = s1.metrics(y[m], P[m])
        per_fold = [s1.metrics(y[m & (fold == f)], P[m & (fold == f)]) for f in range(5)]
        rows.append({"model": name, "kind": "fusion" if name in CONFIGS or name in EQUAL else "single view",
                     "n": int(m.sum()), "acc": pooled["accuracy"], "bal_acc": pooled["balanced_accuracy"],
                     "macro_f1": pooled["macro_f1"], "macro_auc": pooled["macro_auc"],
                     "acc_fold_mean": float(np.mean([r["accuracy"] for r in per_fold])),
                     "acc_fold_sd": float(np.std([r["accuracy"] for r in per_fold])),
                     **{"recall_" + c: pooled["per_class_recall"][c] for c in s1.CLASSES}})
        np.savez_compressed(os.path.join(OUT, "oof_{}.npz".format(name)), patient_ids=pid, y=y, fold=fold, proba=P)
    tab = pd.DataFrame(rows)

    rng = np.random.default_rng(0)
    boot = [rng.integers(0, len(y), len(y)) for _ in range(N_BOOT)]
    comp = []
    for a_name, b_name in COMPARISONS:
        pa, pb = preds[a_name], preds[b_name]
        assert not np.isnan(pa).any() and not np.isnan(pb).any()
        da, du = [], []
        for bi in boot:
            ma, mb = s1.metrics(y[bi], pa[bi]), s1.metrics(y[bi], pb[bi])
            da.append(ma["accuracy"] - mb["accuracy"]); du.append(ma["macro_auc"] - mb["macro_auc"])
        A, B = s1.metrics(y, pa), s1.metrics(y, pb)
        r = {"model": a_name, "vs": b_name, "d_acc": A["accuracy"] - B["accuracy"],
             "d_acc_lo": float(np.percentile(da, 2.5)), "d_acc_hi": float(np.percentile(da, 97.5)),
             "d_bal_acc": A["balanced_accuracy"] - B["balanced_accuracy"],
             "d_macro_f1": A["macro_f1"] - B["macro_f1"],
             "d_auc": A["macro_auc"] - B["macro_auc"],
             "d_auc_lo": float(np.percentile(du, 2.5)), "d_auc_hi": float(np.percentile(du, 97.5))}
        r["clearly_better"] = bool((r["d_acc"] >= RULE["min_delta_acc"] and r["d_acc_lo"] > 0)
                                   or (r["d_auc"] >= RULE["min_delta_auc"] and r["d_auc_lo"] > 0))
        comp.append(r)
    comp = pd.DataFrame(comp)
    wt = pd.DataFrame(weights)

    tab.to_csv(os.path.join(OUT, "performance_table.csv"), index=False)
    comp.to_csv(os.path.join(OUT, "comparisons.csv"), index=False)
    wt.to_csv(os.path.join(OUT, "weights.csv"), index=False)
    primary = comp[(comp["model"] == PRIMARY) & (comp["vs"] == REFERENCE)].iloc[0]
    verdict = {"rule": RULE, "n_bootstrap": N_BOOT, "primary": PRIMARY, "reference": REFERENCE,
               "primary_clearly_better": bool(primary["clearly_better"]),
               "comparisons": comp.round(4).to_dict("records")}
    json.dump(verdict, open(os.path.join(OUT, "verdict.json"), "w"), indent=2)

    pd.set_option("display.width", 220)
    print(tab.round(3).to_string(index=False))
    print()
    print(comp.round(3).to_string(index=False))
    print()
    print(wt.round(3).to_string(index=False))


def main():
    os.makedirs(INNER, exist_ok=True)
    warnings.filterwarnings("ignore")
    if "--inner" in sys.argv:
        json.dump({"omics_views": OMICS, "configs": CONFIGS, "equal": EQUAL, "primary": PRIMARY,
                   "reference": REFERENCE, "comparisons": COMPARISONS, "rule": RULE, "n_bootstrap": N_BOOT,
                   "inner_seed": "PARAMS.seed + 100 + 10*outer + inner", "image_oof": IMAGE_OOF,
                   "step1_params": s1.PARAMS}, open(os.path.join(OUT, "run_config.json"), "w"), indent=2)
        for name in OMICS:
            print("=== inner fits:", name, flush=True)
            inner_fits(name)
    if "--import-image" in sys.argv:
        import_image(sys.argv[sys.argv.index("--import-image") + 1])
    if "--fuse" in sys.argv:
        fuse()


if __name__ == "__main__":
    main()
