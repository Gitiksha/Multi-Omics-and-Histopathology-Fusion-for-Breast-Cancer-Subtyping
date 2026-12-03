"""Exact SHAP values of the linear late fusion by data type (test patients, training patients as
background), for the primary fusion and for the fusion that keeps the PAM50 genes; and feature-level SHAP
of each dense omics model. Writes results/shap_analysis/.

Run: python pipeline/shap_analysis.py
     python pipeline/shap_analysis.py datatype   (data-type level only; NumPy)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EPS = 1e-6


class s2:
    @staticmethod
    def centred_logp(p):
        L = np.log(np.clip(p, EPS, 1.0))
        L = L - L.mean(1, keepdims=True)
        return np.where(np.isnan(L), 0.0, L)

    @staticmethod
    def outer_pred(v):
        fp = (os.path.join(HERE, "results", "slide_model_uni", "oof_B_gated_abmil_norm.npz") if v == "image"
              else os.path.join(HERE, "results", "omics_model_comparison", v, "oof_L2_dense.npz"))
        z = np.load(fp)
        p = z["proba"].astype(np.float64)
        if "available" in z.files:
            p[~z["available"].astype(bool)] = np.nan
        return p, z
R = os.path.join(HERE, "results")
OUT = os.path.join(R, "shap_analysis")
VIEWS = ["mrna_noPAM50_noProxy", "methylation", "mirna", "cnv", "mutation", "rppa", "image"]
OMICS = ["mrna_noPAM50_noProxy", "methylation", "mirna", "cnv", "mutation", "rppa"]
C = ["Basal", "Her2", "LumA", "LumB"]
VIEWS_BY_CONFIG = {"all7": VIEWS, "all7_mrnafull": ["mrna_full"] + VIEWS[1:]}


def datatype_shap(config="all7"):
    VIEWS = VIEWS_BY_CONFIG[config]
    W = pd.read_csv(os.path.join(R, "late_fusion", "weights.csv"))
    fin = W[(W.config == config) & (W.fit == "final_all576")].iloc[0]
    w = np.array([fin[v] for v in VIEWS]); b = np.array([fin["b_" + c] for c in C])
    bg = np.stack([s2.centred_logp(s2.outer_pred(v)[0]) for v in VIEWS], 1)
    t = np.load(os.path.join(R, "heldout_test", "test_predictions.npz"))
    F = np.stack([s2.centred_logp(t["proba_" + v]) for v in VIEWS], 1)
    mu = bg.mean(0)
    phi = w[None, :, None] * (F - mu[None])
    base = b + np.einsum("v,vc->c", w, mu)
    z = b + np.einsum("v,nvc->nc", w, F)
    add_err = float(np.abs(base + phi.sum(1) - z).max())
    p_ref = t["proba_" + config]; p_z = np.exp(z - z.max(1, keepdims=True)); p_z /= p_z.sum(1, keepdims=True)
    rep_err = float(np.abs(p_z - p_ref).max())
    assert add_err < 1e-9 and rep_err < 1e-3, (add_err, rep_err)
    A = np.abs(phi).mean(2)
    imp = A.mean(0)
    rows = [{"data_type": v, "mean_abs_shap": float(imp[j]), "share": float(imp[j] / imp.sum()), "weight": float(w[j])}
            for j, v in enumerate(VIEWS)]
    pred = p_ref.argmax(1)
    by = [{"predicted": c, "n": int((pred == k).sum()), **{v: float(A[pred == k, j].mean() / A[pred == k].mean(0).sum())
                                                           for j, v in enumerate(VIEWS)}} for k, c in enumerate(C)]
    return pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False), pd.DataFrame(by), add_err, rep_err


def feature_shap():
    import omics_feature_selection as s1
    import omics_model_comparison as s1b
    import heldout_test as s6
    d = s6.read(np.arange(824))
    tr, ev = np.where(d["split"] == "train")[0], np.where(d["split"] == "test")[0]
    t = np.load(os.path.join(R, "heldout_test", "test_predictions.npz"))
    out, checks = {}, {}
    for name in OMICS:
        view, rule = s1.VARIANTS[name]
        o = d["omics"][view]; a = o["avail"]
        trA, evA = tr[a[tr]], ev[a[ev]]
        prep = s1b.prepare(o["X"][trA], d["y"][trA], o["names"], rule)
        Ztr, Zev = s1b.apply(o["X"][trA], prep), s1b.apply(o["X"][evA], prep)
        clf = s1.fit_final(Ztr, d["y"][trA], s6.SEED)
        ref = t["proba_" + name][a[ev]]
        checks[name] = float(np.abs(clf.predict_proba(Zev) - ref).max())
        assert checks[name] < 1e-4, (name, checks[name])
        beta = clf.coef_
        phi = (Zev - Ztr.mean(0))[:, None, :] * beta[None]
        imp = np.abs(phi).mean((0, 1))
        names = np.array(o["names"])[prep["cols"]]
        feats = np.array(o["feats"])[prep["cols"]]
        cls_mean = np.array([Ztr[d["y"][trA] == k].mean(0) for k in range(4)])
        df = pd.DataFrame({"feature": feats, "name": names, "mean_abs_shap": imp, "share": imp / imp.sum(),
                           "highest_in": [C[k] for k in cls_mean.argmax(0)]}).sort_values("mean_abs_shap", ascending=False)
        df["rank"] = np.arange(1, len(df) + 1)
        df["cum_share"] = df.share.cumsum()
        out[name] = df
    return out, checks


def main():
    os.makedirs(OUT, exist_ok=True)
    D, B, add_err, rep_err = datatype_shap()
    D.to_csv(os.path.join(OUT, "datatype_shap_test.csv"), index=False)
    B.to_csv(os.path.join(OUT, "datatype_shap_by_predicted_subtype.csv"), index=False)
    print(D.round(4).to_string(index=False)); print(B.round(3).to_string(index=False))
    summ = {"posthoc": True, "datatype_additivity_max_err": add_err, "datatype_reproduces_proba_all7_max_err": rep_err}
    Df, Bf, add_f, rep_f = datatype_shap("all7_mrnafull")
    Df.to_csv(os.path.join(OUT, "datatype_shap_test_mrnafull.csv"), index=False)
    Bf.to_csv(os.path.join(OUT, "datatype_shap_by_predicted_subtype_mrnafull.csv"), index=False)
    print("\n== all7_mrnafull (PAM50 kept)"); print(Df.round(4).to_string(index=False)); print(Bf.round(3).to_string(index=False))
    summ.update({"mrnafull_additivity_max_err": add_f, "mrnafull_reproduces_proba_all7_mrnafull_max_err": rep_f})
    if "datatype" in sys.argv:
        json.dump(summ, open(os.path.join(OUT, "summary_datatype.json"), "w"), indent=1)
        return
    Fs, checks = feature_shap()
    summ.update({"feature_model_reproduces_stored_test_proba_max_err": checks, "top10_cum_share": {}})
    for name, df in Fs.items():
        df.to_csv(os.path.join(OUT, "feature_shap_{}.csv".format(name)), index=False)
        summ["top10_cum_share"][name] = float(df.cum_share.iloc[9])
        print("\n==", name, "top-10 share {:.2f}".format(df.cum_share.iloc[9]))
        print(df.head(10)[["rank", "name", "mean_abs_shap", "share", "highest_in"]].round(4).to_string(index=False))
    json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
