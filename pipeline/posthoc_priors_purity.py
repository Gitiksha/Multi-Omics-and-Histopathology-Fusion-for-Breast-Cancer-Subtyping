"""Post hoc analyses. A: rebalanced mRNA control, which can shift class priors but sees no other data.
B: tumour purity (ABSOLUTE): purity by subtype, the miRNA target analysis repeated with purity
adjustment, and purity versus test errors. Writes results/posthoc_priors_purity/.

Run: python pipeline/posthoc_priors_purity.py <path to TCGA_mastercalls.abs_tables_JSedit.fixed.txt>
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, kruskal, mannwhitneyu, rankdata
from scipy.stats import t as tdist

import omics_feature_selection as s1
import late_fusion as s2
import cross_omics_links as s3
import pathway_enrichment as s4
import mirna_targets as s4b

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(HERE, "results")
OUT = os.path.join(R, "posthoc_priors_purity")
CLASSES = s1.CLASSES
RULE = {"min_delta_acc": 0.02, "min_delta_auc": 0.01}
N_BOOT = 2000
FDR = 0.05


def paired(y, pa, pb, boot):
    D = {"acc": [], "bal_acc": [], "macro_auc": []}
    for b in boot:
        ma, mb = s1.metrics(y[b], pa[b]), s1.metrics(y[b], pb[b])
        D["acc"].append(ma["accuracy"] - mb["accuracy"])
        D["bal_acc"].append(ma["balanced_accuracy"] - mb["balanced_accuracy"])
        D["macro_auc"].append(ma["macro_auc"] - mb["macro_auc"])
    A, B = s1.metrics(y, pa), s1.metrics(y, pb)
    r = {}
    for k, mk in (("acc", "accuracy"), ("bal_acc", "balanced_accuracy"), ("macro_auc", "macro_auc")):
        r["d_" + k] = A[mk] - B[mk]
        r["d_" + k + "_lo"], r["d_" + k + "_hi"] = np.percentile(D[k], 2.5), np.percentile(D[k], 97.5)
    ca, cb = pa.argmax(1) == y, pb.argmax(1) == y
    r["fixed"], r["broken"] = int((ca & ~cb).sum()), int((~ca & cb).sum())
    r["clearly_better"] = bool((r["d_acc"] >= RULE["min_delta_acc"] and r["d_acc_lo"] > 0)
                               or (r["d_macro_auc"] >= RULE["min_delta_auc"] and r["d_macro_auc_lo"] > 0))
    return r


def summary_row(name, split, y, p):
    m = s1.metrics(y, p)
    return {"model": name, "split": split, "n": len(y), "acc": m["accuracy"], "bal_acc": m["balanced_accuracy"],
            "macro_f1": m["macro_f1"], "macro_auc": m["macro_auc"],
            **{"recall_" + c: m["per_class_recall"][c] for c in CLASSES}}


def rebalanced_mrna():
    v = "mrna_noPAM50_noProxy"
    p_out, z = s2.outer_pred(v)
    y, fold, pid = z["y"].astype(int), z["fold"].astype(int), z["patient_ids"].astype(str)
    P = np.zeros((len(y), 4)); wlog = []
    for k in range(5):
        tr, te = fold != k, fold == k
        Fin = s2.centred_logp(s2.inner_pred(v, k))[:, None, :]
        w, b, ok = s2.fit_meta(Fin[tr], y[tr])
        P[te] = s2.predict_meta(s2.centred_logp(p_out)[:, None, :][te], w, b)
        wlog.append({"fit": "outer_fold_{}".format(k), "w": float(w[0]), **dict(zip(CLASSES, b.round(4))), "ok": ok})
    Fall = s2.centred_logp(p_out)[:, None, :]
    w, b, ok = s2.fit_meta(Fall, y)
    wlog.append({"fit": "final_all576", "w": float(w[0]), **dict(zip(CLASSES, b.round(4))), "ok": ok})
    cv_all7 = np.load(os.path.join(R, "late_fusion", "oof_all7.npz"))
    assert np.array_equal(cv_all7["patient_ids"].astype(str), pid)

    t = np.load(os.path.join(R, "heldout_test", "test_predictions.npz"))
    yt = t["y"].astype(int)
    Pt = s2.predict_meta(s2.centred_logp(t["proba_" + v])[:, None, :], w, b)

    rng = np.random.default_rng(0)
    rows = [summary_row("mrna_alone", "cv", y, p_out), summary_row("mrna_rebalanced", "cv", y, P),
            summary_row("all7", "cv", y, cv_all7["proba"]),
            summary_row("mrna_alone", "test", yt, t["proba_" + v]), summary_row("mrna_rebalanced", "test", yt, Pt),
            summary_row("all7", "test", yt, t["proba_all7"])]
    comps = []
    for split, yy, pa, pr, pm in (("cv", y, cv_all7["proba"], P, p_out),
                                  ("test", yt, t["proba_all7"], Pt, t["proba_" + v])):
        boot = [rng.integers(0, len(yy), len(yy)) for _ in range(N_BOOT)]
        comps.append({"split": split, "model": "all7", "vs": "mrna_rebalanced", **paired(yy, pa, pr, boot)})
        comps.append({"split": split, "model": "mrna_rebalanced", "vs": "mrna_alone", **paired(yy, pr, pm, boot)})
    perf, comp = pd.DataFrame(rows), pd.DataFrame(comps)
    perf.to_csv(os.path.join(OUT, "A_rebalanced_mrna_performance.csv"), index=False)
    comp.to_csv(os.path.join(OUT, "A_rebalanced_mrna_comparisons.csv"), index=False)
    pd.DataFrame(wlog).to_csv(os.path.join(OUT, "A_rebalanced_mrna_weights.csv"), index=False)
    print("\n=== A. rebalanced mRNA");
    print(perf.round(3).to_string(index=False)); print(comp.round(3).to_string(index=False))
    return perf, comp


def load_purity(path):
    a = pd.read_csv(path, sep="\t")
    a = a[(a["call status"] == "called") & a["array"].str.startswith("TCGA-")].copy()
    a["patient"] = a["array"].str[:12]
    a["sample_type"] = a["array"].str[13:15]
    a = a[a["sample_type"] == "01"]
    a["vial"] = a["sample"].str[15]
    coh = pd.read_csv(os.path.join(HERE, "out", "cohort.csv")).set_index("patient_id")
    out = {}
    for p, g in a.groupby("patient"):
        if p not in coh.index:
            continue
        want = coh.at[p, "mrna_barcode"][-1]
        g2 = g[g["vial"] == want]
        out[p] = float((g2 if len(g2) else g)["purity"].iloc[0])
    return pd.Series(out, name="purity")


def resid_design(Rk, D):
    beta, *_ = np.linalg.lstsq(D, Rk, rcond=None)
    return Rk - D @ beta


def mirna_targets_with_purity(pur):
    p2m = s4b.precursor_to_mature(); tsets = s4b.target_sets(); names = list(tsets)
    mi, mr = s1.load_view("mirna"), s1.load_view("mrna")
    assert np.array_equal(mi["pid"], mr["pid"])
    keep = np.isin(mr["pid"], pur.index)
    y = mr["y"][keep]; pv = pur.loc[mr["pid"][keep]].to_numpy()
    genes = np.array(mr["names"]); gene_set = set(genes)
    targets = {}
    for f in mi["feats"]:
        sets = sorted({s for m in p2m.get(f, []) for s in s4b.match(s4b.msig_token(m), names)})
        tg = set().union(*[tsets[s] for s in sets]) if sets else set()
        targets[f] = tg & gene_set
    b = pd.read_csv(os.path.join(s4.S1, "mirna", "biomarkers.csv"))
    st = b[b["stable_final"]].set_index("feature")
    idx = [list(mi["feats"]).index(f) for f in st.index]
    RA = s3._ranks(mi["X"][keep][:, idx]).astype(float)
    RB = s3._ranks(mr["X"][keep]).astype(float)
    Y = np.eye(4)[y]
    designs = {"subtype": Y, "subtype+purity": np.hstack([Y, rankdata(pv)[:, None]])}
    cols = s4.collections()
    res_p1, res_p2 = [], []
    for dname, D in designs.items():
        A = resid_design(RA, D); B = resid_design(RB, D)
        A /= np.sqrt((A ** 2).sum(0)); Bn = np.sqrt((B ** 2).sum(0)); Bn[Bn == 0] = np.inf; B /= Bn
        Rm = A.T @ B
        df = len(y) - D.shape[1] - 1
        T = Rm * np.sqrt(df / np.clip(1 - Rm ** 2, 1e-12, None))
        Pv = 2 * tdist.sf(np.abs(T), df)
        supported, p1 = {}, []
        for i, f in enumerate(st.index):
            r = Rm[i]; q = false_discovery_control(Pv[i], method="bh")
            is_t = np.isin(genes, list(targets[f]))
            rec = {"design": dname, "mirna": f, "highest_in": st.at[f, "highest_in"], "n_targets": int(is_t.sum())}
            if is_t.sum() >= 10:
                rec["mwu_p"] = float(mannwhitneyu(r[is_t], r[~is_t], alternative="less").pvalue)
                rec["median_r_targets"] = float(np.median(r[is_t])); rec["median_r_nontargets"] = float(np.median(r[~is_t]))
            supported[f] = set(genes[(q < FDR) & (r < 0) & is_t])
            rec["n_supported"] = len(supported[f])
            p1.append(rec)
        P1 = pd.DataFrame(p1); ok = P1["mwu_p"].notna()
        P1["mwu_q"] = np.nan; P1.loc[ok, "mwu_q"] = false_discovery_control(P1.loc[ok, "mwu_p"], method="bh")
        res_p1.append(P1)
        groups = {"all": list(st.index), **{"high_in_" + c: [f for f in st.index if st.at[f, "highest_in"] == c]
                                            for c in CLASSES}}
        for g, mirs in groups.items():
            lst = set().union(*[supported[m] for m in mirs]) if mirs else set()
            bg = set().union(*[targets[m] for m in mirs]) if mirs else set()
            if len(lst) < 3 or not bg:
                continue
            t = s4.ora(lst, bg, cols["hallmark"])
            if len(t):
                t.insert(0, "list_size_supported", len(lst)); t.insert(0, "list", g); t.insert(0, "design", dname)
                res_p2.append(t)
    P1 = pd.concat(res_p1, ignore_index=True); E = pd.concat(res_p2, ignore_index=True)
    P1.to_csv(os.path.join(OUT, "B2_mirna_repression_by_design.csv"), index=False)
    E.to_csv(os.path.join(OUT, "B2_mirna_target_hallmark_by_design.csv"), index=False)
    summ = []
    for dname in designs:
        p = P1[(P1.design == dname) & P1.mwu_p.notna()]
        e = E[(E.design == dname) & (E.list == "all")]
        sig = e[(e.q < FDR) & (e.overlap >= 3)]
        summ.append({"design": dname, "n_patients": int(len(y)), "mirnas_tested": int(len(p)),
                     "mirnas_targets_repressed_q<0.05": int((p.mwu_q < FDR).sum()),
                     "supported_targets_all": int(e["list_size_supported"].iloc[0]) if len(e) else 0,
                     "hallmark_sig_all": "; ".join("{} (q={:.1e})".format(r.gene_set, r.q) for r in sig.itertuples())})
    S = pd.DataFrame(summ); S.to_csv(os.path.join(OUT, "B2_summary.csv"), index=False)
    focus = ["HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION", "HALLMARK_INTERFERON_GAMMA_RESPONSE",
             "HALLMARK_UV_RESPONSE_DN", "HALLMARK_APOPTOSIS", "HALLMARK_TGF_BETA_SIGNALING"]
    F = E[E.gene_set.isin(focus)][["design", "list", "gene_set", "overlap", "fold", "q"]]
    F.to_csv(os.path.join(OUT, "B2_focus_sets.csv"), index=False)
    print("\n=== B2. miRNA targets: subtype vs subtype+purity (same patients)")
    print(S.to_string(index=False))
    print(F[F.list.isin(["all", "high_in_Basal", "high_in_LumA"])].round(4).to_string(index=False))
    return S


def logit_mle(X, yb, iters=50):
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ beta))
        H = X.T @ (X * (p * (1 - p))[:, None])
        step = np.linalg.solve(H, X.T @ (yb - p))
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    p = 1 / (1 + np.exp(-X @ beta))
    cov = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))
    return beta, np.sqrt(np.diag(cov))


def purity_vs_errors(pur):
    rows = []
    cv = np.load(os.path.join(R, "late_fusion", "oof_all7.npz"))
    t = np.load(os.path.join(R, "heldout_test", "test_predictions.npz"))
    for split, pid, y, p in (("cv", cv["patient_ids"].astype(str), cv["y"].astype(int), cv["proba"]),
                             ("test", t["patient_ids"].astype(str), t["y"].astype(int), t["proba_all7"])):
        m = np.isin(pid, pur.index)
        pv = pur.reindex(pid).to_numpy()
        ok = p.argmax(1) == y
        r = {"split": split, "n": int(len(y)), "n_with_purity": int(m.sum()),
             "median_purity_correct": float(np.nanmedian(pv[m & ok])), "median_purity_wrong": float(np.nanmedian(pv[m & ~ok])),
             "mwu_p_wrong_lower": float(mannwhitneyu(pv[m & ~ok], pv[m & ok], alternative="less").pvalue)}
        tert = pd.qcut(pd.Series(pv[m]), 3, labels=["low", "mid", "high"])
        for lab in ["low", "mid", "high"]:
            sel = np.where(m)[0][(tert == lab).to_numpy()]
            r["acc_" + lab + "_tertile"] = float(ok[sel].mean())
            r["n_" + lab + "_tertile"] = int(len(sel))
        r["tertile_cuts"] = "{:.2f} / {:.2f}".format(*np.quantile(pv[m], [1 / 3, 2 / 3]))
        lab_ = (y == 2) | (y == 3)
        lum_err = m & lab_ & ~ok
        r["median_purity_luminal_wrong"] = float(np.nanmedian(pv[lum_err])) if lum_err.any() else np.nan
        r["median_purity_luminal_correct"] = float(np.nanmedian(pv[m & lab_ & ok]))
        for k, c in enumerate(CLASSES):
            w, cc = m & (y == k) & ~ok, m & (y == k) & ok
            r["{}_n_wrong".format(c)] = int(w.sum())
            if w.sum() >= 3:
                r["{}_median_purity_wrong_vs_correct".format(c)] = "{:.2f} vs {:.2f}".format(np.median(pv[w]), np.median(pv[cc]))
                r["{}_mwu_p_two_sided".format(c)] = float(mannwhitneyu(pv[w], pv[cc]).pvalue)
        X = np.column_stack([np.ones(m.sum()), pv[m] * 10, *(y[m] == k for k in (1, 2, 3))]).astype(float)
        beta, se = logit_mle(X, (~ok[m]).astype(float))
        z = beta[1] / se[1]
        r["logit_OR_error_per_0.1_purity_adj_subtype"] = float(np.exp(beta[1]))
        r["logit_OR_95CI"] = "{:.2f}-{:.2f}".format(np.exp(beta[1] - 1.96 * se[1]), np.exp(beta[1] + 1.96 * se[1]))
        r["logit_p"] = float(2 * tdist.sf(abs(z), 1e6))
        rows.append(r)
    D = pd.DataFrame(rows); D.to_csv(os.path.join(OUT, "B3_purity_vs_errors.csv"), index=False)
    print("\n=== B3. purity vs all7 errors"); print(D.round(3).T.to_string())
    return D


def purity_by_subtype(pur):
    cv = np.load(os.path.join(R, "late_fusion", "oof_all7.npz"))
    pid, y = cv["patient_ids"].astype(str), cv["y"].astype(int)
    m = np.isin(pid, pur.index)
    pv = pur.reindex(pid).to_numpy()
    rows = [{"subtype": c, "n": int((y == k).sum()), "n_with_purity": int((m & (y == k)).sum()),
             "median": float(np.nanmedian(pv[m & (y == k)])),
             "iqr": "{:.2f}-{:.2f}".format(*np.nanquantile(pv[m & (y == k)], [0.25, 0.75]))} for k, c in enumerate(CLASSES)]
    D = pd.DataFrame(rows)
    D.attrs["kruskal_p"] = float(kruskal(*[pv[m & (y == k)] for k in range(4)]).pvalue)
    D.to_csv(os.path.join(OUT, "B1_purity_by_subtype_train.csv"), index=False)
    print("\n=== B1. purity by subtype (training)"); print(D.to_string(index=False), "\nKruskal p =", D.attrs["kruskal_p"])
    return D


def main(abs_path):
    warnings.filterwarnings("ignore")
    os.makedirs(OUT, exist_ok=True)
    rebalanced_mrna()
    pur = load_purity(abs_path)
    coh = pd.read_csv(os.path.join(HERE, "out", "cohort.csv"))
    cov = {s: int(coh[coh.split == s].patient_id.isin(pur.index).sum()) for s in ("train", "test")}
    pur.to_csv(os.path.join(OUT, "purity_absolute_cohort.csv"), header=True)
    b1 = purity_by_subtype(pur)
    s = mirna_targets_with_purity(pur)
    d = purity_vs_errors(pur)
    json.dump({"posthoc": True, "absolute_source": "GDC 4f277128-f793-4354-a13d-30cc7fe9f6b5 "
               "(TCGA_mastercalls.abs_tables_JSedit.fixed.txt), call status = called, sample type 01",
               "coverage": cov, "purity_by_subtype_kruskal_p": b1.attrs["kruskal_p"]},
              open(os.path.join(OUT, "summary.json"), "w"), indent=2)
    print("\ncoverage", cov)


if __name__ == "__main__":
    main(sys.argv[1])
