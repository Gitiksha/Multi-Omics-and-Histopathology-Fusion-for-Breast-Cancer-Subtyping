"""Check the stable biomarkers against expression of the same gene on the training patients, adjusted for
subtype: methylation, copy number, protein and mutation against mRNA, and miRNA against copy number.
Writes results/cross_omics_links/.

Run: python pipeline/cross_omics_links.py
"""
import json
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, fisher_exact, rankdata, t as tdist

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "pipeline"))
import omics_feature_selection as s1

OUT = os.path.join(HERE, "results", "cross_omics_links")
S1 = os.path.join(HERE, "results", "omics_feature_selection")
ANNO = os.path.join(HERE, "results", "methylation_annotation")
AB = os.path.join(HERE, "out", "reference", "TCGA_antibodies_descriptions.gencode.v36.tsv")
FDR = 0.05


def _ranks(X):
    X = np.where(np.isnan(X), np.nanmedian(X, 0), X)
    return rankdata(X, axis=0)


def _resid(R, y, adjust):
    R = R.astype(np.float64).copy()
    if adjust:
        for c in np.unique(y):
            m = y == c
            R[m] -= R[m].mean(0)
    else:
        R -= R.mean(0)
    return R


def paired_corr(A, B, y, adjust):
    a, b = _resid(_ranks(A), y, adjust), _resid(_ranks(B), y, adjust)
    num = (a * b).sum(0)
    den = np.sqrt((a * a).sum(0) * (b * b).sum(0))
    r = np.divide(num, den, out=np.full(len(num), np.nan), where=den > 0)
    df = len(y) - 2 - (len(np.unique(y)) - 1 if adjust else 0)
    tt = r * np.sqrt(df / np.clip(1 - r ** 2, 1e-12, None))
    return r, 2 * tdist.sf(np.abs(tt), df)


def link_table(A, B, y, ids):
    r0, p0 = paired_corr(A, B, y, False)
    r1, p1 = paired_corr(A, B, y, True)
    t = pd.DataFrame({"r_overall": r0, "p_overall": p0, "r_within_subtype": r1, "p_within_subtype": p1}, index=ids)
    ok = t["p_within_subtype"].notna()
    t["q_within_subtype"] = np.nan
    t.loc[ok, "q_within_subtype"] = false_discovery_control(t.loc[ok, "p_within_subtype"], method="bh")
    ok = t["p_overall"].notna()
    t["q_overall"] = np.nan
    t.loc[ok, "q_overall"] = false_discovery_control(t.loc[ok, "p_overall"], method="bh")
    return t


def enrichment(table, stable_ids, sign):
    hit = (table["q_within_subtype"] < FDR) & (np.sign(table["r_within_subtype"]) == sign)
    s = table.index.isin(stable_ids)
    a, b = int((hit & s).sum()), int((~hit & s).sum())
    c, d = int((hit & ~s).sum()), int((~hit & ~s).sum())
    orr, p = fisher_exact([[a, b], [c, d]]) if (a + b) and (c + d) else (np.nan, np.nan)
    return {"expected_sign": int(sign), "stable_n": a + b, "stable_hits": a,
            "stable_frac": round(a / max(a + b, 1), 3), "background_n": c + d,
            "background_frac": round(c / max(c + d, 1), 3), "odds_ratio": float(orr), "fisher_p": float(p)}


def stable_of(variant):
    b = pd.read_csv(os.path.join(S1, variant, "biomarkers.csv"))
    return b[b["stable_final"]]


def main():
    os.makedirs(OUT, exist_ok=True)
    warnings.filterwarnings("ignore")
    mr = s1.load_view("mrna")
    y = mr["y"]
    pid = mr["pid"]
    mcol = {g: i for i, g in enumerate(mr["feats"])}
    gname = dict(zip(mr["feats"], mr["names"]))
    summary = {"n_train_patients": int(len(y)), "fdr": FDR}

    me = s1.load_view("methylation")
    assert np.array_equal(me["pid"], pid)
    ann = pd.read_csv(os.path.join(ANNO, "probe_annotation_all.csv"), index_col="feature")
    ann = ann.reindex(me["feats"])
    ens = ann["primary_gene_ensembl"].fillna("").astype(str).str.split(";").str[0]
    usable = np.where(ens.isin(mcol).to_numpy())[0]
    A = link_table(me["X"][:, usable], mr["X"][:, [mcol[e] for e in ens.iloc[usable]]], y, me["feats"][usable])
    A.insert(0, "gene", ann["primary_gene"].iloc[usable].to_numpy())
    A.insert(1, "region", ann["region"].iloc[usable].to_numpy())
    A.insert(2, "cgi_context", ann["cgi_context"].iloc[usable].to_numpy())
    A.index.name = "cpg"
    st = pd.read_csv(os.path.join(ANNO, "stable_cpgs_annotated.csv"))
    A.to_csv(os.path.join(OUT, "A_methylation_mrna_all.csv"))
    As = A.loc[A.index.isin(st["feature"])].join(st.set_index("feature")[["highest_in", "lowest_in", "n_cv_folds_stable"]])
    As.sort_values("r_within_subtype").to_csv(os.path.join(OUT, "A_methylation_mrna_stable.csv"))
    summary["A_methylation_mrna"] = {"pairs_tested": int(len(A)), "stable_tested": int(len(As)),
                                     "negative_link": enrichment(A, st["feature"], -1),
                                     "positive_link": enrichment(A, st["feature"], +1)}

    cn = s1.load_view("cnv")
    assert np.array_equal(cn["pid"], pid)
    both = [i for i, g in enumerate(cn["feats"]) if g in mcol]
    B = link_table(cn["X"][:, both], mr["X"][:, [mcol[cn["feats"][i]] for i in both]], y, cn["feats"][both])
    B.insert(0, "gene", [gname[g] for g in B.index])
    B.index.name = "ensembl"
    B.to_csv(os.path.join(OUT, "B_cnv_mrna_all.csv"))
    cst = stable_of("cnv")
    Bs = B.loc[B.index.isin(cst["feature"])].join(cst.set_index("feature")[["highest_in", "n_cv_folds_stable"]])
    Bs.sort_values("r_within_subtype", ascending=False).to_csv(os.path.join(OUT, "B_cnv_mrna_stable.csv"))
    summary["B_cnv_mrna"] = {"pairs_tested": int(len(B)), "stable_cnv_features": int(len(cst)),
                             "stable_with_mrna": int(len(Bs)),
                             "stable_without_mrna": cst.loc[~cst["feature"].isin(B.index), "name"].tolist(),
                             "positive_link": enrichment(B, cst["feature"], +1)}

    rp = s1.load_view("rppa")
    assert np.array_equal(rp["pid"], pid)
    a = rp["avail"]
    ab = pd.read_csv(AB, sep="\t").drop_duplicates("peptide_target").set_index("peptide_target")
    rows = []
    for i, f in enumerate(rp["feats"]):
        if f not in ab.index:
            continue
        for gid, gn in zip(str(ab.at[f, "gene_id"]).split("/"), str(ab.at[f, "gene_name"]).split("/")):
            gid, gn = gid.strip(), gn.strip()
            if gid in mcol:
                rows.append((i, f, gn, gid))
    ri = np.array([r[0] for r in rows])
    C = link_table(rp["X"][a][:, ri], mr["X"][a][:, [mcol[r[3]] for r in rows]], y[a],
                   ["{}|{}".format(r[1], r[2]) for r in rows])
    C.insert(0, "antibody", [r[1] for r in rows])
    C.insert(1, "gene", [r[2] for r in rows])
    C.insert(2, "phospho_or_cleaved", [bool(re.search(r"_p[STY]|CLEAVED", r[1], re.I)) for r in rows])
    C.index.name = "pair"
    C.to_csv(os.path.join(OUT, "C_rppa_mrna_all.csv"))
    rst = stable_of("rppa")
    Cs = C[C["antibody"].isin(rst["feature"])].merge(rst[["feature", "highest_in", "n_cv_folds_stable"]],
                                                       left_on="antibody", right_on="feature").drop(columns="feature")
    Cs.sort_values("r_within_subtype", ascending=False).to_csv(os.path.join(OUT, "C_rppa_mrna_stable.csv"), index=False)
    summary["C_rppa_mrna"] = {"patients": int(a.sum()), "antibody_gene_pairs": int(len(C)),
                              "antibodies_unmapped": [f for f in rp["feats"] if f not in ab.index],
                              "stable_antibodies": int(len(rst)), "stable_pairs": int(len(Cs)),
                              "positive_link": enrichment(C, C.index[C["antibody"].isin(rst["feature"])], +1),
                              "positive_link_total_protein_only": enrichment(
                                  C[~C["phospho_or_cleaved"]], C.index[C["antibody"].isin(rst["feature"])], +1)}

    mu = s1.load_view("mutation")
    assert np.array_equal(mu["pid"], pid)
    sym2ens = {}
    for e, n in zip(mr["feats"], mr["names"]):
        sym2ens.setdefault(n, e)
    mst = stable_of("mutation")
    drows = []
    for g in mst["feature"]:
        if g not in sym2ens:
            continue
        j = list(mu["feats"]).index(g)
        x = (np.nan_to_num(mu["X"][:, j]) > 0).astype(float)
        e = mr["X"][:, mcol[sym2ens[g]]]
        r0, p0 = paired_corr(x[:, None], e[:, None], y, False)
        r1, p1 = paired_corr(x[:, None], e[:, None], y, True)
        mut = x > 0
        drows.append({"gene": g, "n_mutated": int(mut.sum()),
                      "median_mrna_mutated": float(np.median(e[mut])), "median_mrna_wildtype": float(np.median(e[~mut])),
                      "r_overall": float(r0[0]), "p_overall": float(p0[0]),
                      "r_within_subtype": float(r1[0]), "p_within_subtype": float(p1[0]),
                      **{"mut_frac_" + c: round(float(mut[y == k].mean()), 3) for k, c in enumerate(s1.CLASSES)}})
    D = pd.DataFrame(drows)
    D["q_within_subtype"] = false_discovery_control(D["p_within_subtype"], method="bh")
    D.to_csv(os.path.join(OUT, "D_mutation_mrna.csv"), index=False)

    mi = s1.load_view("mirna")
    assert np.array_equal(mi["pid"], pid)
    csym = {}
    for e, n in zip(cn["feats"], cn["names"]):
        csym.setdefault(n, e)
    ccol = {g: i for i, g in enumerate(cn["feats"])}

    def mir_symbol(m):
        s = m.replace("hsa-", "").upper()
        return "MIRLET" + s[4:].replace("-", "") if s.startswith("LET-") else "MIR" + s[4:]

    pairs = [(i, f, mir_symbol(f)) for i, f in enumerate(mi["feats"]) if mir_symbol(f) in csym]
    E = link_table(mi["X"][:, [p[0] for p in pairs]], cn["X"][:, [ccol[csym[p[2]]] for p in pairs]], y,
                   [p[1] for p in pairs])
    E.insert(0, "mir_gene", [p[2] for p in pairs])
    E.index.name = "mirna"
    E.to_csv(os.path.join(OUT, "E_mirna_cnv_all.csv"))
    ist = stable_of("mirna")
    Es = E.loc[E.index.isin(ist["feature"])].join(ist.set_index("feature")[["highest_in", "n_cv_folds_stable"]])
    Es.sort_values("r_within_subtype", ascending=False).to_csv(os.path.join(OUT, "E_mirna_cnv_stable.csv"))
    summary["E_mirna_cnv"] = {"pairs_tested": int(len(E)), "stable_tested": int(len(Es)),
                              "positive_link": enrichment(E, ist["feature"], +1)}

    genes = {}

    def add(view, syms):
        for s in syms:
            if isinstance(s, str) and s:
                genes.setdefault(s, set()).add(view)
    add("mRNA_noProxy", stable_of("mrna_noPAM50_noProxy")["name"])
    add("mRNA_full", stable_of("mrna_full")["name"])
    add("methylation", st["primary_gene"])
    add("CNV", cst["name"])
    add("RPPA", [g for f in rst["feature"] if f in ab.index for g in str(ab.at[f, "gene_name"]).split("/")])
    add("mutation", mst["feature"])
    add("miRNA", [mir_symbol(m) for m in ist["feature"]])
    F = pd.DataFrame([{"gene": g, "n_views": len(v - {"mRNA_full"}) + (1 if "mRNA_full" in v and "mRNA_noProxy" not in v else 0),
                       "views": ";".join(sorted(v))} for g, v in genes.items()])
    F = F[F["n_views"] >= 2].sort_values(["n_views", "gene"], ascending=[False, True])
    F.to_csv(os.path.join(OUT, "F_gene_overlap.csv"), index=False)
    summary["F_overlap_genes_in_2plus_views"] = F.to_dict("records")

    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=2, default=float)

    pd.set_option("display.width", 220)
    print(json.dumps({k: v for k, v in summary.items() if k != "F_overlap_genes_in_2plus_views"}, indent=1, default=float))
    print("\nA stable CpGs (most negative within-subtype):")
    print(As[["gene", "region", "cgi_context", "r_overall", "r_within_subtype", "q_within_subtype", "lowest_in"]]
          .sort_values("r_within_subtype").head(25).round(3).to_string())
    print("\nB stable CNV:")
    print(Bs[["gene", "r_overall", "r_within_subtype", "q_within_subtype", "highest_in"]].round(3).to_string())
    print("\nC stable RPPA:")
    print(Cs[["antibody", "gene", "r_overall", "r_within_subtype", "q_within_subtype"]].round(3).to_string(index=False))
    print("\nD mutation:")
    print(D.round(3).to_string(index=False))
    print("\nE stable miRNA with own-locus CNV:")
    print(Es[["mir_gene", "r_overall", "r_within_subtype", "q_within_subtype", "highest_in"]].round(3).to_string())
    print("\nF genes in >= 2 views:")
    print(F.to_string(index=False))


if __name__ == "__main__":
    main()
