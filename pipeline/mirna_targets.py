"""miRNA biomarkers and their predicted target genes (MSigDB C3 miRDB): are the targets repressed in the
training data, and which Hallmark pathways do the supported targets belong to.
Writes results/pathway_enrichment/mirna_*.

Run: python pipeline/mirna_targets.py
"""
import json
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, mannwhitneyu

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "pipeline"))
import omics_feature_selection as s1
import cross_omics_links as s3
import pathway_enrichment as s4

REF = os.path.join(HERE, "out", "reference")
OUT = os.path.join(HERE, "results", "pathway_enrichment")
FDR = 0.05


def precursor_to_mature():
    pre, out = {}, {}
    for ln in open(os.path.join(REF, "mirbase_hsa.gff3"), encoding="utf-8"):
        if ln.startswith("#"):
            continue
        p = ln.rstrip("\n").split("\t")
        if len(p) < 9:
            continue
        at = dict(kv.split("=", 1) for kv in p[8].split(";") if "=" in kv)
        if p[2] == "miRNA_primary_transcript":
            pre[at["ID"]] = at["Name"]
        elif p[2] == "miRNA":
            for src in at.get("Derives_from", "").split(","):
                out.setdefault(src, set()).add(at["Name"])
    return {name: sorted(out.get(mi, [])) for mi, name in pre.items()}


def msig_token(mature):
    s = mature.replace("hsa-", "").upper()
    if s.startswith("MIR-"):
        s = "MIR" + s[4:]
    return s.replace("-", "_")


def target_sets():
    sets = s4.read_gmt(open(os.path.join(REF, "c3.mir.mirdb.v2025.1.Hs.symbols.gmt"), encoding="utf-8"))
    return sets


def match(token, names):
    pat = re.compile(r"(^|_)" + re.escape(token) + r"($|_)")
    return [n for n in names if pat.search(n)]


def main():
    os.makedirs(OUT, exist_ok=True)
    warnings.filterwarnings("ignore")
    p2m = precursor_to_mature()
    tsets = target_sets()
    names = list(tsets)
    mi = s1.load_view("mirna")
    mr = s1.load_view("mrna")
    assert np.array_equal(mi["pid"], mr["pid"])
    y = mr["y"]
    genes = np.array(mr["names"])
    gene_set = set(genes)

    rows, targets = [], {}
    for f in mi["feats"]:
        mats = p2m.get(f, [])
        sets = sorted({s for m in mats for s in match(msig_token(m), names)})
        tg = set().union(*[tsets[s] for s in sets]) if sets else set()
        targets[f] = tg & gene_set
        rows.append({"mirna": f, "mature": ";".join(mats), "msigdb_sets": ";".join(sets),
                     "n_targets": len(tg), "n_targets_in_mrna": len(targets[f])})
    mapping = pd.DataFrame(rows)
    mapping.to_csv(os.path.join(OUT, "mirna_target_mapping.csv"), index=False)

    b = pd.read_csv(os.path.join(s4.S1, "mirna", "biomarkers.csv"))
    st = b[b["stable_final"]].set_index("feature")
    idx = [list(mi["feats"]).index(f) for f in st.index]

    A = s3._resid(s3._ranks(mi["X"][:, idx]), y, True)
    B = s3._resid(s3._ranks(mr["X"]), y, True)
    A /= np.sqrt((A ** 2).sum(0)); Bn = np.sqrt((B ** 2).sum(0)); Bn[Bn == 0] = np.inf; B /= Bn
    R = A.T @ B
    df = len(y) - 5
    from scipy.stats import t as tdist
    T = R * np.sqrt(df / np.clip(1 - R ** 2, 1e-12, None))
    Pv = 2 * tdist.sf(np.abs(T), df)
    p1, supported = [], {}
    for i, f in enumerate(st.index):
        r, p = R[i], Pv[i]
        q = false_discovery_control(p, method="bh")
        is_t = np.isin(genes, list(targets[f]))
        rec = {"mirna": f, "highest_in": st.at[f, "highest_in"], "n_cv_folds_stable": int(st.at[f, "n_cv_folds_stable"]),
               "n_targets_in_mrna": int(is_t.sum())}
        if is_t.sum() >= 10:
            rec.update(median_r_targets=float(np.median(r[is_t])), median_r_nontargets=float(np.median(r[~is_t])),
                       mwu_p_targets_more_negative=float(mannwhitneyu(r[is_t], r[~is_t], alternative="less").pvalue),
                       frac_targets_sig_negative=float(((q < FDR) & (r < 0) & is_t).sum() / is_t.sum()),
                       frac_nontargets_sig_negative=float(((q < FDR) & (r < 0) & ~is_t).sum() / max((~is_t).sum(), 1)))
        sup = set(genes[(q < FDR) & (r < 0) & is_t])
        supported[f] = sup
        rec["n_supported_targets"] = len(sup)
        rec["top_supported"] = ";".join(genes[np.argsort(r)][[g in sup for g in genes[np.argsort(r)]]][:10])
        p1.append(rec)
    P1 = pd.DataFrame(p1)
    P1["mwu_q"] = np.nan
    ok = P1["mwu_p_targets_more_negative"].notna()
    P1.loc[ok, "mwu_q"] = false_discovery_control(P1.loc[ok, "mwu_p_targets_more_negative"], method="bh")
    P1.sort_values("mwu_p_targets_more_negative").to_csv(os.path.join(OUT, "mirna_target_repression.csv"), index=False)

    cols = s4.collections()
    groups = {"all": list(st.index)}
    for c in s1.CLASSES:
        groups["high_in_" + c] = [f for f in st.index if st.at[f, "highest_in"] == c]
    res = []
    for g, mirs in groups.items():
        lst = set().union(*[supported[m] for m in mirs]) if mirs else set()
        bg = set().union(*[targets[m] for m in mirs]) if mirs else set()
        if len(lst) < 3 or not bg:
            continue
        for cname, sets in cols.items():
            t = s4.ora(lst, bg, sets)
            if len(t):
                t.insert(0, "collection", cname); t.insert(0, "list", g)
                res.append(t)
    E = pd.concat(res, ignore_index=True) if res else pd.DataFrame()
    E.to_csv(os.path.join(OUT, "mirna_target_enrichment_all.csv"), index=False)
    sig = E[(E["q"] < FDR) & (E["overlap"] >= 3)] if len(E) else E
    sig.to_csv(os.path.join(OUT, "mirna_target_enrichment_significant.csv"), index=False)

    tested = P1[ok]
    summary = {
        "target_source": "MSigDB C3 MIR:MIRDB v2025.1.Hs (miRDB predicted); miRTarBase unreachable 2026-11-17",
        "mirbase": "v23.1 hsa.gff3",
        "n_mirna_features": int(len(mapping)), "n_mapped_to_targets": int((mapping["n_targets"] > 0).sum()),
        "n_stable": int(len(st)), "n_stable_with_targets": int((P1["n_targets_in_mrna"] > 0).sum()),
        "n_stable_tested_(>=10 targets)": int(len(tested)),
        "n_stable_targets_more_negative_q<0.05": int((tested["mwu_q"] < FDR).sum()),
        "median_frac_targets_sig_negative": float(tested["frac_targets_sig_negative"].median()),
        "median_frac_nontargets_sig_negative": float(tested["frac_nontargets_sig_negative"].median()),
        "supported_targets_by_group": {g: int(len(set().union(*[supported[m] for m in mirs]))) if mirs else 0
                                       for g, mirs in groups.items()},
        "n_significant_pathways": int(len(sig)),
    }
    json.dump(summary, open(os.path.join(OUT, "mirna_summary.json"), "w"), indent=2)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
    print(json.dumps(summary, indent=1))
    print(P1.sort_values("mwu_p_targets_more_negative")[["mirna", "highest_in", "n_targets_in_mrna", "median_r_targets",
          "median_r_nontargets", "mwu_q", "frac_targets_sig_negative", "n_supported_targets", "top_supported"]]
          .head(25).round(4).to_string(index=False))
    print("\nunmapped stable:", P1.loc[P1["n_targets_in_mrna"] == 0, "mirna"].tolist())
    if len(sig):
        print(sig[["list", "collection", "gene_set", "overlap", "set_size_in_bg", "list_size", "fold", "q", "genes"]]
              .assign(q=sig["q"].map("{:.1e}".format)).to_string(index=False))
    else:
        print("no significant pathways")


if __name__ == "__main__":
    main()
