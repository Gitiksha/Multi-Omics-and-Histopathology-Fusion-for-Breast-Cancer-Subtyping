"""Pathway over-representation of the stable biomarkers of each data type against its own background
(one-sided Fisher test, Benjamini-Hochberg), with MSigDB Hallmark and Reactome gene sets. Needs the
reference files in out/reference/. Writes results/pathway_enrichment/.

Run: python pipeline/pathway_enrichment.py
"""
import gzip
import io
import json
import os
import sys
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, fisher_exact

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "pipeline"))
import omics_feature_selection as s1

REF = os.path.join(HERE, "out", "reference")
S1 = os.path.join(HERE, "results", "omics_feature_selection")
OUT = os.path.join(HERE, "results", "pathway_enrichment")
MIN_SET, MAX_SET, FDR = 10, 500, 0.05
LOCUS_GAP = 5_000_000


def read_gmt(lines):
    sets = {}
    for ln in lines:
        p = ln.rstrip("\n").split("\t")
        if len(p) > 2:
            sets[p[0]] = set(g for g in p[2:] if g)
    return sets


def collections():
    h = read_gmt(open(os.path.join(REF, "h.all.v2025.1.Hs.symbols.gmt"), encoding="utf-8"))
    with zipfile.ZipFile(os.path.join(REF, "ReactomePathways.gmt.zip")) as z:
        r = read_gmt(io.TextIOWrapper(z.open("ReactomePathways.gmt"), encoding="utf-8"))
    return {"hallmark": h, "reactome": r}


def ora(genes, background, sets):
    genes, background = set(genes) & set(background), set(background)
    rows = []
    for name, gs in sets.items():
        gb = gs & background
        if not (MIN_SET <= len(gb) <= MAX_SET):
            continue
        k = len(gb & genes)
        a, b = k, len(genes) - k
        c, d = len(gb) - k, len(background) - len(gb) - (len(genes) - k)
        p = fisher_exact([[a, b], [c, d]], alternative="greater")[1]
        rows.append({"gene_set": name, "overlap": k, "set_size_in_bg": len(gb), "list_size": len(genes),
                     "background_size": len(background), "expected": round(len(genes) * len(gb) / len(background), 2),
                     "fold": round(k / max(len(genes) * len(gb) / len(background), 1e-9), 2), "p": p,
                     "genes": ";".join(sorted(gb & genes))})
    t = pd.DataFrame(rows)
    if len(t):
        t["q"] = false_discovery_control(t["p"], method="bh")
        t = t.sort_values("p")
    return t


def stable(variant):
    b = pd.read_csv(os.path.join(S1, variant, "biomarkers.csv"))
    return b, b[b["stable_final"]]


def view_lists():
    out = {}
    mr = s1.load_view("mrna")
    all_mrna = set(mr["names"])
    b, s = stable("mrna_noPAM50_noProxy")
    prox = pd.read_csv(os.path.join(S1, "mrna_noPAM50_noProxy", "proxies_removed_final.csv"))
    proxies = set(prox["proxy_gene"])
    assert len(proxies) > 0
    bg = all_mrna - set(s1.PAM50) - proxies
    out["mrna_noPAM50_noProxy"] = (_by_subtype(s, "name"), bg, set(b["name"]))
    b, s = stable("mrna_full")
    out["mrna_full"] = (_by_subtype(s, "name"), all_mrna, set(b["name"]))
    ann = pd.read_csv(os.path.join(HERE, "results", "methylation_annotation", "biomarkers_annotated.csv"))
    allp = pd.read_csv(os.path.join(HERE, "results", "methylation_annotation", "probe_annotation_all.csv"))
    st = ann[ann["stable_final"]].rename(columns={"primary_gene": "gene"})
    out["methylation"] = (_by_subtype(st, "gene"), set(allp["primary_gene"].dropna()), set(ann["primary_gene"].dropna()))
    ab = pd.read_csv(os.path.join(REF, "TCGA_antibodies_descriptions.gencode.v36.tsv"), sep="\t") \
        .drop_duplicates("peptide_target").set_index("peptide_target")
    b, s = stable("rppa")
    g_of = {f: [g.strip() for g in str(ab.at[f, "gene_name"]).split("/")] for f in b["feature"] if f in ab.index}
    s = s.assign(genes=s["feature"].map(g_of)).explode("genes")
    out["rppa"] = (_by_subtype(s, "genes"), {g for v in g_of.values() for g in v}, None)
    return out


def _by_subtype(s, col):
    d = {"all": sorted(set(s[col].dropna()) - {""})}
    for c in s1.CLASSES:
        d["high_in_" + c] = sorted(set(s.loc[s["highest_in"] == c, col].dropna()) - {""})
    return d


def cnv_loci():
    b, s = stable("cnv")
    co = pd.read_csv(os.path.join(REF, "gdc_gene_coords_gencode_v36.csv")).set_index("gene_id")
    cb = pd.read_csv(os.path.join(REF, "cytoBand.hg38.txt.gz"), sep="\t", header=None,
                     names=["chrom", "start", "end", "band", "stain"])
    s = s.join(co[["chromosome", "start", "end"]], on="feature")

    def band(ch, pos):
        r = cb[(cb["chrom"] == ch) & (cb["start"] <= pos) & (cb["end"] > pos)]
        return ch.replace("chr", "") + r["band"].iloc[0] if len(r) else ""
    s["cytoband"] = [band(c, p) for c, p in zip(s["chromosome"], s["start"])]
    s = s.sort_values(["chromosome", "start"])
    loci, cur = [], None
    for _, r in s.iterrows():
        if cur and r["chromosome"] == cur["chromosome"] and r["start"] - cur["end"] <= LOCUS_GAP:
            cur["rows"].append(r); cur["end"] = max(cur["end"], r["end"])
        else:
            cur = {"chromosome": r["chromosome"], "start": r["start"], "end": r["end"], "rows": [r]}
            loci.append(cur)
    rows = []
    for L in loci:
        rr = pd.DataFrame(L["rows"])
        bands = sorted(set(rr["cytoband"]), key=list(rr["cytoband"]).index)
        arm = lambda b: b[len(b.rstrip("0123456789.")) - 1:]
        rows.append({"locus": bands[0] if len(bands) == 1 else bands[0] + "-" + arm(bands[-1]),
                     "chromosome": L["chromosome"], "start": int(L["start"]), "end": int(L["end"]),
                     "span_mb": round((L["end"] - L["start"]) / 1e6, 2), "n_stable": len(rr),
                     "genes": ";".join(rr["name"]), "highest_in": ";".join(sorted(set(rr["highest_in"]))),
                     "max_selection_freq": float(rr["selection_frequency"].max()),
                     "max_cv_folds_stable": int(rr["n_cv_folds_stable"].max())})
    return pd.DataFrame(rows).sort_values("n_stable", ascending=False)


def main():
    os.makedirs(OUT, exist_ok=True)
    cols = collections()
    lists = view_lists()
    allres, summary = [], {"min_set": MIN_SET, "max_set": MAX_SET, "fdr": FDR,
                           "collection_sizes": {k: len(v) for k, v in cols.items()}, "lists": {}}
    for view, (d, bg, bg_sens) in lists.items():
        annotated = set().union(*[g for sets in cols.values() for g in sets.values()])
        for lname, genes in d.items():
            summary["lists"]["{}|{}".format(view, lname)] = {
                "n_genes": len(genes), "in_background": len(set(genes) & bg),
                "in_any_gene_set": len(set(genes) & annotated), "background_size": len(bg)}
            for cname, sets in cols.items():
                for bgname, B in (("own", bg), ("prefiltered", bg_sens)):
                    if B is None or len(genes) < 3:
                        continue
                    t = ora(genes, B, sets)
                    if len(t):
                        t.insert(0, "background", bgname)
                        t.insert(0, "collection", cname)
                        t.insert(0, "list", lname)
                        t.insert(0, "view", view)
                        allres.append(t)
    res = pd.concat(allres, ignore_index=True)
    res.to_csv(os.path.join(OUT, "enrichment_all.csv"), index=False)
    sig = res[(res["q"] < FDR) & (res["overlap"] >= 3)]
    sig.to_csv(os.path.join(OUT, "enrichment_significant.csv"), index=False)
    loci = cnv_loci()
    loci.to_csv(os.path.join(OUT, "cnv_loci.csv"), index=False)
    summary["n_significant"] = sig.groupby(["view", "background", "collection"]).size().to_dict()
    summary["n_significant"] = {"|".join(k): int(v) for k, v in summary["n_significant"].items()}
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=2)

    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
    print(json.dumps(summary["lists"], indent=0))
    show = ["view", "list", "collection", "gene_set", "overlap", "set_size_in_bg", "list_size", "fold", "q", "genes"]
    for bgname in ("own", "prefiltered"):
        print("\n==== significant (q<{}), background = {}".format(FDR, bgname))
        x = sig[sig["background"] == bgname]
        print(x[show].assign(q=x["q"].map("{:.1e}".format)).to_string(index=False) if len(x) else "none")
    print("\n==== CNV loci")
    print(loci.to_string(index=False))


if __name__ == "__main__":
    main()
