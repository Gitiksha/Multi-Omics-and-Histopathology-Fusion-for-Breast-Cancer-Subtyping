"""Annotate the methylation probes with gene, region and CpG-island context from the HM450 hg38 manifests
(GDC GENCODE v36 annotation; Zhou lab mapping quality). Writes results/methylation_annotation/.

Run: python pipeline/methylation_annotation.py <folder with the two manifest .tsv.gz files>
"""
import json
import os
import sys

import h5py
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H5 = os.path.join(HERE, "out", "dataset_v2.h5")
BIO = os.path.join(HERE, "results", "omics_feature_selection", "methylation", "biomarkers.csv")
GENEMAP = os.path.join(HERE, "out", "gene_id_to_name.csv")
OUT = os.path.join(HERE, "results", "methylation_annotation")
PROMOTER_BP = 1500
CGI_RANK = {"Island": 0, "N_Shore": 1, "S_Shore": 1, "N_Shelf": 2, "S_Shelf": 2}
CLASSES = ["Basal", "Her2", "LumA", "LumB"]


def split(s):
    return [] if pd.isna(s) or s == "" else str(s).split(";")


def annotate_row(r):
    names, types, dists = split(r.geneNames), split(r.transcriptTypes), split(r.distToTSS)
    genes = {}
    for g, t, d in zip(names, types, dists):
        d, pc = int(d), t == "protein_coding"
        if g not in genes:
            genes[g] = (d, pc)
        else:
            d0, pc0 = genes[g]
            genes[g] = (d if abs(d) < abs(d0) else d0, pc0 or pc)
    if not genes:
        return pd.Series({"primary_gene": "", "primary_is_protein_coding": False, "dist_to_tss": np.nan,
                          "region": "intergenic", "all_genes": ""})
    pcs = {g: v for g, v in genes.items() if v[1]}
    pool = pcs if pcs else genes
    g, (d, pc) = min(pool.items(), key=lambda kv: (abs(kv[1][0]), kv[0]))
    region = "promoter" if -PROMOTER_BP <= d <= PROMOTER_BP else "body"
    return pd.Series({"primary_gene": g, "primary_is_protein_coding": bool(pc), "dist_to_tss": d,
                      "region": region, "all_genes": ";".join(sorted(genes))})


def cgi_context(s):
    parts = [p for p in split(s) if p in CGI_RANK]
    if not parts:
        return "OpenSea"
    p = min(parts, key=lambda x: CGI_RANK[x])
    return p.split("_")[-1]


def profile(df):
    return {"n": int(len(df)),
            "region": df["region"].value_counts().to_dict(),
            "cgi": df["cgi_context"].value_counts().to_dict()}


def main(src):
    os.makedirs(OUT, exist_ok=True)
    with h5py.File(H5, "r") as f:
        probes = [p.decode() for p in f["omics/methylation/features"][:]]
    gene = pd.read_csv(os.path.join(src, "HM450.hg38.manifest.gencode.v36.tsv.gz"), sep="\t",
                       usecols=["probeID", "CpG_chrm", "CpG_beg", "geneNames", "transcriptTypes",
                                "distToTSS", "CGIposition"], low_memory=False).set_index("probeID")
    man = pd.read_csv(os.path.join(src, "HM450.hg38.manifest.tsv.gz"), sep="\t",
                      usecols=["Probe_ID", "mapQ_A", "type"], low_memory=False).set_index("Probe_ID")

    missing = [p for p in probes if p not in gene.index]
    g = gene.reindex(probes)
    ann = g.apply(annotate_row, axis=1)
    ann.insert(0, "chrom", g["CpG_chrm"])
    ann.insert(1, "pos_hg38_0based", g["CpG_beg"])
    ann["cgi_context"] = g["CGIposition"].map(cgi_context)
    ann["cgi_position_raw"] = g["CGIposition"]
    m = man.reindex(probes)
    ann["design_type"] = m["type"]
    ann["mapQ_A"] = m["mapQ_A"]
    ann["low_mapping_quality"] = m["mapQ_A"].isna() | (m["mapQ_A"] < 10)

    gm = pd.read_csv(GENEMAP)
    ids = gm.groupby("gene_name")["gene_id"].apply(lambda s: ";".join(s))
    ann["primary_gene_ensembl"] = ann["primary_gene"].map(ids).fillna("")
    ann["primary_gene_in_mrna_data"] = ann["primary_gene_ensembl"] != ""
    ann.index.name = "feature"
    ann.to_csv(os.path.join(OUT, "probe_annotation_all.csv"))

    bio = pd.read_csv(BIO)
    means = bio[["mean_" + c for c in CLASSES]].to_numpy()
    bio["lowest_in"] = [CLASSES[i] for i in means.argmin(1)]
    bio["range_of_means"] = (means.max(1) - means.min(1)).round(4)
    out = bio.merge(ann.reset_index(), on="feature", how="left")
    keep = ["feature", "primary_gene", "region", "dist_to_tss", "cgi_context", "chrom", "pos_hg38_0based",
            "all_genes", "primary_gene_ensembl", "primary_gene_in_mrna_data", "low_mapping_quality",
            "stable_final", "selection_frequency", "n_cv_folds_stable", "anova_F", "highest_in", "lowest_in",
            "range_of_means"] + ["mean_" + c for c in CLASSES] + ["coef_" + c for c in CLASSES] + ["pushes_toward"]
    out = out[keep].sort_values(["stable_final", "selection_frequency", "anova_F"], ascending=False)
    out.to_csv(os.path.join(OUT, "biomarkers_annotated.csv"), index=False)
    stable = out[out["stable_final"]]
    stable.to_csv(os.path.join(OUT, "stable_cpgs_annotated.csv"), index=False)

    allp = ann
    tests = {}
    for label, col, val in [("promoter", "region", "promoter"), ("island", "cgi_context", "Island"),
                            ("opensea", "cgi_context", "OpenSea"), ("body", "region", "body")]:
        a = int((stable[col] == val).sum()); b = len(stable) - a
        c = int((allp[col] == val).sum()) - a; d = len(allp) - len(stable) - c
        orr, p = fisher_exact([[a, b], [c, d]])
        tests[label] = {"stable_frac": round(a / len(stable), 3), "background_frac": round((a + c) / len(allp), 3),
                        "odds_ratio": round(float(orr), 3), "p": float(p)}

    direction = (stable.groupby(["highest_in", "lowest_in"]).size().rename("n").reset_index()
                 .sort_values("n", ascending=False))
    summary = {
        "n_probes_in_data": len(probes),
        "n_probes_not_in_annotation": len(missing),
        "missing_examples": missing[:10],
        "profile_all_probes": profile(allp),
        "profile_prefiltered_1000": profile(out),
        "profile_stable": profile(stable),
        "stable_low_mapping_quality": stable.loc[stable["low_mapping_quality"], "feature"].tolist(),
        "stable_intergenic": int((stable["region"] == "intergenic").sum()),
        "stable_unique_primary_genes": int(stable.loc[stable["primary_gene"] != "", "primary_gene"].nunique()),
        "stable_primary_gene_in_mrna_data": int(stable["primary_gene_in_mrna_data"].sum()),
        "stable_context_vs_all_probes_fisher": tests,
        "stable_direction_highest_lowest": direction.to_dict("records"),
        "stable_by_highest_in": stable["highest_in"].value_counts().to_dict(),
        "stable_by_lowest_in": stable["lowest_in"].value_counts().to_dict(),
        "promoter_window_bp": PROMOTER_BP,
    }
    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=str)

    pd.set_option("display.width", 200)
    print("probes in data:", len(probes), "| missing from annotation:", len(missing))
    print("all probes:", profile(allp))
    print("stable   :", profile(stable))
    print("fisher (stable vs all):", json.dumps(tests))
    print("stable highest_in:", summary["stable_by_highest_in"], "| lowest_in:", summary["stable_by_lowest_in"])
    print("low-mapQ stable:", summary["stable_low_mapping_quality"])
    print(stable[["feature", "primary_gene", "region", "dist_to_tss", "cgi_context", "highest_in", "lowest_in",
                  "range_of_means", "n_cv_folds_stable"]].head(30).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
