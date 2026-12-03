"""Download the six omics data types of the cohort from GDC and parse them into one matrix per data type.
Features that are empty or constant in the training patients are removed. Downloads are cached in
out/parsed/, so an interrupted run resumes. Reads out/cohort.csv; writes out/omics_v2.h5.

Run: python pipeline/download_omics.py
"""
import os
import io
import json
import time
import tarfile
import requests
import numpy as np
import pandas as pd
import h5py

import config as C

PARSED = os.path.join(C.OUT_DIR, "parsed")
BATCH = {"mrna": 80, "methylation": 40, "mirna": 200, "cnv": 80, "mutation": 200, "rppa": 200}
NON_SILENT = {"Missense_Mutation", "Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins",
              "In_Frame_Del", "In_Frame_Ins", "Splice_Site", "Translation_Start_Site", "Nonstop_Mutation"}


def fetch(file_ids, retries=6):
    for attempt in range(1, retries + 1):
        try:
            if len(file_ids) == 1:
                r = requests.get(C.GDC_DATA + "/" + file_ids[0], timeout=600)
                r.raise_for_status()
                return {file_ids[0]: (None, r.content)}
            r = requests.post(C.GDC_DATA, json={"ids": list(file_ids)}, timeout=1800)
            r.raise_for_status()
            out = {}
            with tarfile.open(fileobj=io.BytesIO(r.content), mode="r:gz") as tar:
                for m in tar.getmembers():
                    if m.isfile() and "/" in m.name:
                        fid, fname = m.name.split("/", 1)
                        out[fid] = (fname, tar.extractfile(m).read())
            missing = set(file_ids) - set(out)
            if missing:
                raise IOError("{} files missing from archive".format(len(missing)))
            return out
        except Exception as e:
            print("    download attempt {}/{} failed: {}".format(attempt, retries, e))
            time.sleep(min(60, 5 * attempt))
    raise RuntimeError("giving up on batch of {} files".format(len(file_ids)))


def parse_mrna(b):
    df = pd.read_csv(io.BytesIO(b), sep="\t", comment="#")
    df = df[df["gene_type"] == "protein_coding"]
    return df.set_index("gene_id")["tpm_unstranded"].astype(float)


def parse_methylation(b, probes):
    s = pd.read_csv(io.BytesIO(b), sep="\t", header=None, names=["probe", "beta"],
                    na_values=["NA"], index_col=0)["beta"]
    return s.reindex(probes).astype(float)


def parse_mirna(b):
    df = pd.read_csv(io.BytesIO(b), sep="\t")
    return df.set_index("miRNA_ID")["reads_per_million_miRNA_mapped"].astype(float)


def parse_cnv(b):
    df = pd.read_csv(io.BytesIO(b), sep="\t")
    return df.set_index("gene_id")["copy_number"].astype(float)


def parse_mutation(b):
    df = pd.read_csv(io.BytesIO(b), sep="\t", comment="#", compression="gzip",
                     usecols=["Hugo_Symbol", "Variant_Classification"], low_memory=False)
    df = df[df["Variant_Classification"].isin(NON_SILENT)]
    genes = pd.Series(1.0, index=sorted(set(df["Hugo_Symbol"])))
    genes["__TMB__"] = float(len(df))
    return genes


def parse_rppa(b):
    df = pd.read_csv(io.BytesIO(b), sep="\t")
    return df.groupby("peptide_target")["protein_expression"].mean().astype(float)


def shared_methylation_probes(cohort):
    path = os.path.join(PARSED, "methylation_shared_probes.txt")
    if os.path.exists(path):
        return open(path).read().split()
    probe_sets = {}
    for plat in ["27K", "450K"]:
        fid = cohort[cohort["meth_platform"] == plat]["methylation_file_id"].iloc[0]
        b = fetch([fid])[fid][1]
        probe_sets[plat] = set(pd.read_csv(io.BytesIO(b), sep="\t", header=None, usecols=[0])[0])
    shared = sorted(probe_sets["27K"] & probe_sets["450K"])
    print("  methylation: 27K has {} probes, 450K has {}, shared {}".format(
        len(probe_sets["27K"]), len(probe_sets["450K"]), len(shared)))
    with open(path, "w") as f:
        f.write("\n".join(shared))
    return shared


def build_raw_matrix(name, cohort):
    final = os.path.join(PARSED, name + "_raw.pkl")
    if os.path.exists(final):
        return pd.read_pickle(final)
    sub = cohort[cohort[name + "_file_id"].notna()]
    ids, pids = list(sub[name + "_file_id"]), list(sub.index)
    probes = shared_methylation_probes(cohort) if name == "methylation" else None
    parser = {"mrna": parse_mrna, "mirna": parse_mirna, "cnv": parse_cnv,
              "mutation": parse_mutation, "rppa": parse_rppa,
              "methylation": lambda b: parse_methylation(b, probes)}[name]

    bdir = os.path.join(PARSED, name + "_batches")
    os.makedirs(bdir, exist_ok=True)
    n_batches = (len(ids) + BATCH[name] - 1) // BATCH[name]
    parts = []
    for k in range(n_batches):
        bpath = os.path.join(bdir, "batch_{:03d}.pkl".format(k))
        if not os.path.exists(bpath):
            chunk_ids = ids[k * BATCH[name]:(k + 1) * BATCH[name]]
            chunk_pids = pids[k * BATCH[name]:(k + 1) * BATCH[name]]
            print("  {} batch {}/{} ({} files)".format(name, k + 1, n_batches, len(chunk_ids)))
            files = fetch(chunk_ids)
            rows = {pid: parser(files[fid][1]) for fid, pid in zip(chunk_ids, chunk_pids)}
            pd.DataFrame(rows).T.to_pickle(bpath)
        parts.append(pd.read_pickle(bpath))
    raw = pd.concat(parts, axis=0)
    if name == "mutation":
        raw = raw.fillna(0.0)
    raw.to_pickle(final)
    return raw


def drop_empty_constant(X, train):
    tr = X.loc[[p for p in train if p in X.index]]
    keep = (tr.notna().sum() > 0) & (tr.nunique(dropna=True) > 1)
    return X.loc[:, keep]


def process(name, raw, train, coding_genes):
    if name == "mrna":
        X = np.log2(raw + 1)
        note = "log2(TPM+1), all protein-coding genes (HDLSS, no variance trimming)"
    elif name == "methylation":
        X = raw
        note = "beta values on the probes shared by the 27K and 450K chips (HDLSS)"
    elif name == "mirna":
        X = np.log2(raw + 1)
        note = "log2(RPM+1), all miRNAs (HDLSS)"
    elif name == "cnv":
        X = np.log2(raw.clip(0, 10) + 1)
        note = "ASCAT3 total copy number, all genes, clipped [0,10], log2(cn+1) (HDLSS)"
    elif name == "mutation":
        tmb = np.log2(raw["__TMB__"] + 1).rename("TMB_log2")
        X = pd.concat([raw.drop(columns="__TMB__"), tmb], axis=1)
        note = "binary non-silent mutation for every mutated gene + log2 TMB (HDLSS)"
    elif name == "rppa":
        X = raw
        note = "RPPA protein expression, all peptide targets; NaN where a protein was not measured"
    n0 = X.shape[1]
    X = drop_empty_constant(X, train)
    note += "; removed {} empty/constant features".format(n0 - X.shape[1])
    return X, note


def main():
    os.makedirs(PARSED, exist_ok=True)
    cohort = pd.read_csv(os.path.join(C.OUT_DIR, "cohort.csv"), index_col="patient_id")
    pids = list(cohort.index)
    train = list(cohort.index[cohort["split"] == "train"])

    raws = {}
    for name in C.CORE_OMICS + C.OPTIONAL_OMICS:
        print("\n== {} ==".format(name))
        raws[name] = build_raw_matrix(name, cohort)
        print("  raw matrix: {} patients x {} features".format(*raws[name].shape))
    coding_genes = set(raws["mrna"].columns)

    out_path = os.path.join(C.OUT_DIR, "omics_v2.h5")
    notes = {}
    with h5py.File(out_path, "w") as h5:
        h5.create_dataset("patient_ids", data=np.array(pids, dtype="S"))
        for name in C.CORE_OMICS + C.OPTIONAL_OMICS:
            X, note = process(name, raws[name], train, coding_genes)
            available = np.array([p in X.index for p in pids])
            full = X.reindex(pids).astype("float32")
            g = h5.create_group(name)
            g.create_dataset("X", data=full.values, compression="gzip")
            g.create_dataset("features", data=np.array([str(c) for c in full.columns], dtype="S"))
            g.create_dataset("available", data=available.astype("uint8"))
            g.attrs["preprocessing"] = note
            nan_feats = int(full.loc[available].isna().any(axis=0).sum())
            notes[name] = {"n_features": int(full.shape[1]), "n_available": int(available.sum()),
                           "n_raw_features": int(raws[name].shape[1]),
                           "n_features_with_some_nan": nan_feats, "preprocessing": note}
            print("  {:12s} -> {:5d} features, {} patients available".format(name, full.shape[1], available.sum()))

    with open(os.path.join(C.OUT_DIR, "omics_summary_v2.json"), "w") as f:
        json.dump(notes, f, indent=2)
    print("\nWrote", out_path)


if __name__ == "__main__":
    main()
