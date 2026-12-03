"""Select the cohort. Queries GDC metadata and the cBioPortal PAM50 labels, keeps primary tumours with
mRNA, methylation, miRNA, copy number, mutation and a diagnostic slide (RPPA optional), drops Normal-like
tumours, chooses one file per patient and data type, and assigns the train/test split and CV folds.
Writes out/cohort.csv and out/cohort_summary.json.

Run: python pipeline/build_cohort.py
"""
import os
import re
import json
import requests
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold

import config as C


def gdc_files(filters, fields):
    payload = {"filters": {"op": "and", "content": filters}, "fields": ",".join(fields), "size": 20000}
    r = requests.post(C.GDC_FILES, json=payload, timeout=180)
    r.raise_for_status()
    return r.json()["data"]["hits"]


def eq(field, value):
    return {"op": "=", "content": {"field": field, "value": value}}


BASE = [eq("cases.project.project_id", C.PROJECT), eq("cases.samples.sample_type", "Primary Tumor")]
FIELDS = ["file_id", "file_name", "file_size", "platform", "cases.submitter_id",
          "cases.samples.submitter_id", "cases.samples.sample_type"]


def tumor_barcode(hit):
    for case in hit.get("cases", []):
        for s in case.get("samples", []):
            if s.get("sample_type") == "Primary Tumor":
                return s["submitter_id"]
    return None


def pick_one_per_patient(hits, platform_priority=None):
    rank = {p: i for i, p in enumerate(platform_priority or [])}
    rows = []
    for h in hits:
        bc = tumor_barcode(h)
        if bc is None:
            continue
        rows.append({"patient_id": h["cases"][0]["submitter_id"], "barcode": bc,
                     "platform": h.get("platform"), "platform_rank": rank.get(h.get("platform"), 0),
                     "file_id": h["file_id"], "file_name": h["file_name"], "file_size": h["file_size"]})
    df = pd.DataFrame(rows).sort_values(["patient_id", "platform_rank", "barcode", "file_name"])
    return df.drop_duplicates("patient_id", keep="first").set_index("patient_id")


def omics_table(name):
    spec = C.OMICS[name]
    filters = BASE + [eq("data_type", spec["data_type"])]
    if "workflow" in spec:
        filters.append(eq("analysis.workflow_type", spec["workflow"]))
    if "platform_priority" in spec:
        filters.append({"op": "in", "content": {"field": "platform", "value": spec["platform_priority"]}})
    return pick_one_per_patient(gdc_files(filters, FIELDS), spec.get("platform_priority"))


def slide_table():
    hits = gdc_files(BASE + [eq("data_type", "Slide Image"), eq("experimental_strategy", "Diagnostic Slide")], FIELDS)
    rows = []
    for h in hits:
        m = re.search(r"-DX(\d+)", h["file_name"])
        rows.append({"patient_id": h["cases"][0]["submitter_id"], "dx_num": int(m.group(1)) if m else 99,
                     "file_id": h["file_id"], "file_name": h["file_name"], "file_size": h["file_size"]})
    df = pd.DataFrame(rows).sort_values(["patient_id", "dx_num", "file_size"])
    return df.drop_duplicates("patient_id", keep="first").set_index("patient_id")


def pam50_labels():
    url = "https://www.cbioportal.org/api/studies/{}/clinical-data".format(C.CBIO_STUDY)
    r = requests.get(url, params={"clinicalDataType": "PATIENT", "projection": "SUMMARY"}, timeout=180)
    r.raise_for_status()
    rows = [{"patient_id": d["patientId"], "subtype": d["value"]}
            for d in r.json() if d["clinicalAttributeId"] == "SUBTYPE"]
    df = pd.DataFrame(rows).drop_duplicates("patient_id").set_index("patient_id")
    return df[df["subtype"].isin(C.CLASSES)]


def main():
    os.makedirs(C.OUT_DIR, exist_ok=True)
    tables = {}
    for name in C.CORE_OMICS + C.OPTIONAL_OMICS:
        tables[name] = omics_table(name)
        print("{:12s} primary-tumor patients: {}".format(name, len(tables[name])))
    slides = slide_table()
    print("{:12s} primary-tumor patients: {}".format("dx_slide", len(slides)))
    labels = pam50_labels()
    print("{:12s} patients (Normal-like dropped): {}".format("pam50", len(labels)))

    cohort = set(labels.index)
    print("\nCumulative:")
    print("  labeled                    {}".format(len(cohort)))
    for name in C.CORE_OMICS:
        cohort &= set(tables[name].index)
        print("  + {:24s} {}".format(name, len(cohort)))
    cohort &= set(slides.index)
    print("  + {:24s} {}".format("dx_slide", len(cohort)))
    cohort = sorted(cohort)

    df = labels.loc[cohort].copy()
    df["label"] = df["subtype"].map({c: i for i, c in enumerate(C.CLASSES)})
    for name in C.CORE_OMICS + C.OPTIONAL_OMICS:
        t = tables[name].reindex(cohort)
        df[name + "_file_id"] = t["file_id"]
        df[name + "_file_name"] = t["file_name"]
        df[name + "_barcode"] = t["barcode"]
        df[name + "_file_size"] = t["file_size"]
    df["rppa_available"] = df["rppa_file_id"].notna().astype(int)
    df["meth_platform"] = tables["methylation"].reindex(cohort)["platform"].map(
        {"Illumina Human Methylation 450": "450K", "Illumina Human Methylation 27": "27K"})
    s = slides.reindex(cohort)
    df["slide_file_id"] = s["file_id"]
    df["slide_file_name"] = s["file_name"]
    df["slide_file_size"] = s["file_size"]

    idx = df.index.values
    tr, te = train_test_split(idx, test_size=C.TEST_FRACTION, random_state=C.SPLIT_SEED, stratify=df["label"])
    df["split"] = "train"
    df.loc[te, "split"] = "test"
    df["cv_fold"] = -1
    skf = StratifiedKFold(n_splits=C.N_CV_FOLDS, shuffle=True, random_state=C.SPLIT_SEED)
    for k, (_, fold_idx) in enumerate(skf.split(idx, df["label"])):
        df.iloc[fold_idx, df.columns.get_loc("cv_fold")] = k

    df.index.name = "patient_id"
    df.to_csv(os.path.join(C.OUT_DIR, "cohort.csv"))

    gb = lambda col: round(float(df[col].fillna(0).sum()) / 1e9, 2)
    summary = {
        "n_patients": len(df),
        "rppa_available": int(df["rppa_available"].sum()),
        "meth_platform_counts": df["meth_platform"].value_counts().to_dict(),
        "class_counts": df["subtype"].value_counts().to_dict(),
        "split_counts": df["split"].value_counts().to_dict(),
        "download_gb": {n: gb(n + "_file_size") for n in C.CORE_OMICS + C.OPTIONAL_OMICS} | {"slides": gb("slide_file_size")},
    }
    with open(os.path.join(C.OUT_DIR, "cohort_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n" + json.dumps(summary, indent=2))
    print("\nWrote", os.path.join(C.OUT_DIR, "cohort.csv"))


if __name__ == "__main__":
    main()
