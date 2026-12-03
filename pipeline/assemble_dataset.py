"""Merge out/cohort.csv, out/omics_v2.h5 and the per-patient slide parts into out/dataset_v2.h5, with the
fixed split and CV folds. Patients without a slide part are kept and flagged. Slide parts are read from
BRCA_OUT/image_parts_v2, from attached /kaggle/input folders, or from the folders in BRCA_PARTS_DIRS.

Run: python pipeline/assemble_dataset.py
"""
import os
import glob
import json
import time
import numpy as np
import pandas as pd
import h5py

import config as C


def find_parts():
    dirs = [os.path.join(C.OUT_DIR, C.PARTS_NAME)]
    dirs += glob.glob("/kaggle/input/**/{}".format(C.PARTS_NAME), recursive=True)
    dirs += [d for d in os.environ.get("BRCA_PARTS_DIRS", "").split(os.pathsep) if d]
    parts = {}
    for d in dirs:
        for p in glob.glob(os.path.join(d, "*.npz")):
            parts.setdefault(os.path.basename(p)[:-4], p)
    return parts


def main():
    cohort = pd.read_csv(os.path.join(C.OUT_DIR, "cohort.csv"), index_col="patient_id")
    pids = list(cohort.index)
    omics_path = os.environ.get("BRCA_OMICS", os.path.join(C.OUT_DIR, "omics_v2.h5"))
    parts = find_parts()
    print("patients: {} | image parts found: {}".format(len(pids), sum(p in parts for p in pids)))

    out_h5 = os.path.join(C.OUT_DIR, "dataset_v2.h5")
    n = len(pids)
    image_meta = {}
    with h5py.File(out_h5, "w") as out, h5py.File(omics_path, "r") as om:
        assert [x.decode() for x in om["patient_ids"][:]] == pids, "omics.h5 patient order != cohort.csv"
        out.create_dataset("patient_ids", data=np.array(pids, dtype="S"))
        out.create_dataset("labels", data=cohort["label"].values.astype("int8"))
        out.create_dataset("subtypes", data=cohort["subtype"].values.astype("S"))
        out.create_dataset("split", data=cohort["split"].values.astype("S"))
        out.create_dataset("cv_fold", data=cohort["cv_fold"].values.astype("int8"))
        out.create_dataset("meth_platform", data=cohort["meth_platform"].values.astype("S"))

        og = out.create_group("omics")
        omics_info = {}
        for view in C.CORE_OMICS + C.OPTIONAL_OMICS:
            g = og.create_group(view)
            for key in ["X", "features", "available"]:
                g.create_dataset(key, data=om[view][key][:], compression="gzip" if key == "X" else None)
            g.attrs["preprocessing"] = om[view].attrs["preprocessing"]
            omics_info[view] = {"n_features": int(om[view]["X"].shape[1]),
                                "n_available": int(om[view]["available"][:].sum()),
                                "required": view in C.CORE_OMICS,
                                "preprocessing": om[view].attrs["preprocessing"]}

        ig = out.create_group("image")
        emb_raw = ig.create_dataset("emb_raw", shape=(0, 512), maxshape=(None, 512), dtype="float16", chunks=(2048, 512))
        emb_norm = ig.create_dataset("emb_norm", shape=(0, 512), maxshape=(None, 512), dtype="float16", chunks=(2048, 512))
        coords = ig.create_dataset("coords", shape=(0, 2), maxshape=(None, 2), dtype="int32", chunks=(8192, 2))
        sharp = ig.create_dataset("sharpness", shape=(0,), maxshape=(None,), dtype="float32", chunks=(8192,))
        tissue = ig.create_dataset("tissue", shape=(0,), maxshape=(None,), dtype="float32", chunks=(8192,))
        keepds = ig.create_dataset("keep", shape=(0,), maxshape=(None,), dtype="uint8", chunks=(8192,))
        offsets = np.zeros(n + 1, dtype="int64")
        k_idx = np.full((n, C.KMEANS_K), -1, dtype="int32")
        k_w = np.zeros((n, C.KMEANS_K), dtype="float32")
        available = np.zeros(n, dtype="uint8")
        macenko_ok = np.zeros(n, dtype="uint8")
        base_mag = np.full(n, np.nan, dtype="float32")
        total = 0
        for i, pid in enumerate(pids):
            if pid in parts:
                d = np.load(parts[pid])
                m = json.loads(str(d["meta"]))
                p = len(d["emb_raw"])
                for ds, arr in [(emb_raw, d["emb_raw"]), (emb_norm, d["emb_norm"]), (coords, d["coords"]),
                              (sharp, d["sharp"]), (tissue, d["tissue"]), (keepds, d["keep"])]:
                    ds.resize(total + p, axis=0)
                    ds[total:total + p] = arr
                sel = d["kmeans_idx"]
                k_idx[i, :len(sel)] = sel + total
                k_w[i, :len(sel)] = d["kmeans_weights"]
                available[i], macenko_ok[i], base_mag[i] = 1, m.get("macenko_ok", 0), m.get("base_mag", np.nan)
                total += p
            offsets[i + 1] = total
        ig.create_dataset("patch_offsets", data=offsets)
        ig.create_dataset("kmeans_idx", data=k_idx)
        ig.create_dataset("kmeans_weights", data=k_w)
        ig.create_dataset("available", data=available)
        ig.create_dataset("macenko_ok", data=macenko_ok)
        ig.create_dataset("base_mag", data=base_mag)
        image_meta = {"n_available": int(available.sum()), "total_patches": int(total),
                      "patches_kept_by_filter": int(keepds[:].sum()),
                      "macenko_ok": int(macenko_ok.sum()),
                      "missing_patients": [p for p, a in zip(pids, available) if not a]}

    summary = json.load(open(os.path.join(C.OUT_DIR, "cohort_summary.json")))
    manifest = {
        "name": "TCGA-BRCA multimodal (6 omics + H&E) PAM50 dataset",
        "version": C.VERSION,
        "created": time.strftime("%Y-%m-%d"),
        "sources": {
            "omics_platforms": "TCGA Network, Nature 2012 (doi:10.1038/nature11412) -- the 6 platforms",
            "imaging_method": "Borji et al. 2026 (arXiv:2604.01798) -- FFPE WSI patch pipeline",
            "data": "GDC (api.gdc.cancer.gov) harmonized files; PAM50 labels from cBioPortal " + C.CBIO_STUDY,
        },
        "cohort": {
            "n_patients": n,
            "classes": {str(i): c for i, c in enumerate(C.CLASSES)},
            "class_counts": summary["class_counts"],
            "dropped": "Normal-like PAM50 subtype excluded (matches baseline paper's 4 classes)",
            "inclusion": "primary tumor; mRNA (STAR), methylation (27K or 450K), miRNA, CNV (ASCAT3), "
                         "somatic mutation (MAF), FFPE diagnostic slide; RPPA optional",
            "split": "fixed stratified 70/30 train/test, seed {}; plus 5 stratified CV folds".format(C.SPLIT_SEED),
            "split_counts": summary["split_counts"],
            "meth_platform_counts": summary["meth_platform_counts"],
        },
        "omics": omics_info,
        "image": {
            **image_meta,
            "slides": "FFPE diagnostic (DX) slides only",
            "magnification": "{}x; {}px patches, fed to the CNN at native {}px (no resize/letterbox)".format(
                C.TARGET_MAG, C.PATCH_PX, C.MODEL_PX),
            "tissue_filter": "gray<200 fraction >= {} (fallback for pale slides: >= {} with gray<225 or saturated)".format(
                C.TISSUE_MIN, C.TISSUE_MIN_LENIENT),
            "sharpness_filter": "adaptive per slide: keep patches with Laplacian variance (2x-downsampled gray) >= "
                                "max({}, min({}, {} x slide median)); a slide always keeps its {} sharpest patches at least. "
                                "image/keep marks the passing patches; image/sharpness stores the raw score so any other "
                                "threshold can be applied later".format(C.BLUR_FLOOR, C.BLUR_MAX_THR, C.BLUR_REL, C.MIN_KEEP),
            "stain_normalization": "Macenko (emb_norm); emb_raw is unnormalized. macenko_ok=0 -> emb_norm copies emb_raw",
            "embedding": "frozen ImageNet ResNet-18, 512-d, float16, embeddings only (no pixels stored)",
            "patches_per_slide": "NO cap: every patch with enough tissue is embedded and stored (flagged by image/keep)",
            "selection": "k-means (k={}) on L2-normalized emb_norm of the kept patches; nearest patch to each center; "
                         "weights = cluster size fraction".format(C.KMEANS_K),
            "deviations_from_baseline_paper": "20x instead of 40x; adaptive instead of fixed sharpness threshold; "
                                              "k-means instead of NSGA-II + MC-dropout. All patch embeddings are stored so "
                                              "NSGA-II can be run later from this file.",
        },
        "values": "omics stored transformed but UNSCALED; scale with training statistics at load time (load_dataset.py). "
                  "Rows for unavailable views are NaN; use each view's 'available' mask.",
        "schema": {
            "patient_ids/labels/subtypes/split/cv_fold/meth_platform": "(N,)",
            "omics/<view>/X": "(N, F) float32, NaN = gap or unavailable view", "omics/<view>/features": "(F,)", "omics/<view>/available": "(N,) uint8",
            "image/emb_raw, image/emb_norm": "(total_patches, 512) float16",
            "image/coords": "(total_patches, 2) level-0 x,y of each patch",
            "image/sharpness, image/tissue, image/keep": "(total_patches,) per-patch sharpness score, tissue fraction, passes-filter flag",
            "image/patch_offsets": "(N+1,) patient i's patches are rows offsets[i]:offsets[i+1]",
            "image/kmeans_idx": "(N, {}) global patch row indices, -1 = padding".format(C.KMEANS_K),
            "image/kmeans_weights": "(N, {}) cluster-size weights, 0 = padding".format(C.KMEANS_K),
            "image/available, image/macenko_ok, image/base_mag": "(N,)",
        },
    }
    with open(os.path.join(C.OUT_DIR, "manifest_v2.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("Wrote {} ({:.2f} GB) and manifest.json".format(out_h5, os.path.getsize(out_h5) / 1e9))
    if image_meta["missing_patients"]:
        print("Patients without image data: {}".format(len(image_meta["missing_patients"])))


if __name__ == "__main__":
    main()
