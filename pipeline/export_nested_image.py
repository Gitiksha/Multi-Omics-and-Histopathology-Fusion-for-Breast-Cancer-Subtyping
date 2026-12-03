"""Write kaggle_upload_nested_image/ for the nested slide predictions: UNI embeddings, patch masks, labels
and CV folds of the 576 training patients (the test set is not exported).

Run: python pipeline/export_nested_image.py
"""
import os
import shutil

import h5py
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "kaggle_upload_nested_image")


def main():
    os.makedirs(OUT, exist_ok=True)
    with h5py.File(os.path.join(HERE, "out", "dataset_v2.h5"), "r") as h:
        split = np.array([x.decode() for x in h["split"][:]])
        tr = np.where(split == "train")[0]
        pid = np.array([x.decode() for x in h["patient_ids"][:]])
        y = h["labels"][:].astype(np.int64)[tr]
        fold = h["cv_fold"][:].astype(int)[tr]
        mask_h = (h["image/kmeans_idx"][:] >= 0)[tr]
    with h5py.File(os.path.join(HERE, "out", "uni_kmeans_v2.h5"), "r") as u:
        assert [x.decode() for x in u["patient_ids"][:]] == list(pid)
        mask = u["mask"][:].astype(bool)[tr]
        assert np.array_equal(mask, mask_h)
        X = u["emb_norm"][:][tr]

    ref = np.load(os.path.join(HERE, "results", "slide_model_uni", "oof_B_gated_abmil_norm.npz"))
    s1 = np.load(os.path.join(HERE, "results", "omics_feature_selection", "mirna", "oof_proba.npz"))
    for z in (ref, s1):
        assert np.array_equal(z["patient_ids"], pid[tr]) and np.array_equal(z["fold"], fold)
        assert np.array_equal(z["y"], y)
    print("train patients", len(tr), "| folds", np.bincount(fold).tolist(), "| X", X.shape, X.dtype)

    np.savez(os.path.join(OUT, "nested_image_input.npz"), X=X, mask=mask, y=y, fold=fold,
             patient_ids=pid[tr], outer_oof_stored=ref["proba"])
    shutil.copy(os.path.join(HERE, "pipeline", "slide_nested_cv.py"), OUT)
    for f in sorted(os.listdir(OUT)):
        print("  {:28s} {:8.1f} MB".format(f, os.path.getsize(os.path.join(OUT, f)) / 1e6))


if __name__ == "__main__":
    main()
