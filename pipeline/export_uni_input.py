"""Write kaggle_upload_uni/ for the UNI step: the slide file and the coordinates of each patient's 500
k-means patches (uni_input.npz) and the code needed on the GPU machine. Reads out/dataset_v2.h5 only.

Run: python pipeline/export_uni_input.py
"""
import os
import shutil

import h5py
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "kaggle_upload_uni")
N_CHECK = 20


def main():
    os.makedirs(OUT, exist_ok=True)
    cohort = pd.read_csv(os.path.join(HERE, "out", "cohort.csv"), index_col="patient_id")
    meta = pd.read_csv(os.path.join(HERE, "out", "image_meta_v2.csv"), index_col="patient_id")
    with h5py.File(os.path.join(HERE, "out", "dataset_v2.h5"), "r") as h:
        pids = np.array([x.decode() for x in h["patient_ids"][:]])
        idx = h["image/kmeans_idx"][:]
        coords_all = h["image/coords"][:]
        off = h["image/patch_offsets"][:]
        mask = idx >= 0
        coords = np.full(idx.shape + (2,), -1, dtype=np.int32)
        coords[mask] = coords_all[idx[mask]]
        check = np.zeros((N_CHECK, idx.shape[1], 512), dtype=np.float16)
        for i in range(N_CHECK):
            block = h["image/emb_norm"][off[i]:off[i + 1]]
            m = mask[i]
            assert np.all((idx[i][m] >= off[i]) & (idx[i][m] < off[i + 1]))
            check[i][m] = block[idx[i][m] - off[i]]
    assert list(pids) == list(cohort.index), "patient order differs between h5 and cohort.csv"
    np.savez_compressed(
        os.path.join(OUT, "uni_input.npz"),
        patient_ids=pids,
        slide_file_id=cohort["slide_file_id"].values.astype(str),
        slide_file_name=cohort["slide_file_name"].values.astype(str),
        slide_file_size=cohort["slide_file_size"].values.astype(np.int64),
        seed=np.arange(len(pids), dtype=np.int64),
        lenient=meta.loc[pids, "lenient_tissue"].values.astype(np.int8),
        coords=coords, mask=mask,
        check_emb_norm=check)
    for f in ("config.py", "slide_patches_resnet.py", "slide_embed_uni.py"):
        shutil.copy(os.path.join(HERE, "pipeline", f), os.path.join(OUT, f))
    print("patients", len(pids), "| patches", int(mask.sum()), "| wrote", OUT)
    for f in sorted(os.listdir(OUT)):
        print("  {:22s} {:8.1f} MB".format(f, os.path.getsize(os.path.join(OUT, f)) / 1e6))


if __name__ == "__main__":
    main()
