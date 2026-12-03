"""Write kaggle_upload_uni_allcheck/ for the all-patch check: 12 training patients per subtype (48), the
coordinates of all their usable patches and the position of their 500 k-means patches.

Run: python pipeline/export_uni_allcheck.py
"""
import os
import shutil

import h5py
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "kaggle_upload_uni_allcheck")
PER_CLASS, SEED = 12, 7


def main():
    os.makedirs(OUT, exist_ok=True)
    cohort = pd.read_csv(os.path.join(HERE, "out", "cohort.csv"), index_col="patient_id")
    meta = pd.read_csv(os.path.join(HERE, "out", "image_meta_v2.csv"), index_col="patient_id")
    rng = np.random.default_rng(SEED)
    with h5py.File(os.path.join(HERE, "out", "dataset_v2.h5"), "r") as h:
        pids = np.array([x.decode() for x in h["patient_ids"][:]])
        split = np.array([x.decode() for x in h["split"][:]])
        y = h["labels"][:]
        off = h["image/patch_offsets"][:]
        kidx = h["image/kmeans_idx"][:]
        keep = h["image/keep"][:].astype(bool)
        coords = h["image/coords"][:]
    rows = []
    for c in range(4):
        cand = np.where((split == "train") & (y == c))[0]
        rows += sorted(rng.choice(cand, PER_CLASS, replace=False).tolist())
    rows = np.array(rows)
    all_xy, all_off, km_pos, km_mask = [], [0], np.full((len(rows), 500), -1, np.int32), kidx[rows] >= 0
    for j, i in enumerate(rows):
        local_keep = np.where(keep[off[i]:off[i + 1]])[0]
        all_xy.append(coords[off[i]:off[i + 1]][local_keep])
        all_off.append(all_off[-1] + len(local_keep))
        loc = kidx[i][km_mask[j]] - off[i]
        pos = np.searchsorted(local_keep, loc)
        assert np.array_equal(local_keep[pos], loc), "k-means patch not among kept patches"
        km_pos[j][km_mask[j]] = pos
    n_kept = np.diff(all_off)
    np.savez_compressed(
        os.path.join(OUT, "allcheck_input.npz"),
        rows=rows, patient_ids=pids[rows], labels=y[rows],
        slide_file_id=cohort.loc[pids[rows], "slide_file_id"].values.astype(str),
        slide_file_name=cohort.loc[pids[rows], "slide_file_name"].values.astype(str),
        slide_file_size=cohort.loc[pids[rows], "slide_file_size"].values.astype(np.int64),
        seed=rows.astype(np.int64), lenient=meta.loc[pids[rows], "lenient_tissue"].values.astype(np.int8),
        coords=np.concatenate(all_xy).astype(np.int32), offsets=np.array(all_off, np.int64),
        kmeans_pos=km_pos, kmeans_mask=km_mask)
    for f in ("config.py", "slide_patches_resnet.py", "slide_embed_uni.py", "slide_uni_allpatch_check.py"):
        shutil.copy(os.path.join(HERE, "pipeline", f), os.path.join(OUT, f))
    print("patients", len(rows), "| per class", np.bincount(y[rows]).tolist(),
          "| kept patches total", int(n_kept.sum()), "| per patient median", int(np.median(n_kept)),
          "max", int(n_kept.max()))
    for f in sorted(os.listdir(OUT)):
        print("  {:26s} {:7.2f} MB".format(f, os.path.getsize(os.path.join(OUT, f)) / 1e6))


if __name__ == "__main__":
    main()
