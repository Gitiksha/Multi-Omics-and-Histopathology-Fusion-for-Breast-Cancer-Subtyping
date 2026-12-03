"""Merge the UNI parts into out/uni_kmeans_v2.h5, in the patient and patch order of out/dataset_v2.h5.

Run: python pipeline/collect_uni_embeddings.py <folder with uni_parts> [<more folders>]
"""
import glob
import json
import os
import sys

import h5py
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(dirs):
    files = {}
    for d in dirs:
        for p in glob.glob(os.path.join(d, "**", "*.npz"), recursive=True):
            files[os.path.basename(p)[:-4]] = p
    inp = np.load(os.path.join(HERE, "kaggle_upload_uni", "uni_input.npz"))
    pids, mask_in = list(inp["patient_ids"]), inp["mask"]
    n, k = mask_in.shape
    raw = np.zeros((n, k, 1024), np.float16)
    norm = np.zeros((n, k, 1024), np.float16)
    avail = np.zeros(n, np.uint8)
    metas = []
    for i, pid in enumerate(pids):
        if pid not in files:
            metas.append("")
            continue
        z = np.load(files[pid])
        assert np.array_equal(z["mask"].astype(bool), mask_in[i]), pid
        raw[i], norm[i], avail[i] = z["emb_raw"], z["emb_norm"], 1
        metas.append(str(z["meta"]))
    out = os.path.join(HERE, "out", "uni_kmeans_v2.h5")
    with h5py.File(out, "w") as h:
        h["patient_ids"] = np.array(pids, dtype="S")
        h["mask"] = mask_in.astype(np.uint8)
        h["available"] = avail
        h.create_dataset("emb_raw", data=raw, chunks=(1, k, 1024), compression="lzf")
        h.create_dataset("emb_norm", data=norm, chunks=(1, k, 1024), compression="lzf")
        h["meta"] = np.array(metas, dtype="S")
        h.attrs["description"] = ("UNI (MahmoodLab/uni, ViT-L/16) embeddings of the 500 k-means patches of "
                                  "dataset_v2.h5; each 512px@20x patch = mean of 4 tiles 256px resized to 224px. "
                                  "Slot order = image/kmeans_idx; use image/kmeans_weights from dataset_v2.h5.")
    cos = [json.loads(m)["resnet_check_cos"] for m in metas if m]
    cos = [c for c in cos if c is not None]
    print("patients with UNI:", int(avail.sum()), "/", n, "| missing:", [p for p, a in zip(pids, avail) if not a][:10])
    if cos:
        print("ResNet reproduction cosine: min {:.4f} mean {:.4f}".format(min(cos), float(np.mean(cos))))
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1:] or [os.path.join(HERE, "out", "uni_parts")])
