"""Load out/dataset_v2.h5 for modelling: omics blocks scaled with training-set statistics, availability
masks, slide patch embeddings, labels and the fixed split.

Usage:
    from load_dataset import load
    d = load("out/dataset_v2.h5")
"""
import json
import numpy as np
import h5py


def _minmax_train(X, train_rows, avail):
    tr = X[train_rows]
    med = np.nanmedian(tr, axis=0)
    X = np.where(np.isnan(X), med, X)
    tr = X[train_rows]
    lo, hi = tr.min(axis=0), tr.max(axis=0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    out = np.clip((X - lo) / span, 0.0, 1.0)
    out[~avail] = 0.0
    return out.astype(np.float32)


def load(path="dataset_v2.h5", views=None, image="kmeans", image_kind="norm", scale=True):
    out = {}
    with h5py.File(path, "r") as h5:
        out["patient_ids"] = np.array([x.decode() for x in h5["patient_ids"][:]])
        out["labels"] = h5["labels"][:].astype(np.int64)
        out["subtypes"] = np.array([x.decode() for x in h5["subtypes"][:]])
        split = np.array([x.decode() for x in h5["split"][:]])
        out["train_idx"] = np.where(split == "train")[0]
        out["test_idx"] = np.where(split == "test")[0]
        out["cv_fold"] = h5["cv_fold"][:]
        out["meth_platform"] = np.array([x.decode() for x in h5["meth_platform"][:]])

        out["omics"] = {}
        for v in views or list(h5["omics"].keys()):
            g = h5["omics"][v]
            X = g["X"][:]
            avail = g["available"][:].astype(bool)
            train_rows = out["train_idx"][avail[out["train_idx"]]]
            out["omics"][v] = {
                "X": _minmax_train(X, train_rows, avail) if scale else X,
                "available": avail,
                "features": [f.decode() for f in g["features"][:]],
            }

        if image:
            ig = h5["image"]
            avail = ig["available"][:].astype(bool)
            emb = ig["emb_" + image_kind]
            if image == "kmeans":
                idx = ig["kmeans_idx"][:]
                mask = idx >= 0
                X = np.zeros(idx.shape + (emb.shape[1],), dtype=np.float32)
                step = 200_000
                for a in range(0, emb.shape[0], step):
                    sel = mask & (idx >= a) & (idx < a + step)
                    if sel.any():
                        X[sel] = emb[a:a + step][idx[sel] - a].astype(np.float32)
                out["image"] = {"X": X, "mask": mask, "weights": ig["kmeans_weights"][:], "available": avail}
            elif image == "all":
                out["image"] = {"available": avail, "patch_offsets": ig["patch_offsets"][:],
                                "note": "use patient_patches(path, i) to read all patches of patient i"}
    return out


def patient_patches(path, i, image_kind="norm"):
    with h5py.File(path, "r") as h5:
        off = h5["image/patch_offsets"]
        a, b = int(off[i]), int(off[i + 1])
        return (h5["image/emb_" + image_kind][a:b].astype(np.float32), h5["image/coords"][a:b],
                h5["image/keep"][a:b])


def require(d, views=(), image=False):
    ok = np.ones(len(d["labels"]), dtype=bool)
    for v in views:
        ok &= d["omics"][v]["available"]
    if image:
        ok &= d["image"]["available"]
    return np.where(ok)[0]


if __name__ == "__main__":
    import sys
    d = load(sys.argv[1] if len(sys.argv) > 1 else "dataset_v2.h5")
    print("patients", len(d["labels"]), "| train", len(d["train_idx"]), "| test", len(d["test_idx"]))
    for v, o in d["omics"].items():
        print("  {:12s} X{} available {}".format(v, o["X"].shape, int(o["available"].sum())))
    if "image" in d:
        print("  image        X{} available {}".format(d["image"]["X"].shape, int(d["image"]["available"].sum())))
    print("  strict (all 6 omics + image):", len(require(d, views=list(d["omics"]), image=True)))
