"""Write kaggle_upload_heatmaps/ for the attention heatmaps: per subtype, training patients predicted
correctly with high confidence by the out-of-fold slide model, plus one misclassified example.

Run: python pipeline/export_heatmap_input.py
"""
import os
import shutil

import h5py
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "kaggle_upload_heatmaps")
N_PER = 2
CLASSES = ["Basal", "Her2", "LumA", "LumB"]


def main():
    os.makedirs(OUT, exist_ok=True)
    z = np.load(os.path.join(HERE, "results", "slide_model_uni", "oof_B_gated_abmil_norm.npz"))
    pid, y, P, A = z["patient_ids"], z["y"], z["proba"], z["attention"]
    pred = P.argmax(1)
    cohort = pd.read_csv(os.path.join(HERE, "out", "cohort.csv")).set_index("patient_id")
    meta = pd.read_csv(os.path.join(HERE, "out", "image_meta_v2.csv")).set_index("patient_id")
    pick, kind = [], []
    for k in range(4):
        ok = np.where((y == k) & (pred == k))[0]
        top = ok[np.argsort(-P[ok, k])][:6]
        sizes = cohort.loc[pid[top], "slide_file_size"].to_numpy()
        chosen = top[np.argsort(sizes)][:N_PER]
        pick += list(chosen); kind += ["correct"] * len(chosen)
        bad = np.where((y == k) & (pred != k))[0]
        if len(bad):
            w = bad[np.argmax(P[bad, pred[bad]])]
            pick.append(w); kind.append("misclassified")
    pick = np.array(pick)
    with h5py.File(os.path.join(HERE, "out", "dataset_v2.h5"), "r") as h:
        all_pid = np.array([x.decode() for x in h["patient_ids"][:]])
        rows = np.array([int(np.where(all_pid == p)[0][0]) for p in pid[pick]])
        idx = h["image/kmeans_idx"][:][rows]
        coords_all = h["image/coords"][:]
    mask = idx >= 0
    coords = np.full(idx.shape + (2,), -1, dtype=np.int64)
    coords[mask] = coords_all[idx[mask]]
    sel = pd.DataFrame({"patient_id": pid[pick], "true": [CLASSES[k] for k in y[pick]],
                        "pred": [CLASSES[k] for k in pred[pick]], "p_pred": P[pick, pred[pick]].round(3),
                        "kind": kind, "slide_file_size_MB": (cohort.loc[pid[pick], "slide_file_size"] / 1e6).round(0).to_numpy()})
    print(sel.to_string(index=False))
    print("total download ~{:.1f} GB".format(sel["slide_file_size_MB"].sum() / 1e3))
    np.savez(os.path.join(OUT, "heatmap_input.npz"), patient_ids=pid[pick], true=y[pick], pred=pred[pick],
             proba=P[pick], attention=A[pick], mask=mask, coords=coords, kind=np.array(kind),
             slide_file_id=cohort.loc[pid[pick], "slide_file_id"].to_numpy().astype(str),
             slide_file_name=cohort.loc[pid[pick], "slide_file_name"].to_numpy().astype(str),
             tile0_px=meta.loc[pid[pick], "tile0_px"].to_numpy(), base_mag=meta.loc[pid[pick], "base_mag"].to_numpy())
    sel.to_csv(os.path.join(OUT, "selected_patients.csv"), index=False)
    shutil.copy(os.path.join(HERE, "pipeline", "slide_attention_heatmaps.py"), OUT)


if __name__ == "__main__":
    main()
