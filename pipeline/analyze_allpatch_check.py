"""Check whether using 500 k-means patches loses information compared with all patches, on the 48 check
patients: reproduction of the stored embeddings, similarity of the patient vectors, and agreement of the
slide-model predictions. Writes results/uni_allcheck/summary.json.

Run: python pipeline/analyze_allpatch_check.py <folder with uni_allcheck parts>
"""
import glob
import json
import os
import sys

import h5py
import numpy as np
import torch
from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "pipeline"))
from slide_model import run_abmil

OUT = os.path.join(HERE, "results", "uni_allcheck")


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def main(dirs):
    os.makedirs(OUT, exist_ok=True)
    parts = {}
    for d in dirs:
        for p in glob.glob(os.path.join(d, "**", "*.npz"), recursive=True):
            parts[os.path.basename(p)[:-4]] = p
    inp = np.load(os.path.join(HERE, "kaggle_upload_uni_allcheck", "allcheck_input.npz"))
    with h5py.File(os.path.join(HERE, "out", "dataset_v2.h5"), "r") as h:
        split = np.array([x.decode() for x in h["split"][:]])
        y_all = h["labels"][:].astype(np.int64)
        w_all = h["image/kmeans_weights"][:].astype(np.float32)
    with h5py.File(os.path.join(HERE, "out", "uni_kmeans_v2.h5"), "r") as u:
        X_all = u["emb_norm"][:]
        M_all = u["mask"][:].astype(bool)

    rows = [int(r) for r, p in zip(inp["rows"], inp["patient_ids"]) if p in parts]
    pids = [p for p in inp["patient_ids"] if p in parts]
    print("check patients with parts:", len(rows), "of", len(inp["rows"]))

    train = np.where(split == "train")[0]
    other = np.array([r for r in train if r not in set(rows)])
    Xtr, Mtr, ytr = X_all[other], M_all[other], y_all[other]
    torch.manual_seed(0)
    def pooled(X, M, W):
        W = np.where(M, W, 0.0); W = W / W.sum(1, keepdims=True)
        return np.einsum("np,npd->nd", W, X.astype(np.float32))
    Ztr = pooled(Xtr, Mtr, w_all[other])
    sc = StandardScaler().fit(Ztr)
    lr = LogisticRegressionCV(Cs=np.logspace(-4, 1, 12), cv=3, class_weight="balanced", max_iter=3000,
                              scoring="neg_log_loss", random_state=42).fit(sc.transform(Ztr), ytr)

    res, z500, zall = [], [], []
    bags500, bagsall = [], []
    for p, r in zip(pids, rows):
        z = np.load(parts[p])
        E = z["emb"].astype(np.float32)
        pos, km = z["kmeans_pos"], z["kmeans_mask"].astype(bool)
        sel = E[pos[km]]
        stored = X_all[r][km].astype(np.float32)
        repro = float(np.mean(np.sum(unit(sel) * unit(stored), 1)))
        v500 = pooled(X_all[r:r + 1], M_all[r:r + 1], w_all[r:r + 1])[0]
        vall = E.mean(0)
        rest = np.setdiff1d(np.arange(len(E)), pos[km])
        if len(rest):
            nn = (unit(E[rest]) @ unit(sel).T).max(1)
            cov = {"median": float(np.median(nn)), "p05": float(np.percentile(nn, 5)),
                   "frac_below_0.8": float((nn < 0.8).mean())}
        else:
            cov = {"median": 1.0, "p05": 1.0, "frac_below_0.8": 0.0}
        z500.append(v500); zall.append(vall)
        bags500.append(X_all[r][km]); bagsall.append(z["emb"])
        res.append({"patient": p, "label": int(y_all[r]), "n_kept": int(len(E)), "reproduction_cos": repro,
                    "pooled_cos_500_vs_all": float(np.dot(unit(v500), unit(vall))), "coverage": cov})

    p_lr500 = lr.predict_proba(sc.transform(np.array(z500)))
    p_lrall = lr.predict_proba(sc.transform(np.array(zall)))

    idx_o = np.arange(len(other))
    _, ex = run_abmil(Xtr, Mtr, ytr, idx_o, idx_o[:1], seed=42)
    model, mu, sd = ex["model"].eval(), ex["mu"], ex["sd"]

    def score(bag):
        x = torch.from_numpy(((bag.astype(np.float32) - mu) / sd)[None])
        with torch.no_grad():
            o, _ = model(x, torch.ones(1, len(bag), dtype=torch.bool))
        return torch.softmax(o, 1).numpy()[0]
    p_ab500 = np.array([score(b) for b in bags500])
    p_aball = np.array([score(b) for b in bagsall])
    n_c = len(rows)

    def compare(a, b):
        return {"same_predicted_subtype": float((a.argmax(1) == b.argmax(1)).mean()),
                "mean_abs_prob_change": float(np.abs(a - b).mean()),
                "acc_500": float((a.argmax(1) == y_all[rows]).mean()),
                "acc_all": float((b.argmax(1) == y_all[rows]).mean())}

    summary = {
        "n_patients": n_c,
        "reproduction_cos_min": float(min(x["reproduction_cos"] for x in res)),
        "pooled_cos_500_vs_all": {"median": float(np.median([x["pooled_cos_500_vs_all"] for x in res])),
                                  "min": float(min(x["pooled_cos_500_vs_all"] for x in res))},
        "coverage_nearest_selected_cos": {
            "median_of_patient_medians": float(np.median([x["coverage"]["median"] for x in res])),
            "median_p05": float(np.median([x["coverage"]["p05"] for x in res])),
            "mean_frac_below_0.8": float(np.mean([x["coverage"]["frac_below_0.8"] for x in res]))},
        "prediction_meanpool_logreg": compare(p_lr500, p_lrall),
        "prediction_abmil": compare(p_ab500, p_aball),
        "per_patient": res}
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_patient"}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:] or [os.path.join(HERE, "out", "uni_allcheck")])
