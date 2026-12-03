"""Slide-only subtype model on the 576 training patients with their 5 CV folds (test set not used).
A: weighted mean of the 500 patch embeddings, L2 logistic regression. B: gated attention-based
multiple-instance learning (ABMIL) over the 500 patches. Both on raw and Macenko-normalised embeddings.
Writes out-of-fold predictions to results/slide_model_resnet/ or results/slide_model_uni/.

Run: python pipeline/slide_model.py        (ResNet-18 features)
     python pipeline/slide_model.py uni    (UNI features)
"""
import sys
import json
import os
import time

import h5py
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

H5 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "dataset_v2.h5")
FEAT = sys.argv[1] if len(sys.argv) > 1 else "resnet"
UNI_H5 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "uni_kmeans_v2.h5")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results",
                   "slide_model_resnet" if FEAT == "resnet" else "slide_model_" + FEAT)
CLASSES = ["Basal", "Her2", "LumA", "LumB"]
SEED = 42
MAX_EPOCHS, PATIENCE, BATCH, LR, WD = 80, 12, 16, 2e-4, 1e-3
PATCH_DROP = 0.3


def read_data():
    with h5py.File(H5, "r") as h:
        split = np.array([x.decode() for x in h["split"][:]])
        tr = np.where(split == "train")[0]
        d = {"rows": tr,
             "pid": np.array([x.decode() for x in h["patient_ids"][:]])[tr],
             "y": h["labels"][:].astype(np.int64)[tr],
             "fold": h["cv_fold"][:].astype(int)[tr]}
        idx = h["image/kmeans_idx"][:][tr]
        mask = idx >= 0
        d["mask"], d["w"] = mask, h["image/kmeans_weights"][:][tr].astype(np.float32)
        if FEAT == "uni":
            with h5py.File(UNI_H5, "r") as u:
                assert [x.decode() for x in u["patient_ids"][:]] == [x.decode() for x in h["patient_ids"][:]]
                assert np.array_equal(u["mask"][:].astype(bool)[tr], mask)
                for kind in ("norm", "raw"):
                    d["X_" + kind] = u["emb_" + kind][:][tr]
            return d
        for kind in ("norm", "raw"):
            emb = h["image/emb_" + kind]
            X = np.zeros(idx.shape + (emb.shape[1],), dtype=np.float16)
            step = 200_000
            for a in range(0, emb.shape[0], step):
                sel = mask & (idx >= a) & (idx < a + step)
                if sel.any():
                    X[sel] = emb[a:a + step][idx[sel] - a]
            d["X_" + kind] = X
    return d


def metrics(y, p):
    pred = p.argmax(1)
    return {"accuracy": accuracy_score(y, pred),
            "balanced_accuracy": balanced_accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro"),
            "macro_auc": roc_auc_score(y, p, multi_class="ovr", average="macro"),
            "per_class_auc": dict(zip(CLASSES, roc_auc_score(np.eye(4)[y], p, average=None).round(4).tolist())),
            "per_class_recall": dict(zip(CLASSES, (confusion_matrix(y, pred, labels=range(4)).diagonal()
                                                   / np.bincount(y, minlength=4)).round(4).tolist()))}


def pooled(X, mask, w):
    w = np.where(mask, w, 0.0)
    w = w / w.sum(1, keepdims=True)
    return np.einsum("np,npd->nd", w, X.astype(np.float32))


def run_logreg(Z, y, tr, va):
    sc = StandardScaler().fit(Z[tr])
    clf = LogisticRegressionCV(Cs=np.logspace(-4, 1, 12), cv=3, l1_ratios=None, penalty="l2",
                               class_weight="balanced", max_iter=3000, scoring="neg_log_loss",
                               random_state=SEED).fit(sc.transform(Z[tr]), y[tr])
    return clf.predict_proba(sc.transform(Z[va])), None


class GatedABMIL(nn.Module):
    def __init__(self, d_in=512, d_h=128, n_cls=4, drop=0.25):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(d_in, d_h), nn.ReLU(), nn.Dropout(drop))
        self.att_v = nn.Sequential(nn.Linear(d_h, d_h), nn.Tanh())
        self.att_u = nn.Sequential(nn.Linear(d_h, d_h), nn.Sigmoid())
        self.att_w = nn.Linear(d_h, 1)
        self.cls = nn.Sequential(nn.Dropout(drop), nn.Linear(d_h, n_cls))

    def forward(self, x, m):
        h = self.fc(x)
        a = self.att_w(self.att_v(h) * self.att_u(h)).squeeze(-1)
        a = torch.softmax(a.masked_fill(~m, -1e9), dim=1)
        return self.cls((a.unsqueeze(-1) * h).sum(1)), a


def run_abmil(X, mask, y, tr, va, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr_fit, tr_es = train_test_split(tr, test_size=0.15, stratify=y[tr], random_state=seed)
    mu = X[tr_fit][mask[tr_fit]].astype(np.float32).mean(0)
    sd = X[tr_fit][mask[tr_fit]].astype(np.float32).std(0) + 1e-6

    def batch(ix, train):
        x = (X[ix].astype(np.float32) - mu) / sd
        m = mask[ix].copy()
        if train:
            drop = rng.random(m.shape) < PATCH_DROP
            keep_one = m & ~drop
            m = np.where(keep_one.any(1, keepdims=True), keep_one, m)
        return torch.from_numpy(x), torch.from_numpy(m)

    cw = len(tr_fit) / (4 * np.bincount(y[tr_fit], minlength=4))
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32))
    model = GatedABMIL(d_in=X.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)

    def predict(ix):
        model.eval()
        P, A = [], []
        with torch.no_grad():
            for b in range(0, len(ix), 64):
                x, m = batch(ix[b:b + 64], False)
                o, a = model(x, m)
                P.append(torch.softmax(o, 1).numpy()); A.append(a.numpy())
        return np.concatenate(P), np.concatenate(A)

    best, best_state, wait, ep_best = np.inf, None, 0, 0
    for ep in range(MAX_EPOCHS):
        model.train()
        perm = rng.permutation(tr_fit)
        for b in range(0, len(perm), BATCH):
            x, m = batch(perm[b:b + BATCH], True)
            o, _ = model(x, m)
            loss = lossf(o, torch.from_numpy(y[perm[b:b + BATCH]]))
            opt.zero_grad(); loss.backward(); opt.step()
        p_es, _ = predict(tr_es)
        es_loss = lossf(torch.log(torch.from_numpy(p_es) + 1e-9), torch.from_numpy(y[tr_es])).item()
        if es_loss < best - 1e-4:
            best, best_state, wait, ep_best = es_loss, {k: v.clone() for k, v in model.state_dict().items()}, 0, ep
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    p, a = predict(va)
    return p, {"attention": a, "best_epoch": ep_best, "model": model, "mu": mu, "sd": sd}


def main():
    os.makedirs(OUT, exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() - 1))
    t0 = time.time()
    d = read_data()
    y, fold = d["y"], d["fold"]
    print("train patients", len(y), "| classes", dict(zip(CLASSES, np.bincount(y).tolist())),
          "| read {:.0f}s".format(time.time() - t0))

    summary = {}
    for kind in ("norm", "raw"):
        X = d["X_" + kind]
        Z = pooled(X, d["mask"], d["w"])
        for name, fn in (("A_meanpool_logreg", lambda tr, va, f: run_logreg(Z, y, tr, va)),
                         ("B_gated_abmil", lambda tr, va, f: run_abmil(X, d["mask"], y, tr, va, SEED + f))):
            key = name + "_" + kind
            oof = np.zeros((len(y), 4), dtype=np.float32)
            att = np.zeros(d["mask"].shape, dtype=np.float32)
            per_fold = []
            for f in range(5):
                tr, va = np.where(fold != f)[0], np.where(fold == f)[0]
                t1 = time.time()
                p, extra = fn(tr, va, f)
                oof[va] = p
                if extra is not None:
                    att[va] = extra["attention"]
                m = metrics(y[va], p)
                per_fold.append(m)
                print("  {:28s} fold {} acc {:.3f} mF1 {:.3f} mAUC {:.3f}  ({:.0f}s{})".format(
                    key, f, m["accuracy"], m["macro_f1"], m["macro_auc"], time.time() - t1,
                    "" if extra is None else ", best ep {}".format(extra["best_epoch"])))
            agg = {k: [float(np.mean([pf[k] for pf in per_fold])), float(np.std([pf[k] for pf in per_fold]))]
                   for k in ("accuracy", "balanced_accuracy", "macro_f1", "macro_auc")}
            pooled_m = metrics(y, oof)
            summary[key] = {"mean_sd_over_folds": agg, "pooled_oof": pooled_m,
                            "confusion_oof": confusion_matrix(y, oof.argmax(1), labels=range(4)).tolist()}
            np.savez_compressed(os.path.join(OUT, "oof_" + key + ".npz"), patient_ids=d["pid"], y=y,
                                fold=fold, proba=oof, **({"attention": att} if name.startswith("B") else {}))
            print("{:30s} acc {:.3f}±{:.3f}  mF1 {:.3f}±{:.3f}  mAUC {:.3f}±{:.3f}  recall {}".format(
                key, *agg["accuracy"], *agg["macro_f1"], *agg["macro_auc"], pooled_m["per_class_recall"]))

    ref = summary["B_gated_abmil_norm"]["mean_sd_over_folds"]
    auc, acc = ref["macro_auc"][0], ref["accuracy"][0]
    rec = summary["B_gated_abmil_norm"]["pooled_oof"]["per_class_recall"]
    if auc < 0.75 or min(rec["Her2"], rec["LumB"]) < 0.30:
        decision = "switch to UNI"
    elif auc >= 0.85 and acc >= 0.65:
        decision = "features pass: keep " + FEAT
    else:
        decision = "borderline: run UNI pilot on ~100 patients"
    summary["decision"] = {"rule_on": "B_gated_abmil_norm", "macro_auc": auc, "accuracy": acc, "decision": decision}
    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print("\nDECISION:", decision, "| total {:.1f} min".format((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
