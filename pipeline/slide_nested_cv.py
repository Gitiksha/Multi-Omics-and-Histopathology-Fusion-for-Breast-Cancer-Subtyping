"""GPU. Inner-level slide predictions for the nested-CV fusion: within each outer training fold, the gated
ABMIL slide model of slide_model.py is refitted on three inner folds and predicts the fourth.

Run: python pipeline/slide_nested_cv.py <input folder> <output folder>
"""
import glob
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

SEED = 42
MAX_EPOCHS, PATIENCE, BATCH, LR, WD = 80, 12, 16, 2e-4, 1e-3
PATCH_DROP = 0.3
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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
        return torch.from_numpy(x).to(DEV), torch.from_numpy(m).to(DEV)

    cw = len(tr_fit) / (4 * np.bincount(y[tr_fit], minlength=4))
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=DEV))
    model = GatedABMIL(d_in=X.shape[-1]).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)

    def predict(ix):
        model.eval()
        P = []
        with torch.no_grad():
            for b in range(0, len(ix), 64):
                x, m = batch(ix[b:b + 64], False)
                o, _ = model(x, m)
                P.append(torch.softmax(o, 1).cpu().numpy())
        return np.concatenate(P)

    best, best_state, wait, ep_best = np.inf, None, 0, 0
    for ep in range(MAX_EPOCHS):
        model.train()
        perm = rng.permutation(tr_fit)
        for b in range(0, len(perm), BATCH):
            x, m = batch(perm[b:b + BATCH], True)
            o, _ = model(x, m)
            loss = lossf(o, torch.from_numpy(y[perm[b:b + BATCH]]).to(DEV))
            opt.zero_grad(); loss.backward(); opt.step()
        p_es = predict(tr_es)
        es_loss = lossf(torch.log(torch.from_numpy(p_es).to(DEV) + 1e-9),
                        torch.from_numpy(y[tr_es]).to(DEV)).item()
        if es_loss < best - 1e-4:
            best, best_state, wait, ep_best = es_loss, {k: v.clone() for k, v in model.state_dict().items()}, 0, ep
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return predict(va), ep_best


def main(inp, out):
    os.makedirs(out, exist_ok=True)
    fp = glob.glob(os.path.join(inp, "**", "nested_image_input.npz"), recursive=True)[0]
    z = np.load(fp)
    X, mask, y, fold = z["X"], z["mask"].astype(bool), z["y"].astype(np.int64), z["fold"].astype(int)
    print("device", DEV, torch.cuda.get_device_name(0) if DEV.type == "cuda" else "", "| X", X.shape, flush=True)
    t0 = time.time()

    rp = os.path.join(out, "repro_fold0.json")
    if not os.path.exists(rp):
        tr, va = np.where(fold != 0)[0], np.where(fold == 0)[0]
        p, ep = run_abmil(X, mask, y, tr, va, SEED + 0)
        ps = z["outer_oof_stored"][va]
        r = {"acc_rerun": float(accuracy_score(y[va], p.argmax(1))),
             "acc_stored": float(accuracy_score(y[va], ps.argmax(1))),
             "auc_rerun": float(roc_auc_score(y[va], p, multi_class="ovr")),
             "auc_stored": float(roc_auc_score(y[va], ps, multi_class="ovr")),
             "argmax_agreement": float((p.argmax(1) == ps.argmax(1)).mean()),
             "mean_abs_prob_diff": float(np.abs(p - ps).mean()), "best_epoch": int(ep)}
        json.dump(r, open(rp, "w"), indent=2)
        print("reproduction fold 0:", r, flush=True)

    for k in range(5):
        dst = os.path.join(out, "inner_outer%d.npz" % k)
        if os.path.exists(dst):
            print("skip outer", k, flush=True)
            continue
        proba = np.full((len(y), 4), np.nan, np.float32)
        eps = {}
        for j in range(5):
            if j == k:
                continue
            tr = np.where((fold != k) & (fold != j))[0]
            va = np.where(fold == j)[0]
            t = time.time()
            p, ep = run_abmil(X, mask, y, tr, va, SEED + 100 + 10 * k + j)
            proba[va] = p
            eps[j] = int(ep)
            print("  outer {} inner {} | n_train {} | acc {:.3f} auc {:.3f} | best ep {} | {:.0f}s".format(
                k, j, len(tr), accuracy_score(y[va], p.argmax(1)),
                roc_auc_score(y[va], p, multi_class="ovr"), ep, time.time() - t), flush=True)
        np.savez_compressed(dst, outer=k, proba=proba, patient_ids=z["patient_ids"], y=y, fold=fold,
                            best_epochs=json.dumps(eps))
        print("saved", dst, flush=True)
    print("total {:.1f} min".format((time.time() - t0) / 60))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
