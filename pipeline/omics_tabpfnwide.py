"""GPU. TabPFN-Wide predictions on the fold inputs written by omics_model_comparison.py --export-kaggle
(training patients only).

Run: python pipeline/omics_tabpfnwide.py <input folder> <output folder>
"""
import glob
import os
import sys
import time

import numpy as np
import torch
from tabpfnwide.classifier import TabPFNWideClassifier


def main(inp, out):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "")
    files = sorted(glob.glob(os.path.join(inp, "**", "inputs_*.npz"), recursive=True))
    print("variants found:", [os.path.basename(f)[7:-4] for f in files])
    for fp in files:
        name = os.path.basename(fp)[7:-4]
        od = os.path.join(out, name)
        dst = os.path.join(od, "oof_TabPFNWide_dense.npz")
        if os.path.exists(dst):
            print("skip (done):", name)
            continue
        os.makedirs(od, exist_ok=True)
        z = np.load(fp)
        a = z["available"].astype(bool)
        oof = np.full((len(z["y"]), 4), np.nan, np.float32)
        t0 = time.time()
        for f in range(5):
            t = time.time()
            clf = TabPFNWideClassifier(model_name="wide-v2-5k", device=dev, random_state=42 + f)
            clf.fit(z["f%d_Ztr" % f], z["f%d_ytr" % f])
            p = clf.predict_proba(z["f%d_Zva" % f])
            oof[np.where(a)[0][z["f%d_va" % f]]] = p
            acc = (p.argmax(1) == z["f%d_yva" % f]).mean()
            print("  {} fold {} | n_train {} | features {} | acc {:.3f} | {:.0f}s".format(
                name, f, len(z["f%d_ytr" % f]), z["f%d_Ztr" % f].shape[1], acc, time.time() - t), flush=True)
            del clf
            if dev == "cuda":
                torch.cuda.empty_cache()
        np.savez_compressed(dst, patient_ids=z["patient_ids"], y=z["y"], fold=z["fold"], available=a,
                            proba=oof, seconds=time.time() - t0)
        print("saved", dst, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
