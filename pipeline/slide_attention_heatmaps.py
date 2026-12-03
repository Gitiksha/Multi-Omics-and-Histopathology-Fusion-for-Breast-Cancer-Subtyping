"""GPU machine with internet. Draw slide-model attention on H&E thumbnails for the patients written by
export_heatmap_input.py; slides are downloaded from GDC.

Run: python pipeline/slide_attention_heatmaps.py <input folder> <output folder> [temporary folder]
"""
import glob
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openslide
import requests
from matplotlib.colors import ListedColormap

GDC = "https://api.gdc.cancer.gov/data/"
CLASSES = ["Basal", "Her2", "LumA", "LumB"]
BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SURF, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"
THUMB = 1600
plt.rcParams.update({"font.family": ["DejaVu Sans"], "figure.facecolor": SURF, "savefig.facecolor": SURF})


def download(fid, dst):
    for attempt in range(5):
        try:
            with requests.get(GDC + fid, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(dst, "wb") as fh:
                    for chunk in r.iter_content(1 << 22):
                        fh.write(chunk)
            return
        except Exception as e:
            print("  retry", attempt + 1, e, flush=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError("download failed: " + fid)


def crop(slide, x, y, tile0):
    lvl = slide.get_best_level_for_downsample(tile0 / 512 + 1e-3)
    ds = slide.level_downsamples[lvl]
    sz = int(round(tile0 / ds))
    return np.asarray(slide.read_region((int(x), int(y)), lvl, (sz, sz)).convert("RGB").resize((256, 256)))


def one(z, i, tmp, out):
    pid = z["patient_ids"][i]
    path = os.path.join(tmp, z["slide_file_name"][i])
    t0 = time.time()
    download(z["slide_file_id"][i], path)
    slide = openslide.OpenSlide(path)
    W, H = slide.dimensions
    th = np.asarray(slide.get_thumbnail((THUMB, THUMB)).convert("RGB"))
    sx, sy = th.shape[1] / W, th.shape[0] / H
    m = z["mask"][i].astype(bool)
    att, xy, tile0 = z["attention"][i][m], z["coords"][i][m], float(z["tile0_px"][i])
    rank = (np.argsort(np.argsort(att)) + 0.5) / len(att)
    gray = np.repeat((th.mean(2, keepdims=True) * 0.55 + 255 * 0.45).astype(np.uint8), 3, axis=2)

    fig = plt.figure(figsize=(18, 7.2))
    gs = fig.add_gridspec(3, 5, width_ratios=[2.2, 2.2, 0.55, 0.55, 0.55], wspace=0.08, hspace=0.12)
    ax0 = fig.add_subplot(gs[:, 0]); ax0.imshow(th); ax0.set_axis_off(); ax0.set_title("H&E slide", loc="left", fontsize=11)
    ax1 = fig.add_subplot(gs[:, 1]); ax1.imshow(gray); ax1.set_axis_off()
    cmap = ListedColormap(BLUE)
    for (x, y), r in zip(xy, rank):
        ax1.add_patch(plt.Rectangle((x * sx, y * sy), tile0 * sx, tile0 * sy, color=cmap(r), lw=0))
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 100)); sm.set_array([])
    cb = fig.colorbar(sm, ax=ax1, orientation="horizontal", fraction=0.04, pad=0.02, shrink=0.8)
    cb.set_label("attention (percentile rank within slide, 0-100)", fontsize=9)
    ax1.set_title("Attention over the 500 selected patches", loc="left", fontsize=11)
    top = np.argsort(-att)[:6]; low = np.argsort(att)[:3]
    for k, j in enumerate(top):
        ax = fig.add_subplot(gs[k // 2, 2 + k % 2]); ax.imshow(crop(slide, *xy[j], tile0)); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(BLUE[5]); s.set_linewidth(2.5)
        if k == 0:
            ax.set_title("highest attention", loc="left", fontsize=9.5)
    for k, j in enumerate(low):
        ax = fig.add_subplot(gs[k, 4]); ax.imshow(crop(slide, *xy[j], tile0)); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(BLUE[0]); s.set_linewidth(2.5)
        if k == 0:
            ax.set_title("lowest attention", loc="left", fontsize=9.5)
    p = z["proba"][i]
    fig.suptitle("{}  ·  true {}  ·  predicted {} (p = {:.2f})  ·  {}   |   probabilities: {}".format(
        pid, CLASSES[z["true"][i]], CLASSES[z["pred"][i]], p[z["pred"][i]], z["kind"][i],
        "  ".join("{} {:.2f}".format(c, v) for c, v in zip(CLASSES, p))), x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.01, "Gated ABMIL on UNI features; out-of-fold attention (model trained without this patient). "
             "Patches: 512 px at 20x. Attention shows where the model looked, not a validated tumour segmentation.",
             fontsize=8.5, color=INK2)
    dst = os.path.join(out, "heatmap_{}_{}_{}.png".format(CLASSES[z["true"][i]], z["kind"][i], pid))
    fig.savefig(dst, dpi=170, bbox_inches="tight"); plt.close(fig)
    slide.close(); os.remove(path)
    print("saved", os.path.basename(dst), "| {:.0f}s".format(time.time() - t0), flush=True)
    return dst


def main(inp, out, tmp):
    os.makedirs(out, exist_ok=True); os.makedirs(tmp, exist_ok=True)
    z = np.load(glob.glob(os.path.join(inp, "**", "heatmap_input.npz"), recursive=True)[0], allow_pickle=False)
    for i in range(len(z["patient_ids"])):
        done = glob.glob(os.path.join(out, "heatmap_*_{}.png".format(z["patient_ids"][i])))
        if done:
            print("skip", z["patient_ids"][i]); continue
        try:
            one(z, i, tmp, out)
        except Exception as e:
            print("FAILED", z["patient_ids"][i], e, flush=True)
            for f in glob.glob(os.path.join(tmp, "*")):
                os.remove(f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "/tmp/heatmap_slides")
