"""GPU. For each patient: download the diagnostic slide, cut 512-pixel patches at 20x, keep tissue patches
that pass an adaptive sharpness filter, embed every patch (raw and Macenko-normalised) with a frozen
ImageNet ResNet-18, select 500 diverse patches with k-means, save one file per patient in
BRCA_OUT/image_parts_v2/, and delete the slide. Resumable; BRCA_SHARD="k/n" splits the patients over
several machines. Needs out/cohort.csv in BRCA_OUT.

Run: python pipeline/slide_patches_resnet.py
"""
import os
import glob
import json
import time
import queue
import threading
import concurrent.futures as cf

import numpy as np
import pandas as pd
import requests
import torch
import torchvision
import openslide
from PIL import Image
from sklearn.cluster import KMeans

import config as C

try:
    import cv2

    def laplacian_var(gray):
        return float(cv2.Laplacian(np.ascontiguousarray(gray, dtype=np.float64), cv2.CV_64F).var())
except ImportError:
    from scipy.ndimage import laplace

    def laplacian_var(gray):
        return float(laplace(gray.astype(np.float64)).var())

PARTS = os.path.join(C.OUT_DIR, C.PARTS_NAME)
FAIL_LOG = os.path.join(C.OUT_DIR, "image_failures.csv")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
START = time.time()
BUDGET_S = float(os.environ.get("BRCA_TIME_BUDGET_HOURS", 11)) * 3600
STOP_MARGIN_S = 25 * 60
BLOCK = 512


def download_slide(file_id, size, path, retries=12):
    for attempt in range(1, retries + 1):
        try:
            have = os.path.getsize(path) if os.path.exists(path) else 0
            if have == size:
                return path
            headers = {"Range": "bytes={}-".format(have)} if have else {}
            with requests.get(C.GDC_DATA + "/" + file_id, headers=headers, stream=True, timeout=120) as r:
                r.raise_for_status()
                mode = "ab" if (have and r.status_code == 206) else "wb"
                with open(path, mode) as f:
                    for chunk in r.iter_content(chunk_size=8 * 1024 * 1024):
                        f.write(chunk)
            if os.path.getsize(path) == size:
                return path
            raise IOError("size mismatch {} vs {}".format(os.path.getsize(path), size))
        except Exception as e:
            print("    download {} attempt {}/{}: {}".format(file_id[:8], attempt, retries, e))
            time.sleep(min(120, 10 * attempt))
    raise RuntimeError("download failed")


def base_magnification(slide):
    p = slide.properties
    mag = p.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER)
    if mag:
        return float(mag)
    mpp = p.get(openslide.PROPERTY_NAME_MPP_X)
    if mpp:
        return 40.0 if float(mpp) < 0.375 else 20.0
    return 40.0


def candidate_tiles(slide, tile0, lenient=False):
    w0, h0 = slide.dimensions
    down = 32.0
    thumb = np.array(slide.get_thumbnail((int(w0 / down), int(h0 / down))).convert("L"))
    sx, sy = thumb.shape[1] / w0, thumb.shape[0] / h0
    gray_t, need = (225, C.TISSUE_MIN_LENIENT) if lenient else (200, C.TISSUE_MIN)
    coords = []
    for y in range(0, h0 - tile0 + 1, tile0):
        for x in range(0, w0 - tile0 + 1, tile0):
            t = thumb[int(y * sy):max(int((y + tile0) * sy), int(y * sy) + 1),
                      int(x * sx):max(int((x + tile0) * sx), int(x * sx) + 1)]
            if t.size and (t < gray_t).mean() >= need:
                coords.append((x, y))
    return coords


def read_patch(slide, x, y, tile0, level, ds, lenient):
    size = int(round(tile0 / ds))
    img = slide.read_region((x, y), level, (size, size)).convert("RGB")
    if size != C.PATCH_PX:
        img = img.resize((C.PATCH_PX, C.PATCH_PX), Image.BILINEAR)
    arr = np.asarray(img)
    gray = np.asarray(img.convert("L"))
    if lenient:
        stained = (arr.max(2).astype(np.int16) - arr.min(2)) > 25
        tissue = float(((gray < 225) | stained).mean())
        need = C.TISSUE_MIN_LENIENT
    else:
        tissue, need = float((gray < 200).mean()), C.TISSUE_MIN
    if tissue < need:
        return None
    g = gray.astype(np.float32)
    h = g.shape[0] // 2
    small = g[:2 * h, :2 * h].reshape(h, 2, h, 2).mean((1, 3))
    return arr, tissue, laplacian_var(small)


def read_block(ex, slide, coords, tile0, level, ds, lenient):
    res = list(ex.map(lambda c: read_patch(slide, c[0], c[1], tile0, level, ds, lenient), coords))
    ok = [(c, r) for c, r in zip(coords, res) if r is not None]
    if not ok:
        return None
    return (np.array([c for c, _ in ok], dtype=np.int32), np.stack([r[0] for _, r in ok]),
            np.array([r[1] for _, r in ok], np.float32), np.array([r[2] for _, r in ok], np.float32))


HE_REF = np.array([[0.5626, 0.2159], [0.7201, 0.8012], [0.4062, 0.5581]])
MAXC_REF = np.array([1.9705, 1.0308])
IO, ALPHA, BETA = 240.0, 1.0, 0.15


def macenko_fit(patches, seed, n_sample=64):
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(patches), min(n_sample, len(patches)), replace=False)
    px = patches[idx].reshape(-1, 3).astype(np.float64)
    px = px[rng.choice(len(px), min(len(px), 2_000_000), replace=False)]
    od = -np.log((px + 1) / IO)
    od = od[~np.any(od < BETA, axis=1)]
    if len(od) < 1000:
        raise ValueError("too few stained pixels")
    _, vecs = np.linalg.eigh(np.cov(od.T))
    vecs = vecs[:, [2, 1]]
    vecs[:, vecs[0] < 0] *= -1
    proj = od @ vecs
    phi = np.arctan2(proj[:, 1], proj[:, 0])
    lo, hi = np.percentile(phi, ALPHA), np.percentile(phi, 100 - ALPHA)
    v1 = vecs @ np.array([np.cos(lo), np.sin(lo)])
    v2 = vecs @ np.array([np.cos(hi), np.sin(hi)])
    he = np.array([v1, v2]).T if v1[0] > v2[0] else np.array([v2, v1]).T
    conc = np.linalg.lstsq(he, od.T, rcond=None)[0]
    maxc = np.percentile(conc, 99, axis=1)
    if not np.all(np.isfinite(he)) or np.any(maxc <= 0):
        raise ValueError("degenerate stain estimate")
    return he, maxc


def macenko_apply(batch, he, maxc):
    b, _, h, w = batch.shape
    od = -torch.log((batch + 1) / IO).permute(1, 0, 2, 3).reshape(3, -1)
    pinv = torch.tensor(np.linalg.pinv(he), dtype=batch.dtype, device=batch.device)
    conc = pinv @ od
    conc = conc / torch.tensor(maxc / MAXC_REF, dtype=batch.dtype, device=batch.device)[:, None]
    out = IO * torch.exp(-torch.tensor(HE_REF, dtype=batch.dtype, device=batch.device) @ conc)
    return out.clamp(0, 255).reshape(3, b, h, w).permute(1, 0, 2, 3)


_MODEL = None
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def model():
    global _MODEL
    if _MODEL is None:
        m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        m.fc = torch.nn.Identity()
        _MODEL = m.eval().to(DEVICE)
    return _MODEL


@torch.no_grad()
def embed(patches, stain=None):
    out = []
    mean, std = MEAN.to(DEVICE), STD.to(DEVICE)
    for i in range(0, len(patches), C.EMBED_BATCH):
        x = torch.from_numpy(patches[i:i + C.EMBED_BATCH]).to(DEVICE).permute(0, 3, 1, 2).float()
        if stain is not None:
            x = macenko_apply(x, *stain)
        if x.shape[-1] != C.MODEL_PX:
            x = torch.nn.functional.interpolate(x, size=(C.MODEL_PX, C.MODEL_PX), mode="bilinear", align_corners=False)
        x = (x / 255.0 - mean) / std
        with torch.autocast(device_type="cuda", enabled=(DEVICE == "cuda")):
            f = model()(x)
        out.append(f.float().cpu().numpy())
    return np.concatenate(out).astype(np.float16)


def kmeans_select(emb, seed):
    x = emb.astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
    n = len(x)
    if n <= C.KMEANS_K:
        return np.arange(n, dtype=np.int32), np.full(n, 1.0 / n, np.float32)
    km = KMeans(n_clusters=C.KMEANS_K, n_init=1, random_state=seed).fit(x)
    d = km.transform(x)
    idx = np.argmin(d, axis=0).astype(np.int32)
    weights = (np.bincount(km.labels_, minlength=C.KMEANS_K) / n).astype(np.float32)
    return idx, weights


def process(pid, path, seed):
    t0 = time.time()
    slide = openslide.OpenSlide(path)
    mag = base_magnification(slide)
    scale = mag / C.TARGET_MAG
    tile0 = int(round(C.PATCH_PX * scale))
    level = slide.get_best_level_for_downsample(scale + 1e-3)
    ds = slide.level_downsamples[level]
    lenient = False
    coords = candidate_tiles(slide, tile0)
    if len(coords) < C.MIN_KEEP:
        alt = candidate_tiles(slide, tile0, lenient=True)
        if len(alt) > len(coords):
            coords, lenient = alt, True
    n_cand = len(coords)
    if n_cand == 0:
        raise ValueError("no tissue found on slide")
    rng = np.random.RandomState(seed)

    with cf.ThreadPoolExecutor(max_workers=6) as ex:
        pick = [coords[i] for i in sorted(rng.choice(n_cand, min(96, n_cand), replace=False))]
        sample = read_block(ex, slide, pick, tile0, level, ds, lenient)
        stain, macenko_err = None, None
        if sample is not None:
            try:
                stain = macenko_fit(sample[1], seed)
            except Exception as e:
                macenko_err = str(e)
        del sample

        cs, er, en, ts, sh = [], [], [], [], []
        for i in range(0, n_cand, BLOCK):
            blk = read_block(ex, slide, coords[i:i + BLOCK], tile0, level, ds, lenient)
            if blk is None:
                continue
            c, p, t, s_ = blk
            er.append(embed(p))
            en.append(embed(p, stain) if stain is not None else er[-1])
            cs.append(c)
            ts.append(t)
            sh.append(s_)
    slide.close()
    if not cs:
        raise ValueError("no patch had enough tissue")
    coords_a, emb_raw, emb_norm = np.concatenate(cs), np.concatenate(er), np.concatenate(en)
    tissue, sharp = np.concatenate(ts), np.concatenate(sh)
    n = len(coords_a)

    thr = max(C.BLUR_FLOOR, min(C.BLUR_MAX_THR, C.BLUR_REL * float(np.median(sharp))))
    keep = sharp >= thr
    guaranteed = 0
    if keep.sum() < min(C.MIN_KEEP, n):
        keep[np.argsort(-sharp)[:min(C.MIN_KEEP, n)]] = True
        guaranteed = 1
    kept = np.where(keep)[0]
    sel, w = kmeans_select(emb_norm[kept], seed)
    meta = {"base_mag": mag, "read_level": int(level), "tile0_px": tile0, "lenient_tissue": int(lenient),
            "n_candidate_tiles": n_cand, "n_stored": n, "n_rejected_tissue": n_cand - n,
            "n_below_sharp_thr": int((~keep).sum()), "n_kept": int(keep.sum()),
            "sharp_median": float(np.median(sharp)), "sharp_thr": float(thr), "min_keep_guarantee": guaranteed,
            "macenko_ok": int(stain is not None), "macenko_error": macenko_err,
            "seconds": round(time.time() - t0, 1)}
    np.savez(os.path.join(PARTS, pid + ".npz"), emb_raw=emb_raw, emb_norm=emb_norm, coords=coords_a,
             sharp=sharp, tissue=tissue, keep=keep.astype(np.uint8),
             kmeans_idx=kept[sel].astype(np.int32), kmeans_weights=w, meta=json.dumps(meta))
    return meta


def already_done():
    done = {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(PARTS, "*.npz"))}
    for p in glob.glob("/kaggle/input/**/{}/*.npz".format(C.PARTS_NAME), recursive=True):
        done.add(os.path.basename(p)[:-4])
    return done


def log_failure(pid, err):
    new = not os.path.exists(FAIL_LOG)
    with open(FAIL_LOG, "a") as f:
        if new:
            f.write("patient_id,error,time\n")
        f.write('{},"{}",{}\n'.format(pid, str(err).replace('"', "'"), time.strftime("%Y-%m-%d %H:%M")))


def main():
    os.makedirs(PARTS, exist_ok=True)
    os.makedirs(C.TMP_DIR, exist_ok=True)
    cohort = pd.read_csv(os.path.join(C.OUT_DIR, "cohort.csv"), index_col="patient_id")
    done = already_done()
    todo = [pid for pid in cohort.index if pid not in done]
    shard = os.environ.get("BRCA_SHARD")
    if shard:
        k, n = (int(v) for v in shard.split("/"))
        todo = [p for p in todo if int(cohort.index.get_loc(p)) % n == k]
    only = os.environ.get("BRCA_ONLY_PATIENTS")
    if only:
        todo = [p for p in todo if p in set(only.split(","))]
    limit = os.environ.get("BRCA_MAX_PATIENTS")
    if limit:
        todo = todo[:int(limit)]
    print("device={} | done={} | to do now={} | budget={:.1f}h".format(DEVICE, len(done), len(todo), BUDGET_S / 3600))
    model()

    q = queue.Queue(maxsize=1)

    def downloader():
        for pid in todo:
            if time.time() - START > BUDGET_S - STOP_MARGIN_S:
                break
            row = cohort.loc[pid]
            path = os.path.join(C.TMP_DIR, row["slide_file_name"])
            try:
                download_slide(row["slide_file_id"], int(row["slide_file_size"]), path)
                q.put((pid, path, None))
            except Exception as e:
                q.put((pid, path, e))
        q.put(None)

    threading.Thread(target=downloader, daemon=True).start()
    n_ok = 0
    while True:
        item = q.get()
        if item is None:
            break
        pid, path, err = item
        try:
            if err is not None:
                raise err
            seed = int(cohort.index.get_loc(pid))
            meta = process(pid, path, seed)
            n_ok += 1
            print("[{:4d}] {} stored {:5d} kept {:5d} of {:5d} tiles, sharp_thr={:.0f}{}, macenko={}, {:.0f}s | {:.2f}h".format(
                len(done) + n_ok, pid, meta["n_stored"], meta["n_kept"], meta["n_candidate_tiles"], meta["sharp_thr"],
                " GUARANTEE" if meta["min_keep_guarantee"] else "", meta["macenko_ok"],
                meta["seconds"], (time.time() - START) / 3600))
        except Exception as e:
            print("  FAILED {}: {}".format(pid, e))
            log_failure(pid, e)
        finally:
            if os.path.exists(path):
                os.remove(path)

    remaining = len([p for p in cohort.index if p not in already_done()])
    print("\nThis run processed {} patients. Remaining overall: {}.".format(n_ok, remaining))


if __name__ == "__main__":
    main()
