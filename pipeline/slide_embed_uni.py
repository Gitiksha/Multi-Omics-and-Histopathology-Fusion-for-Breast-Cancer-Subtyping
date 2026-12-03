"""GPU. Re-embed the same 500 patches of each patient with the UNI pathology foundation model. Each
512-pixel patch is split into four 256-pixel tiles, resized to 224 pixels, embedded (1,024 features) and
averaged; done for raw and Macenko-normalised pixels. UNI is gated: request access to MahmoodLab/uni on
Hugging Face and set HF_TOKEN. Reads uni_input.npz from /kaggle/input; writes BRCA_OUT/uni_parts/.

Run: python pipeline/slide_embed_uni.py
"""
import os
import sys
import glob
import json
import time
import queue
import threading
import concurrent.futures as cf

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import slide_patches_resnet as S

PARTS = os.path.join(C.OUT_DIR, "uni_parts")
FAIL_LOG = os.path.join(C.OUT_DIR, "uni_failures.csv")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
START = time.time()
BUDGET_S = float(os.environ.get("BRCA_TIME_BUDGET_HOURS", 11)) * 3600
STOP_MARGIN_S = 25 * 60
UNI_BATCH = 32
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
_UNI = None


def find_input():
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uni_input.npz")
    if os.path.exists(here):
        return here
    hits = glob.glob("/kaggle/input/**/uni_input.npz", recursive=True)
    if not hits:
        raise FileNotFoundError("uni_input.npz not found")
    return hits[0]


def uni():
    global _UNI
    if _UNI is None:
        import timm
        from huggingface_hub import login
        tok = os.environ.get("HF_TOKEN")
        if tok:
            login(token=tok)
        m = timm.create_model("hf-hub:MahmoodLab/uni", pretrained=True, init_values=1e-5, dynamic_img_size=True)
        _UNI = m.eval().to(DEVICE)
    return _UNI


def read_raw(slide, x, y, tile0, level, ds):
    size = int(round(tile0 / ds))
    img = slide.read_region((int(x), int(y)), level, (size, size)).convert("RGB")
    if size != C.PATCH_PX:
        img = img.resize((C.PATCH_PX, C.PATCH_PX), Image.BILINEAR)
    return np.asarray(img)


@torch.no_grad()
def embed_uni(patches, stain=None):
    out = []
    mean, std = MEAN.to(DEVICE), STD.to(DEVICE)
    for i in range(0, len(patches), UNI_BATCH):
        x = torch.from_numpy(patches[i:i + UNI_BATCH]).to(DEVICE).permute(0, 3, 1, 2).float()
        if stain is not None:
            x = S.macenko_apply(x, *stain)
        b = x.shape[0]
        t = x.reshape(b, 3, 2, 256, 2, 256).permute(0, 2, 4, 1, 3, 5).reshape(b * 4, 3, 256, 256)
        t = F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
        t = (t / 255.0 - mean) / std
        with torch.autocast(device_type="cuda", enabled=(DEVICE == "cuda")):
            f = uni()(t)
        out.append(f.float().reshape(b, 4, -1).mean(1).cpu().numpy())
    return np.concatenate(out).astype(np.float16)


def process(i, inp, path):
    t0 = time.time()
    pid, seed, lenient = inp["patient_ids"][i], int(inp["seed"][i]), bool(inp["lenient"][i])
    m = inp["mask"][i]
    xy = inp["coords"][i][m]
    slide = S.openslide.OpenSlide(path)
    mag = S.base_magnification(slide)
    scale = mag / C.TARGET_MAG
    tile0 = int(round(C.PATCH_PX * scale))
    level = slide.get_best_level_for_downsample(scale + 1e-3)
    ds = slide.level_downsamples[level]

    cand = S.candidate_tiles(slide, tile0, lenient=lenient)
    rng = np.random.RandomState(seed)
    with cf.ThreadPoolExecutor(max_workers=6) as ex:
        pick = [cand[k] for k in sorted(rng.choice(len(cand), min(96, len(cand)), replace=False))]
        sample = S.read_block(ex, slide, pick, tile0, level, ds, lenient)
        stain, err = None, None
        try:
            stain = S.macenko_fit(sample[1], seed) if sample is not None else None
        except Exception as e:
            err = str(e)
        patches = np.stack(list(ex.map(lambda c: read_raw(slide, c[0], c[1], tile0, level, ds), xy)))
    slide.close()

    cos = None
    if i < len(inp["check_emb_norm"]) and stain is not None:
        r = S.embed(patches, stain).astype(np.float32)
        s = inp["check_emb_norm"][i][m].astype(np.float32)
        cos = float(np.mean(np.sum(r * s, 1) / (np.linalg.norm(r, axis=1) * np.linalg.norm(s, axis=1) + 1e-8)))

    n_all = len(m)
    emb_raw = np.zeros((n_all, 1024), np.float16)
    emb_norm = np.zeros((n_all, 1024), np.float16)
    emb_raw[m] = embed_uni(patches)
    emb_norm[m] = embed_uni(patches, stain) if stain is not None else emb_raw[m]
    meta = {"base_mag": mag, "n_patches": int(m.sum()), "macenko_ok": int(stain is not None),
            "macenko_error": err, "resnet_check_cos": cos, "seconds": round(time.time() - t0, 1)}
    np.savez(os.path.join(PARTS, pid + ".npz"), emb_raw=emb_raw, emb_norm=emb_norm,
             mask=m.astype(np.uint8), meta=json.dumps(meta))
    return meta


def already_done():
    done = {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(PARTS, "*.npz"))}
    for p in glob.glob("/kaggle/input/**/uni_parts/*.npz", recursive=True):
        done.add(os.path.basename(p)[:-4])
    return done


def main():
    os.makedirs(PARTS, exist_ok=True)
    os.makedirs(C.TMP_DIR, exist_ok=True)
    inp = dict(np.load(find_input(), allow_pickle=False))
    pids = list(inp["patient_ids"])
    done = already_done()
    todo = [i for i, p in enumerate(pids) if p not in done]
    limit = os.environ.get("BRCA_MAX_PATIENTS")
    if limit:
        todo = todo[:int(limit)]
    print("device={} | done={} | to do now={} | budget={:.1f}h".format(DEVICE, len(done), len(todo), BUDGET_S / 3600))
    uni()
    S.model()

    q = queue.Queue(maxsize=1)

    def downloader():
        for i in todo:
            if time.time() - START > BUDGET_S - STOP_MARGIN_S:
                break
            path = os.path.join(C.TMP_DIR, str(inp["slide_file_name"][i]))
            try:
                S.download_slide(str(inp["slide_file_id"][i]), int(inp["slide_file_size"][i]), path)
                q.put((i, path, None))
            except Exception as e:
                q.put((i, path, e))
        q.put(None)

    threading.Thread(target=downloader, daemon=True).start()
    n_ok = 0
    while True:
        item = q.get()
        if item is None:
            break
        i, path, err = item
        pid = pids[i]
        try:
            if err is not None:
                raise err
            meta = process(i, inp, path)
            n_ok += 1
            print("[{:4d}] {} patches {:3d} macenko={} check_cos={} {:.0f}s | {:.2f}h".format(
                len(done) + n_ok, pid, meta["n_patches"], meta["macenko_ok"],
                "-" if meta["resnet_check_cos"] is None else "{:.4f}".format(meta["resnet_check_cos"]),
                meta["seconds"], (time.time() - START) / 3600))
        except Exception as e:
            print("  FAILED {}: {}".format(pid, e))
            new = not os.path.exists(FAIL_LOG)
            with open(FAIL_LOG, "a") as f:
                if new:
                    f.write("patient_id,error,time\n")
                f.write('{},"{}",{}\n'.format(pid, str(e).replace('"', "'"), time.strftime("%Y-%m-%d %H:%M")))
        finally:
            if os.path.exists(path):
                os.remove(path)

    remaining = len([p for p in pids if p not in already_done()])
    print("\nThis run processed {} patients. Remaining overall: {}.".format(n_ok, remaining))


if __name__ == "__main__":
    main()
