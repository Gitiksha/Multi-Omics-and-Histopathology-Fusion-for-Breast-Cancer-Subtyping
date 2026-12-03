"""GPU. Embed all usable patches (not only the 500 k-means patches) of the 48 check patients with UNI,
Macenko-normalised, as in slide_embed_uni.py. Needs HF_TOKEN. Reads allcheck_input.npz from
/kaggle/input; writes BRCA_OUT/uni_allcheck/.

Run: python pipeline/slide_uni_allpatch_check.py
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import slide_patches_resnet as S
import slide_embed_uni as U

PARTS = os.path.join(C.OUT_DIR, "uni_allcheck")
START = time.time()
BUDGET_S = float(os.environ.get("BRCA_TIME_BUDGET_HOURS", 11)) * 3600
STOP_MARGIN_S = 25 * 60
BLOCK = 256


def find_input():
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "allcheck_input.npz")
    if os.path.exists(here):
        return here
    return glob.glob("/kaggle/input/**/allcheck_input.npz", recursive=True)[0]


def process(j, inp, path):
    t0 = time.time()
    pid, seed, lenient = inp["patient_ids"][j], int(inp["seed"][j]), bool(inp["lenient"][j])
    xy = inp["coords"][inp["offsets"][j]:inp["offsets"][j + 1]]
    slide = S.openslide.OpenSlide(path)
    mag = S.base_magnification(slide)
    scale = mag / C.TARGET_MAG
    tile0 = int(round(C.PATCH_PX * scale))
    level = slide.get_best_level_for_downsample(scale + 1e-3)
    ds = slide.level_downsamples[level]
    cand = S.candidate_tiles(slide, tile0, lenient=lenient)
    rng = np.random.RandomState(seed)
    embs = []
    with cf.ThreadPoolExecutor(max_workers=6) as ex:
        pick = [cand[k] for k in sorted(rng.choice(len(cand), min(96, len(cand)), replace=False))]
        sample = S.read_block(ex, slide, pick, tile0, level, ds, lenient)
        stain = S.macenko_fit(sample[1], seed)
        for a in range(0, len(xy), BLOCK):
            patches = np.stack(list(ex.map(lambda c: U.read_raw(slide, c[0], c[1], tile0, level, ds), xy[a:a + BLOCK])))
            embs.append(U.embed_uni(patches, stain))
    slide.close()
    meta = {"n_kept": int(len(xy)), "seconds": round(time.time() - t0, 1)}
    np.savez(os.path.join(PARTS, pid + ".npz"), emb=np.concatenate(embs), kmeans_pos=inp["kmeans_pos"][j],
             kmeans_mask=inp["kmeans_mask"][j], meta=json.dumps(meta))
    return meta


def main():
    os.makedirs(PARTS, exist_ok=True)
    os.makedirs(C.TMP_DIR, exist_ok=True)
    inp = dict(np.load(find_input()))
    pids = list(inp["patient_ids"])
    done = {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(PARTS, "*.npz"))}
    done |= {os.path.basename(p)[:-4] for p in glob.glob("/kaggle/input/**/uni_allcheck/*.npz", recursive=True)}
    todo = [j for j, p in enumerate(pids) if p not in done]
    print("device={} | done={} | to do now={} | kept patches to embed={}".format(
        U.DEVICE, len(done), len(todo), int(sum(np.diff(inp["offsets"])[todo]))))
    U.uni()

    q = queue.Queue(maxsize=1)

    def downloader():
        for j in todo:
            if time.time() - START > BUDGET_S - STOP_MARGIN_S:
                break
            path = os.path.join(C.TMP_DIR, str(inp["slide_file_name"][j]))
            try:
                S.download_slide(str(inp["slide_file_id"][j]), int(inp["slide_file_size"][j]), path)
                q.put((j, path, None))
            except Exception as e:
                q.put((j, path, e))
        q.put(None)

    threading.Thread(target=downloader, daemon=True).start()
    n_ok = 0
    while True:
        item = q.get()
        if item is None:
            break
        j, path, err = item
        try:
            if err is not None:
                raise err
            m = process(j, inp, path)
            n_ok += 1
            print("[{:3d}] {} kept patches {:5d} {:.0f}s | {:.2f}h".format(
                len(done) + n_ok, pids[j], m["n_kept"], m["seconds"], (time.time() - START) / 3600))
        except Exception as e:
            print("  FAILED {}: {}".format(pids[j], e))
        finally:
            if os.path.exists(path):
                os.remove(path)
    print("\nThis run processed {} patients. Remaining: {}.".format(
        n_ok, len(pids) - len(done) - n_ok))


if __name__ == "__main__":
    main()
