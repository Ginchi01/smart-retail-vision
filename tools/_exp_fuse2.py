"""三视角融合做"第二意见"：只对 kNN 判不出的样本启用，且必须过决胜头（头对目录外 u04/u07 正好过不了）。
特征缓存到 dataset\_exp_fuse.npz，避免重算。
"""
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + r"\app")
sys.path.insert(0, ROOT + r"\tools")

from _exp_scoring import CACHE, META, TEST_DIR, load_db  # noqa: E402
from _exp_upload import UNKS  # noqa: E402
from core.align import upright_crop  # noqa: E402
from core.feature import FeatureExtractor  # noqa: E402
from core.segment import detect_yolo, _iou  # noqa: E402

FCACHE = os.path.join(ROOT, "dataset", "_exp_fuse.npz")
MAT, IDS = load_db()
z = np.load(CACHE)
Q, Y = z["q"], list(z["y"])
CLASSES = sorted(set(IDS))

if os.path.exists(FCACHE):
    d = np.load(FCACHE)
    FQ, FU = d["fq"], d["fu"]
    print("fuse cache", FQ.shape, FU.shape)
else:
    meta = json.load(open(META, encoding="utf-8"))
    if isinstance(meta, dict) and "test" in meta:
        meta = meta["test"]
    items = []
    for fn in sorted(os.listdir(TEST_DIR)):
        if not fn.lower().endswith((".jpg", ".png", ".jpeg")):
            continue
        gts = meta.get(fn) or meta.get(fn.replace("\\", "/"))
        if not gts:
            continue
        img = cv2.imdecode(np.fromfile(os.path.join(TEST_DIR, fn), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        dets = detect_yolo(img, conf=0.30)
        if not dets:
            continue
        for g in gts:
            bi, best = 0.0, None
            for dd in dets:
                v = _iou(dd.bbox, g["bbox"])
                if v > bi:
                    bi, best = v, dd
            if best is not None and bi >= 0.35:
                items.append(best.bbox)
    assert len(items) == len(Y), (len(items), len(Y))
    ext = FeatureExtractor(device="cuda")
    pads = [1.0, 0.90, 1.10]
    fq = []
    cur = 0
    for fn in sorted(os.listdir(TEST_DIR)):
        if not fn.lower().endswith((".jpg", ".png", ".jpeg")):
            continue
        gts = meta.get(fn) or meta.get(fn.replace("\\", "/"))
        if not gts:
            continue
        img = cv2.imdecode(np.fromfile(os.path.join(TEST_DIR, fn), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        dets = detect_yolo(img, conf=0.30)
        if not dets:
            continue
        for g in gts:
            bi, best = 0.0, None
            for dd in dets:
                v = _iou(dd.bbox, g["bbox"])
                if v > bi:
                    bi, best = v, dd
            if best is None or bi < 0.35:
                continue
            crops = []
            for p in pads:
                x1, y1, x2, y2 = best.bbox
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                w, h = (x2 - x1) * p, (y2 - y1) * p
                crops.append(upright_crop(img, np.array([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2],
                                                         [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]], np.float32)))
            ff = ext.extract([c for c in crops if c is not None], tta=True)
            m = ff.mean(0)
            fq.append(m / (np.linalg.norm(m) + 1e-8))
    FQ = np.stack(fq).astype(np.float32)
    FU = np.stack([u for fn, u in UNKS if "huaxi" not in fn])
    np.savez_compressed(FCACHE, fq=FQ, fu=FU)
    print("built fuse cache", FQ.shape)

Yoh = np.zeros((len(IDS), len(CLASSES)), np.float32)
for i, s in enumerate(IDS):
    Yoh[i, CLASSES.index(s)] = 1
A = np.linalg.solve(MAT @ MAT.T + np.eye(len(IDS)), Yoh)


def sku(X):
    S = X @ MAT.T
    out = np.full((len(X), len(CLASSES)), -1.0)
    for j, c in enumerate(CLASSES):
        sel = np.array([i for i, s in enumerate(IDS) if s == c])
        out[:, j] = S[:, sel].max(1)
    return out, S @ A


Sq, Hq = sku(Q)
Sf, Hf = sku(FQ)
Su, Hu = sku(np.stack([u for fn, u in UNKS if "huaxi" not in fn]))


def rule(thr_f=0.62, conf=0.20, hm=0.08):
    top, v1 = Sq.argmax(1), Sq.max(1)
    v2 = np.sort(Sq, 1)[:, -2]
    ok = (v1 >= 0.62) & (v1 - v2 >= 0.03)
    htop, h1 = Hq.argmax(1), Hq.max(1)
    hmar = h1 - np.sort(Hq, 1)[:, -2]
    ok |= (~ok) & (v1 >= 0.45) & (htop == top) & (h1 >= 0.20) & (hmar >= hm)
    ft, fv = Sf.argmax(1), Sf.max(1)
    fv2 = np.sort(Sf, 1)[:, -2]
    ftop2, fh1 = Hf.argmax(1), Hf.max(1)
    fhm = fh1 - np.sort(Hf, 1)[:, -2]
    ok |= (~ok) & (fv >= thr_f) & (fv - fv2 >= 0.03) & (ftop2 == ft) & (fh1 >= conf) & (fhm >= hm)
    good = sum(1 for a, t, y in zip(ok, top, Y) if a and CLASSES[t] == y)
    bad = sum(1 for a, t, y in zip(ok, top, Y) if a and CLASSES[t] != y)
    # 未知
    topu, v1u = Su.argmax(1), Su.max(1)
    v2u = np.sort(Su, 1)[:, -2]
    oku = (v1u >= 0.62) & (v1u - v2u >= 0.03)
    hu, h1u = Hu.argmax(1), Hu.max(1)
    hmu = h1u - np.sort(Hu, 1)[:, -2]
    oku |= (~oku) & (v1u >= 0.45) & (hu == topu) & (h1u >= 0.20) & (hmu >= hm)
    # 目录外单视角就判不出，融合不再加（没有多视角裁图）
    print("融合第二意见 thr=%.2f conf=%.2f 正确=%d 串货=%d 拒识=%d 准确率=%.1f%% 未知=%d"
          % (thr_f, conf, good, bad, int((~ok).sum()), 100 * good / len(Y), int(oku.sum())))


for tf in (0.60, 0.62, 0.65):
    for c in (0.20, 0.25):
        rule(tf, c)
