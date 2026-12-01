"""把检测尺度提到 960 重算全部 query（461 条）与 10 张目录外，对比 640 基线。
拍照结算是"慢一点但要准"的场景，实时模式仍用 640。
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + r"\app")
sys.path.insert(0, ROOT + r"\tools")

from _exp_scoring import TEST_DIR, META, load_db, read_img, _iou  # noqa: E402
from _exp_upload import UNKS  # noqa: E402
from core.segment import detect_yolo  # noqa: E402
from core.align import upright_crop  # noqa: E402
from core.feature import FeatureExtractor  # noqa: E402

CACHE960 = os.path.join(ROOT, "dataset", "_exp_q960.npz")
MAT, IDS = load_db()
CLASSES = sorted(set(IDS))
ext = FeatureExtractor(device="cuda")
meta = json.load(open(META, encoding="utf-8"))
if isinstance(meta, dict) and "test" in meta:
    meta = meta["test"]

if os.path.exists(CACHE960):
    zz = np.load(CACHE960)
    Q, Y, MISS = zz["q"], list(zz["y"]), int(zz["miss"])
else:
    qs, ys, miss = [], [], 0
    for fn in sorted(os.listdir(TEST_DIR)):
        if not fn.lower().endswith((".jpg", ".png", ".jpeg")):
            continue
        gts = meta.get(fn) or meta.get(fn.replace("\\", "/"))
        if not gts:
            continue
        img = read_img(os.path.join(TEST_DIR, fn))
        dets = detect_yolo(img, conf=0.30, imgsz=960)
        if not dets:
            miss += len(gts)
            continue
        crops, owners = [], []
        for g in gts:
            bi, best = 0.0, None
            for d in dets:
                v = _iou(d.bbox, g["bbox"])
                if v > bi:
                    bi, best = v, d
            if best is None or bi < 0.35:
                miss += 1
                continue
            crops.append(upright_crop(img, best.box))
            owners.append(g["sku_id"])
        if crops:
            qs.append(ext.extract(crops, tta=True))
            ys.extend(owners)
    Q = np.concatenate(qs).astype(np.float32)
    Y, MISS = ys, miss
    np.savez_compressed(CACHE960, q=Q, y=np.array(Y), miss=MISS)
    print("960 cache: q=%s miss=%d" % (Q.shape, MISS))

# 目录外 960
U = np.stack([u for fn, u in UNKS if "huaxi" not in fn])
N = len(U)
Sq = np.full((len(Q), len(CLASSES)), -1.0)
Su = np.full((N, len(CLASSES)), -1.0)
simq = Q @ MAT.T
simu = U @ MAT.T
for j, c in enumerate(CLASSES):
    sel = np.array([i for i, s in enumerate(IDS) if s == c])
    Sq[:, j] = simq[:, sel].max(1)
    Su[:, j] = simu[:, sel].max(1)

Yoh = np.zeros((len(IDS), len(CLASSES)), np.float32)
for i, s in enumerate(IDS):
    Yoh[i, CLASSES.index(s)] = 1
A = np.linalg.solve(MAT @ MAT.T + np.eye(len(IDS)), Yoh)
Hq, Hu = (Q @ MAT.T) @ A, (U @ MAT.T) @ A


def report(tag, thr=0.62, m=0.03, use_head=True):
    def run(S, H, okhead):
        top = S.argmax(1)
        v1 = S.max(1)
        v2 = np.sort(S, 1)[:, -2]
        ok = (v1 >= thr) & (v1 - v2 >= m)
        if use_head:
            ht, h1 = H.argmax(1), H.max(1)
            hm = h1 - np.sort(H, 1)[:, -2]
            res = ok.copy()
            rescue = (~ok) & (v1 >= 0.45) & (ht == top) & (h1 >= 0.20) & (hm >= 0.08)
            res |= rescue
            return res, top, int(rescue.sum())
        return ok, top, 0
    okq, topq, resc = run(Sq, Hq, True)
    good = sum(1 for a, t, y in zip(okq, topq, Y) if a and CLASSES[t] == y)
    bad = sum(1 for a, t, y in zip(okq, topq, Y) if a and CLASSES[t] != y)
    oku, topu, _ = run(Su, Hu, True)
    print("%s 正确=%d 串货=%d 拒识=%d 漏检=%d 准确率=%.2f%% 未知放行=%d 头救回=%d"
          % (tag, good, bad, int((~okq).sum()), MISS, 100 * good / (len(Y) + MISS), int(oku.sum()), resc))


report("960 纯 kNN", use_head=False)
report("960 kNN+头", use_head=True)
