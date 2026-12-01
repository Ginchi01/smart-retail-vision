"""诊断：当前 98.9% 口径下，哪 3 条还拒识、哪 2 条是检测漏检。只跑检测，不重算特征。"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from _exp_scoring import CACHE, TEST_DIR, META, load_db, read_img, _iou, upright_crop  # noqa: E402
from core.segment import detect_yolo  # noqa: E402

MAT, IDS = load_db()
z = np.load(CACHE)
Q, Y, MISS = z["q"], list(z["y"]), int(z["miss"])

meta = json.load(open(META, encoding="utf-8"))
if isinstance(meta, dict) and "test" in meta:
    meta = meta["test"]
names, owners = [], []
for fn in sorted(os.listdir(TEST_DIR)):
    if not fn.lower().endswith((".jpg", ".png", ".jpeg")):
        continue
    gts = meta.get(fn) or meta.get(fn.replace("\\", "/"))
    if not gts:
        continue
    img = read_img(os.path.join(TEST_DIR, fn))
    dets = detect_yolo(img, conf=0.30)
    if not dets:
        continue
    got = 0
    for g in gts:
        bi, best = 0.0, None
        for d in dets:
            v = _iou(d.bbox, g["bbox"])
            if v > bi:
                bi, best = v, d
        if best is None or bi < 0.35:
            continue
        names.append(fn)
        owners.append(g["sku_id"])
        got += 1
print("mapped", len(names), "queries; cache", len(Q))


def rank(x):
    s = MAT @ x
    out = {}
    for v, sid in zip(s, IDS):
        if v > out.get(sid, -9):
            out[sid] = float(v)
    top = sorted(out.items(), key=lambda kv: -kv[1])[:2]
    return top[0], top[1]


rej = 0
for i, (q, y) in enumerate(zip(Q, Y)):
    (s1, v1), (_, v2) = rank(q)
    if not (v1 >= 0.62 and v1 - v2 >= 0.03):
        rej += 1
        print("拒识 idx=%d 真值=%s top=%s score=%.4f margin=%.4f 文件=%s" % (i, y, s1, v1, v2, names[i]))
print("拒识总数", rej, "检测漏检", MISS)
