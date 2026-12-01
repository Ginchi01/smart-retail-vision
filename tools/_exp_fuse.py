"""多视角融合实验：同一件商品换 3 个裁切视角，特征平均后再检索，看能不能把近似 SKU 分开。"""
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))

from _exp_scoring import CACHE, META, TEST_DIR, load_db  # noqa: E402
from _exp_upload import score_map  # noqa: E402
from core.align import upright_crop  # noqa: E402
from core.feature import FeatureExtractor  # noqa: E402
from core.segment import detect_yolo, _iou  # noqa: E402

MAT, IDS = load_db()
z = np.load(CACHE)
Q, Y = z["q"], list(z["y"])

# 重建每条 query 的来源：与 build_queries 的遍历顺序一致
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
        best, bi = None, 0.0
        for d in dets:
            v = _iou(d.bbox, g["bbox"])
            if v > bi:
                bi, best = v, d
        if best is None or bi < 0.35:
            continue
        items.append((fn, g["sku_id"], best.bbox))
print("映射", len(items), "缓存", len(Y))
assert len(items) == len(Y)

rej = []
for i, (q, y) in enumerate(zip(Q, Y)):
    sc = sorted(score_map(q, MAT, IDS, "max").items(), key=lambda kv: -kv[1])
    s1, v1 = sc[0]
    v2 = sc[1][1] if len(sc) > 1 else 0.0
    if not (v1 >= 0.62 and v1 - v2 >= 0.03):
        rej.append(i)
print("拒识", len(rej))

ext = FeatureExtractor()
pads = [1.0, 0.90, 1.10]


def fuse(img, box):
    feats = []
    for p in pads:
        x1, y1, x2, y2 = box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w, h = (x2 - x1) * p, (y2 - y1) * p
        pts = np.array([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2],
                        [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]], np.float32)
        patch = upright_crop(img, pts)
        if patch is not None:
            feats.append(ext.extract_one(patch))
    f = np.mean(feats, axis=0)
    return f / (np.linalg.norm(f) + 1e-8)


print("\n逐条：真值 | 单视角 s1/s2/margin -> 三视角融合 s1/s2/margin")
fixed = wrong = 0
for i in rej:
    fn, sku, box = items[i]
    img = cv2.imdecode(np.fromfile(os.path.join(TEST_DIR, fn), np.uint8), cv2.IMREAD_COLOR)
    f = fuse(img, box)
    sc = sorted(score_map(f, MAT, IDS, "max").items(), key=lambda kv: -kv[1])
    s1, v1 = sc[0]; v2 = sc[1][1]
    old = sorted(score_map(Q[i], MAT, IDS, "max").items(), key=lambda kv: -kv[1])
    o1, ov1 = old[0]; ov2 = old[1][1]
    new_ok = v1 >= 0.62 and v1 - v2 >= 0.03
    if new_ok:
        fixed += 1 if s1 == sku else 0
        wrong += 0 if s1 == sku else 1
    print("%-26s %-7s | %.3f/%.3f/%.3f -> %.3f/%.3f/%.3f  %s" % (
        fn[:24], sku, ov1, ov2, ov1 - ov2, v1, v2, v1 - v2,
        ("PASS OK" if (new_ok and s1 == sku) else ("PASS WRONG->" + s1 if new_ok else "reject"))))

print("\n融合救回 %d 条，新串货 %d 条（共 %d 条被拒）" % (fixed, wrong, len(rej)))
