"""目录外商品压测：这些商品不在 28 SKU 库里，用来判断 threshold 能降到多少而不误认。"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))

from core.align import upright_crop  # noqa: E402
from core.feature import FeatureExtractor  # noqa: E402
from core.segment import detect_yolo, _iou  # noqa: E402
from _exp_scoring import DB, load_db, norm  # noqa: E402

UNK = os.path.join(ROOT, "dataset", "_unknown")
mat, ids = load_db()
ext = FeatureExtractor()

for fn in sorted(os.listdir(UNK)):
    if not fn.lower().endswith((".jpg", ".png")):
        continue
    img = cv2.imdecode(np.fromfile(os.path.join(UNK, fn), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        continue
    dets = detect_yolo(img, conf=0.30)
    if not dets:
        print("%-28s no detection" % fn)
        continue
    d = max(dets, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    q = ext.extract_one(upright_crop(img, d.box))[None, :]
    sims = mat @ q[0]
    top = np.argsort(-sims)[:5]
    best_sku, best = ids[top[0]], float(sims[top[0]])
    second = max([float(sims[i]) for i in top[1:]] or [0.0])
    print("%-28s top1=%-6s score=%.3f margin=%.3f" % (fn, best_sku, best, best - second))
