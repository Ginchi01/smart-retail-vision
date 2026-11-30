"""用新的 0.60 / 0.03 口径复核：实拍华西应放行，目录外商品应全部拒识。"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))

from core.align import upright_crop  # noqa: E402
from core.feature import FeatureExtractor  # noqa: E402
from core.segment import detect_yolo  # noqa: E402
from core.db import FeatureDB  # noqa: E402

DB = os.path.join(ROOT, "app", "data", "smartmarket.db")
UNK = os.path.join(ROOT, "dataset", "_unknown")
db = FeatureDB(DB)
ext = FeatureExtractor()

for fn in sorted(os.listdir(UNK)):
    if not fn.lower().endswith((".jpg", ".png")):
        continue
    img = cv2.imdecode(np.fromfile(os.path.join(UNK, fn), np.uint8), cv2.IMREAD_COLOR)
    dets = detect_yolo(img, conf=0.30)
    if not dets:
        print("%-26s 检测不到" % fn)
        continue
    d = max(dets, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    q = ext.extract_one(upright_crop(img, d.box))
    m = db.match(q)
    print("%-26s status=%-7s sku=%-6s score=%.3f margin=%.3f votes=%d" % (
        fn, m.get("status"), m.get("sku_id") or "-", m.get("score", 0), m.get("margin", 0), m.get("votes", 0)))
