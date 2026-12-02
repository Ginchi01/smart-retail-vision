# -*- coding: utf-8 -*-
"""对比新旧检测器对“单张识别”的影响：同一批真实照片，检测→裁切→特征→kNN。"""
import glob
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
from core.pipeline import CheckoutPipeline  # noqa: E402
from core.segment import detect_yolo  # noqa: E402
from core.align import upright_crop  # noqa: E402

BASE = os.path.join(ROOT, "app")
HUAXI = r"C:\Users\芦靖琪\Documents\Tencent Files\1079450503\nt_qq\nt_data\Pic\2026-11\Ori\1d9a2240710a0c8d762815adb226c8cc.jpeg"

pipe = CheckoutPipeline(os.path.join(BASE, "data"), models_dir=os.path.join(BASE, "models"),
                        arch="densenet121", detector="yolo",
                        yolo_weights=os.path.join(BASE, "models", "yolo_product.pt"), yolo_conf=0.30)
pipe.threshold, pipe.margin_min = 0.62, 0.03
WEIGHTS = sys.argv[1:] or [
    os.path.join(BASE, "models", "yolo_product_v2_old_20261202.pt"),
    os.path.join(BASE, "models", "yolo_product.pt"),
]


def run(weights, img):
    d = detect_yolo(img, weights=weights, conf=0.30, imgsz=640)
    if not d:
        return None
    p = upright_crop(img, d[0].box)
    m = pipe.db.match(pipe.ext.extract([p])[0], threshold=0.0, margin_min=0.0)
    x0, y0, x1, y1 = d[0].bbox
    return (m.get("sku_id"), m.get("name"), m.get("score") or 0, m.get("margin") or 0,
            (x1 - x0, y1 - y0), d[0].score)


files = [HUAXI] + sorted(glob.glob(os.path.join(ROOT, "dataset", "yolo_v2", "images", "real_val", "*.jpg")))
print("%-32s %s" % ("图", "  ".join(os.path.basename(w)[:18] for w in WEIGHTS)))
for f in files:
    img = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    s = min(1.0, 1280.0 / max(h, w))
    img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
    cols = []
    for wt in WEIGHTS:
        r = run(wt, img)
        cols.append("%s %.3f/%.3f %s" % ((r[0] or "-"), r[2], r[3], r[4]) if r else "无框")
    print("%-32s %s" % (os.path.basename(f)[:30], "  ".join("%-28s" % c for c in cols)))
