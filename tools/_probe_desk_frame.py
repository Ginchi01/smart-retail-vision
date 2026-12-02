# -*- coding: utf-8 -*-
"""在“真实桌面”这一帧上，看检测器到底给了哪些框、各自置信度多少，以及低阈值下
真商品（华西牛奶盒，画面左下）能不能被找到。"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
from core.segment import detect_yolo  # noqa: E402
from core.align import upright_crop  # noqa: E402
from core.pipeline import CheckoutPipeline  # noqa: E402

BASE = os.path.join(ROOT, "app")
W = os.path.join(BASE, "models", "yolo_product.pt")
img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "dataset", "_diag_shelf", "webcam_now.jpg"), np.uint8),
                   cv2.IMREAD_COLOR)
print("帧", img.shape)
pipe = CheckoutPipeline(os.path.join(BASE, "data"), models_dir=os.path.join(BASE, "models"),
                        arch="densenet121", detector="yolo", yolo_weights=W, yolo_conf=0.30)
pipe.threshold, pipe.margin_min = 0.62, 0.03

for conf in (0.20, 0.30, 0.45):
    dets = detect_yolo(img, weights=W, conf=conf, imgsz=640)
    print("\n== 检测 conf>=%.2f : %d 个框" % (conf, len(dets)))
    for d in dets:
        p = upright_crop(img, d.box)
        m = pipe.db.match(pipe.ext.extract([p])[0], threshold=0.0, margin_min=0.0) if p is not None else {}
        x0, y0, x1, y1 = d.bbox
        print("  检测%.2f bbox=(%3d,%3d,%3d,%3d) 尺寸%3dx%3d → %-22s 分%.2f 差%.3f" % (
            d.score, x0, y0, x1, y1, x1 - x0, y1 - y0,
            (m.get("name") or "?")[:22], m.get("score") or 0, m.get("margin") or 0))
