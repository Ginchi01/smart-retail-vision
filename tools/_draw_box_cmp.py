# -*- coding: utf-8 -*-
"""把新旧检测器在同一张特写照上的框画出来对比。"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
from core.segment import detect_yolo  # noqa: E402

BASE = os.path.join(ROOT, "app")
HUAXI = r"C:\Users\芦靖琪\Documents\Tencent Files\1079450503\nt_qq\nt_data\Pic\2026-11\Ori\1d9a2240710a0c8d762815adb226c8cc.jpeg"
TISSUE = os.path.join(ROOT, "dataset", "yolo_v2", "images", "real_val", "IMG_20261127_143152_sharp.jpg")
OUT = os.path.join(ROOT, "dataset", "_diag_shelf")
os.makedirs(OUT, exist_ok=True)

for tag, path in (("huaxi", HUAXI), ("tissue", TISSUE)):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    s = min(1.0, 1280.0 / max(h, w))
    img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
    for color, name, wt in (((0, 255, 0), "old", "yolo_product_v2_old_20261202.pt"),
                            ((0, 128, 255), "v3", "yolo_product.pt")):
        dets = detect_yolo(img, weights=os.path.join(BASE, "models", wt), conf=0.30, imgsz=640)
        if dets:
            x0, y0, x1, y1 = dets[0].bbox
            cv2.rectangle(img, (x0, y0), (x1, y1), color, 4)
            cv2.putText(img, "%s %.2f" % (name, dets[0].score), (x0 + 6, max(28, y0 + 30)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    buf.tofile(os.path.join(OUT, "cmp_%s.jpg" % tag))
    print(os.path.join(OUT, "cmp_%s.jpg" % tag))
