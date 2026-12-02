# -*- coding: utf-8 -*-
"""在真实超市货架照片上跑检测器，看看“真场景”到底出多少框、框得准不准。
输出到 dataset\\_diag_shelf\\ *.jpg
"""
import glob
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
from core.segment import detect_yolo  # noqa: E402

W = os.path.join(ROOT, "app", "models", "yolo_product.pt")
OUT = os.path.join(ROOT, "dataset", "_diag_shelf")
os.makedirs(OUT, exist_ok=True)

files = sorted(glob.glob(os.path.join(ROOT, "dataset", "bg_real", "*.jpg")))
print("%-12s %8s %6s %6s %s" % ("图", "尺寸", "框数", "最大占比", "平均置信度"))
for f in files:
    img = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    s = min(1.0, 1280.0 / max(h, w))
    small = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
    dets = detect_yolo(small, weights=W, conf=0.30, imgsz=640)
    vis = small.copy()
    for d in dets:
        x0, y0, x1, y1 = d.bbox
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 200, 120), 2)
        cv2.putText(vis, "%.2f" % d.score, (x0, max(12, y0 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 120), 1)
    cv2.imwrite(os.path.join(OUT, os.path.basename(f)), vis)
    areas = [(d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]) for d in dets]
    print("%-12s %4dx%-4d %6d %6.3f %s" % (
        os.path.basename(f), small.shape[1], small.shape[0], len(dets),
        max(areas) / float(small.shape[0] * small.shape[1]) if areas else 0,
        ("%.2f" % (sum(d.score for d in dets) / len(dets))) if dets else "-"))
print("标注图 ->", OUT)
