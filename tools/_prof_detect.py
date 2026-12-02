# -*- coding: utf-8 -*-
"""拆开 /api/detect 服务端耗时：检测 / 裁剪 / 特征 / kNN。"""
import os
import sys
import time

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
from core.pipeline import CheckoutPipeline  # noqa: E402
from core.align import upright_crop  # noqa: E402
from core.segment import detect_yolo  # noqa: E402

BASE = os.path.join(ROOT, "app")
HUAXI = r"C:\Users\芦靖琪\Documents\Tencent Files\1079450503\nt_qq\nt_data\Pic\2026-11\Ori\1d9a2240710a0c8d762815adb226c8cc.jpeg"

img = cv2.imdecode(np.fromfile(HUAXI, np.uint8), cv2.IMREAD_COLOR)
h, w = img.shape[:2]
s = 1280.0 / max(h, w)
img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
print("帧", img.shape, "cuda", torch.cuda.is_available())

pipe = CheckoutPipeline(os.path.join(BASE, "data"), models_dir=os.path.join(BASE, "models"),
                        arch="densenet121", detector="yolo",
                        yolo_weights=os.path.join(BASE, "models", "yolo_product.pt"), yolo_conf=0.30)
print("extractor device:", getattr(pipe.ext, "device", "?"))

for imgsz in (640, 960, 1280):
    for _ in range(2):
        detect_yolo(img, weights=os.path.join(BASE, "models", "yolo_product.pt"), imgsz=imgsz)
    t0 = time.time()
    for _ in range(5):
        dets = detect_yolo(img, weights=os.path.join(BASE, "models", "yolo_product.pt"), imgsz=imgsz)
    det_t = (time.time() - t0) / 5

    crops = [upright_crop(img, d.box) for d in dets]
    crops = [c for c in crops if c is not None]
    for _ in range(2):
        feats = pipe.ext.extract(crops)
    t0 = time.time()
    for _ in range(5):
        feats = pipe.ext.extract(crops)
    feat_t = (time.time() - t0) / 5

    t0 = time.time()
    for _ in range(5):
        m = pipe.db.match(feats[0])
    m_t = (time.time() - t0) / 5

    t0 = time.time()
    for _ in range(3):
        pipe.recognize(img, annotate=False)
    total = (time.time() - t0) / 3
    print("imgsz=%-5d 框=%d 检测 %.0fms | 特征 %.0fms(%d块) | kNN %.1fms | recognize %.0fms" % (
        imgsz, len(dets), det_t * 1000, feat_t * 1000, len(crops), m_t * 1000, total * 1000))
