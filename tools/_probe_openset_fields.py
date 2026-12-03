# -*- coding: utf-8 -*-
"""打印目录外样本的原始判定字典（含决胜头置信度/幅度、via）。"""
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
from core.align import upright_crop  # noqa: E402
from core.imgio import imread_u  # noqa: E402
from core.pipeline import CheckoutPipeline  # noqa: E402

BASE = os.path.join(ROOT, "app")
pipe = CheckoutPipeline(os.path.join(BASE, "data"), models_dir=os.path.join(BASE, "models"),
                        arch="densenet121", detector="yolo",
                        yolo_weights=os.path.join(BASE, "models", "yolo_product.pt"), yolo_conf=0.30)

for f in ("u04_yili_box.jpg", "u05_yili_gift.jpg", "u07_wangzai_box.jpg"):
    img = imread_u(os.path.join(ROOT, "dataset", "_unknown", f))
    h, w = img.shape[:2]
    if max(h, w) > 1600:
        s = 1600.0 / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)))
    for d in pipe._detect(img):
        patch = upright_crop(img, d.box)
        if patch is None:
            continue
        m = pipe.db.match(pipe.ext.extract([patch])[0], threshold=0.62, margin_min=0.03)
        print("%-22s %-7s %-16s score=%.3f margin=%.3f head=%.3f/%.3f via=%s"
              % (f, m.get("status"), (m.get("name") or "")[:14], m.get("score") or 0,
                 m.get("margin") or 0, m.get("head_conf") or 0, m.get("head_margin") or 0, m.get("via")))
