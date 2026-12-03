# -*- coding: utf-8 -*-
"""多帧特征累加实验：同一件商品在连续几帧里取特征平均再匹配，
看分数/领先幅度能不能从「把握不足」抬到「可识别」。
用法：python tools\\_exp_multiframe.py
"""
import glob
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from core.align import upright_crop  # noqa: E402
from core.imgio import imread_u  # noqa: E402
from core.pipeline import CheckoutPipeline  # noqa: E402
from core.segment import detect_yolo  # noqa: E402

BASE = os.path.join(ROOT, "app")
DESK = os.path.join(ROOT, "dataset", "desk_real")
GT = [(392, 300, 494, 560, "SKU028", "华西牛奶"), (505, 425, 668, 568, "SKU002", "泡面箱")]

pipe = CheckoutPipeline(os.path.join(BASE, "data"), models_dir=os.path.join(BASE, "models"),
                        arch="densenet121", detector="yolo",
                        yolo_weights=os.path.join(BASE, "models", "yolo_product.pt"), yolo_conf=0.30)


def crop_of(img, box, margin=0.02):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    x0 = int(max(0, x0 - w * margin)); x1 = int(min(img.shape[1], x1 + w * margin))
    y0 = int(max(0, y0 - h * margin)); y1 = int(min(img.shape[0], y1 + h * margin))
    p = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
    return upright_crop(img, p)


frames = sorted(glob.glob(os.path.join(DESK, "desk_*.jpg")))
print("帧数 %d" % len(frames))
for x0, y0, x1, y1, sku, name in GT:
    feats = []
    for f in frames:
        img = imread_u(f)
        # 用检测框（更贴近线上），检测不到就用标注框
        dets = detect_yolo(img, weights=pipe.yolo_weights, conf=0.30, imgsz=640)
        box = (x0, y0, x1, y1)
        best, bi = None, 0.0
        for d in dets:
            dx0, dy0, dx1, dy1 = d.bbox
            ix = max(0, min(dx1, x1) - max(dx0, x0))
            iy = max(0, min(dy1, y1) - max(dy0, y0))
            inter = ix * iy
            ua = (dx1 - dx0) * (dy1 - dy0) + (x1 - x0) * (y1 - y0) - inter
            v = inter / max(1e-6, ua)
            if v > bi:
                best, bi = (dx0, dy0, dx1, dy1), v
        if best and bi >= 0.3:
            box = best
        p = crop_of(img, box)
        if p is not None:
            feats.append(pipe.ext.extract([p])[0])
    if not feats:
        print("%s 没取到特征" % name)
        continue
    F = np.stack(feats)
    print("\n== %s（%s）用了 %d 帧" % (name, sku, len(F)))
    for k in (1, 2, 3, 5, 8):
        avg = F[:k].mean(axis=0)
        avg = avg / (np.linalg.norm(avg) + 1e-8)
        m = pipe.db.match(avg, threshold=0.0, margin_min=0.0)
        print("  前 %d 帧平均: %-22s 分 %.3f 差 %.3f %s"
              % (k, (m.get("name") or "?")[:20], m.get("score") or 0, m.get("margin") or 0,
                 "命中" if m.get("sku_id") == sku else "不对"))
