# -*- coding: utf-8 -*-
"""把生成的图标裁成满幅绿底方图，输出 PWA 需要的 192/512"""
import os
import sys

import numpy as np
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "dataset", "raw", "icon_src.png")
OUT = os.path.join(ROOT, "app", "static")

img = cv2.imdecode(np.fromfile(SRC, dtype=np.uint8), cv2.IMREAD_COLOR)
h, w = img.shape[:2]
# 找非白区域（绿色方块）
mask = ((255 - img.astype(np.int16)).max(axis=2) > 25).astype(np.uint8)
ys, xs = np.where(mask > 0)
x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
# 取正方形
side = max(x1 - x0, y1 - y0)
cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
x0, y0 = max(0, cx - side // 2), max(0, cy - side // 2)
crop = img[y0:y0 + side, x0:x0 + side]
for size in (192, 512):
    rs = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", rs)
    buf.tofile(os.path.join(OUT, "icon-%d.png" % size))
print("icons ok")
