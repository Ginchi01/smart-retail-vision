# -*- coding: utf-8 -*-
"""在桌面上框出两个真实商品，先看一眼框得准不准（只生成可视化，不训练）。"""
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "dataset", "desk_real")
OUT = os.path.join(ROOT, "dataset", "_diag_shelf", "desk_label_check.jpg")

BOXES = [(392, 300, 494, 560), (505, 425, 668, 568)]   # 华西牛奶 / 康师傅红烧牛肉面

img = cv2.imdecode(np.fromfile(os.path.join(SRC, "desk_00.jpg"), np.uint8), cv2.IMREAD_COLOR)
for i, (x0, y0, x1, y1) in enumerate(BOXES):
    cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 0), 3)
    cv2.putText(img, "P%d" % (i + 1), (x0, max(20, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
ok, buf = cv2.imencode(".jpg", img)
buf.tofile(OUT)
print(OUT)
