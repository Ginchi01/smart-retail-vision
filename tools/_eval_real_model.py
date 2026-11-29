# -*- coding: utf-8 -*-
"""用微调后的权重在 4 张实拍图上跑检测，看框是否收敛成单目标。"""
import os
from ultralytics import YOLO

ROOT = r"C:\Users\芦靖琪\Desktop\智慧商超"
SRC = r"C:\Users\芦靖琪\Downloads"
CROPS = os.path.join(ROOT, "docs", "real_products")

imgs = [
    os.path.join(SRC, "IMG_20261127_143146.jpg"),
    os.path.join(SRC, "IMG_20261127_143149.jpg"),
    os.path.join(SRC, "IMG_20261127_143152.jpg"),
    os.path.join(SRC, "IMG_20261127_143156.jpg"),
    os.path.join(CROPS, "光明鲜牛奶.jpg"),
    os.path.join(CROPS, "新希望牛奶.jpg"),
    os.path.join(CROPS, "相印手帕纸.jpg"),
    os.path.join(CROPS, "维达抽纸.jpg"),
]

m = YOLO(os.path.join(ROOT, "runs", "product_real", "weights", "best.pt"))
for p in imgs:
    r = m.predict(p, imgsz=640, conf=0.25, verbose=False)[0]
    print(os.path.basename(p), r.orig_shape, "boxes", len(r.boxes))
    for b in r.boxes:
        xy = [int(v) for v in b.xyxy[0].tolist()]
        print("   ", round(float(b.conf[0]), 3), xy)
