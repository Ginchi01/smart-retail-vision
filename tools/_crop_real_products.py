# -*- coding: utf-8 -*-
"""从 4 张实拍图中裁出商品主体（PIL 写盘，兼容中文路径）。"""
import os
from PIL import Image

SRC = r"C:\Users\芦靖琪\Downloads"
OUT = r"C:\Users\芦靖琪\Desktop\智慧商超\docs\real_products"
os.makedirs(OUT, exist_ok=True)

CROPS = {
    "光明鲜牛奶": ("IMG_20261127_143146.jpg", (0.025, 0.020, 0.645, 0.925)),
    "新希望牛奶": ("IMG_20261127_143149.jpg", (0.015, 0.055, 0.505, 0.810)),
    "相印手帕纸": ("IMG_20261127_143152.jpg", (0.085, 0.315, 0.510, 0.780)),
    "维达抽纸": ("IMG_20261127_143156.jpg", (0.095, 0.120, 0.998, 0.735)),
}

for name, (fn, box) in CROPS.items():
    im = Image.open(os.path.join(SRC, fn)).convert("RGB")
    w, h = im.size
    x1, y1, x2, y2 = [int(round(v * d)) for v, d in zip(box, (w, h, w, h))]
    patch = im.crop((x1, y1, x2, y2))
    patch.save(os.path.join(OUT, name + ".jpg"), quality=92)
    print(name, patch.size)
