# -*- coding: utf-8 -*-
"""重新裁维达抽纸：去掉键盘与右侧抽出的纸巾，保留包装正面与 logo。"""
import os
from PIL import Image

src = r"C:\Users\芦靖琪\Downloads\IMG_20261127_143156.jpg"
im = Image.open(src).convert("RGB")
w, h = im.size
box = (int(0.095 * w), int(0.400 * h), int(0.745 * w), int(0.735 * h))
im.crop(box).save(r"C:\Users\芦靖琪\Desktop\智慧商超\docs\real_products\维达抽纸.jpg", quality=92)
print(im.crop(box).size)
