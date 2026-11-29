# -*- coding: utf-8 -*-
"""对比经典分割在实拍图上的框质量（不加载模型，纯 CPU 算法）。"""
import sys
sys.path.insert(0, "app")
import cv2
from core.segment import detect

files = [
    r"C:\Users\芦靖琪\Downloads\IMG_20261127_143146.jpg",
    r"C:\Users\芦靖琪\Downloads\IMG_20261127_143149.jpg",
    r"C:\Users\芦靖琪\Downloads\IMG_20261127_143152.jpg",
    r"C:\Users\芦靖琪\Downloads\IMG_20261127_143156.jpg",
]
for f in files:
    img = cv2.imdecode(__import__("numpy").fromfile(f, dtype="uint8"), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    small = cv2.resize(img, (1280, int(1280 * h / w)))
    dets = detect(small)
    print(f.split("\\")[-1], "cv boxes", len(dets))
    for d in dets[:6]:
        print("   ", [int(v) for v in d.bbox], round(float(d.score), 3))
