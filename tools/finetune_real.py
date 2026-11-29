# -*- coding: utf-8 -*-
"""用用户实拍图微调检测器：真实照片 + 增强副本，混合原合成训练集。

产物：
  dataset/yolo/images/real/*, dataset/yolo/labels/real/*   （实拍与增强）
  dataset/yolo/data_real.yaml
  runs/product_real/weights/best.pt
"""
import os
import random
import shutil

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from ultralytics import YOLO

ROOT = r"C:\Users\芦靖琪\Desktop\智慧商超"
YOLO_DIR = os.path.join(ROOT, "dataset", "yolo")
IMG_REAL = os.path.join(YOLO_DIR, "images", "real")
LBL_REAL = os.path.join(YOLO_DIR, "labels", "real")
SRC = r"C:\Users\芦靖琪\Downloads"

# 原图上的商品框（归一化 x1,y1,x2,y2），单类 product
SAMPLES = [
    ("IMG_20261127_143146.jpg", [(0.025, 0.020, 0.645, 0.925)]),
    ("IMG_20261127_143149.jpg", [(0.015, 0.055, 0.505, 0.810)]),
    ("IMG_20261127_143152.jpg", [(0.085, 0.315, 0.510, 0.780)]),
    ("IMG_20261127_143156.jpg", [(0.095, 0.120, 0.745, 0.735),
                                 (0.280, 0.800, 0.560, 0.995)]),
]


def clip_box(b):
    x1, y1, x2, y2 = b
    x1, x2 = sorted((max(0.0, x1), min(1.0, x2)))
    y1, y2 = sorted((max(0.0, y1), min(1.0, y2)))
    if x2 - x1 < 0.02 or y2 - y1 < 0.02:
        return None
    return (x1, y1, x2, y2)


def write_pair(tag, im, boxes):
    w, h = im.size
    if max(w, h) > 960:
        k = 960.0 / max(w, h)
        im = im.resize((int(w * k), int(h * k)), Image.LANCZOS)
    im.save(os.path.join(IMG_REAL, tag + ".jpg"), quality=92)
    with open(os.path.join(LBL_REAL, tag + ".txt"), "w") as f:
        for x1, y1, x2, y2 in boxes:
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            f.write("0 %.6f %.6f %.6f %.6f\n" % (cx, cy, x2 - x1, y2 - y1))


def main():
    os.makedirs(IMG_REAL, exist_ok=True)
    os.makedirs(LBL_REAL, exist_ok=True)
    random.seed(7)

    for fn, boxes in SAMPLES:
        base = Image.open(os.path.join(SRC, fn)).convert("RGB")
        name = os.path.splitext(fn)[0]
        write_pair(name, base, [clip_box(b) for b in boxes if clip_box(b)])

        # 亮度
        for tag, k in (("b08", 0.8), ("b12", 1.2)):
            write_pair(f"{name}_{tag}", ImageEnhance.Brightness(base).enhance(k), boxes)
        # 模糊 / 锐化
        write_pair(f"{name}_blur", base.filter(ImageFilter.GaussianBlur(1.0)), boxes)
        write_pair(f"{name}_sharp", ImageEnhance.Sharpness(base).enhance(1.5), boxes)
        # 水平翻转
        flip = base.transpose(Image.FLIP_LEFT_RIGHT)
        fb = [clip_box((1 - x2, y1, 1 - x1, y2)) for x1, y1, x2, y2 in boxes]
        write_pair(f"{name}_flip", flip, [b for b in fb if b])
        # 裁边（给尺度与位置多样性）
        w, h = base.size
        for tag, m in (("c04", 0.04), ("c10", 0.10), ("c16", 0.16)):
            x1 = min(b[0] for b in boxes) - m
            y1 = min(b[1] for b in boxes) - m
            x2 = max(b[2] for b in boxes) + m
            y2 = max(b[3] for b in boxes) + m
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(1.0, x2), min(1.0, y2)
            px = (int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h))
            canvas = base.crop(px)
            cw, ch = canvas.size
            nb = []
            for (bx1, by1, bx2, by2) in boxes:
                nb.append(clip_box(((bx1 * w - px[0]) / cw, (by1 * h - px[1]) / ch,
                                    (bx2 * w - px[0]) / cw, (by2 * h - px[1]) / ch)))
            write_pair(f"{name}_{tag}", canvas, [b for b in nb if b])

    n = len(os.listdir(IMG_REAL))
    print("real images:", n)

    cfg = os.path.join(YOLO_DIR, "data_real.yaml")
    with open(cfg, "w", encoding="utf-8") as f:
        f.write("path: %s\n" % YOLO_DIR.replace("\\", "/"))
        f.write("train:\n  - images/train\n  - images/real\n")
        f.write("val: images/val\nnames:\n  0: product\n")

    model = YOLO(os.path.join(ROOT, "app", "models", "yolo_product.pt"))
    model.train(
        data=cfg, epochs=10, imgsz=512, batch=2, device=0, workers=0,
        mosaic=0.3, lr0=0.003, patience=20, amp=True, cache=False,
        project=os.path.join(ROOT, "runs"), name="product_real", exist_ok=True,
    )
    best = os.path.join(ROOT, "runs", "product_real", "weights", "best.pt")
    if os.path.exists(best):
        shutil.copyfile(best, os.path.join(ROOT, "app", "models", "yolo_product_real.pt"))
        print("[export] -> app/models/yolo_product_real.pt")
        m = YOLO(best).val(data=os.path.join(YOLO_DIR, "data.yaml"), imgsz=512,
                           batch=2, device=0, workers=0)
        print("[synthetic val] mAP50=%.4f mAP50-95=%.4f" % (m.box.map50, m.box.map))


if __name__ == "__main__":
    main()
