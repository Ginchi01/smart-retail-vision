# -*- coding: utf-8 -*-
"""实时现场常见的坏条件：暗光、噪点、运动模糊、逆光、手抖 + 商品小。测检测召回。"""
import glob
import json
import os
import random
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS = os.path.join(ROOT, "dataset")
sys.path.insert(0, os.path.join(ROOT, "app"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from core.segment import detect_yolo  # noqa: E402
from prepare_demo_dataset import imread_u, paste, jpeg_roundtrip  # noqa: E402

W, H = 960, 540          # 与网页实时上传尺寸一致
WEIGHTS = os.path.join(ROOT, "app", "models", "yolo_product.pt")


def load_products():
    cat = json.load(open(os.path.join(DS, "catalog.json"), encoding="utf-8"))
    out = []
    for c in cat:
        d = os.path.join(DS, c["dir"])
        ip, mp = os.path.join(d, c["sku_id"] + ".png"), os.path.join(d, c["sku_id"] + "_mask.png")
        if os.path.exists(ip) and os.path.exists(mp):
            im, mk = imread_u(ip), imread_u(mp, cv2.IMREAD_GRAYSCALE)
            if im is not None and mk is not None and mk.max() > 0:
                out.append((im, mk))
    return out


def load_bgs():
    return [cv2.resize(imread_u(f), (W, H)) for f in sorted(glob.glob(os.path.join(DS, "bg_real", "*")))
            if imread_u(f) is not None]


def iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1e-6, ua)


def motion_blur(img, k=9):
    ker = np.zeros((k, k), np.float32)
    ker[k // 2, :] = 1.0 / k
    return cv2.filter2D(img, -1, ker)


def degrade(img, mode, rng):
    out = img.astype(np.float32)
    if "dark" in mode:
        out *= rng.uniform(0.30, 0.45)
        out += np.random.normal(0, 10, out.shape)
    if "noise" in mode:
        out += np.random.normal(0, rng.uniform(6, 16), out.shape)
    if "backlight" in mode:
        g = np.linspace(1.8, 0.7, out.shape[1])[None, :, None]
        out = out * g
    out = np.clip(out, 0, 255).astype(np.uint8)
    if "motion" in mode:
        out = motion_blur(out, 11)
    if "blur" in mode:
        out = cv2.GaussianBlur(out, (0, 0), 1.4)
    return jpeg_roundtrip(out, 60)


def main():
    prods, bgs = load_products(), load_bgs()
    rng = random.Random(11)
    print("商品 %d / 背景 %d / 帧 %dx%d（实时实际上传尺寸）" % (len(prods), len(bgs), W, H))

    for mode in ["干净", "暗光", "暗光+噪点+运动", "逆光+噪点", "全叠加"]:
        for ratio in (0.18, 0.35):
            hit = tot = 0
            for k in range(12):
                bg = rng.choice(bgs).copy()
                p = rng.choice(prods)
                th = int(ratio * H)
                box = None
                for _ in range(20):
                    cx, cy = rng.randint(int(W * 0.25), int(W * 0.75)), rng.randint(int(H * 0.4), int(H * 0.8))
                    box = paste(bg, p[0], p[1], (cx, cy), rng.uniform(-15, 15), th, shadow=True)
                    if box:
                        break
                if not box:
                    continue
                scene = bg if mode == "干净" else degrade(bg, mode, rng)
                dets = detect_yolo(scene, weights=WEIGHTS, conf=0.30, imgsz=640)
                tot += 1
                if max((iou(d.bbox, box) for d in dets), default=0) >= 0.5:
                    hit += 1
            print("%-12s 商品高占比 %2d%%: 检出 %2d/%2d" % (mode, int(ratio * 100), hit, tot))


if __name__ == "__main__":
    main()
