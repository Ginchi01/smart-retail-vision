# -*- coding: utf-8 -*-
"""对比新旧检测器：真实桌面帧（留出） / 真实特写照 / 合成实时帧 / 空白场景误检。

用法：python tools\\_eval_det_v3.py weights1 [weights2 ...]
"""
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

DESK_VAL = os.path.join(DS, "desk_real", "desk_07.jpg")
DESK_BOXES = [(392, 300, 494, 560), (505, 425, 668, 568)]
W, H = 1280, 720


def iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1e-6, ua)


def match_count(dets, gts, thr=0.4):
    used = set()
    hit = 0
    for g in gts:
        for i, d in enumerate(dets):
            if i in used:
                continue
            if iou(d.bbox, g) >= thr:
                used.add(i)
                hit += 1
                break
    return hit, len(dets) - len(used)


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


def main():
    weights = sys.argv[1:] or [os.path.join(ROOT, "app", "models", "yolo_product.pt")]
    prods = load_products()
    bgs = [cv2.resize(imread_u(f), (W, H)) for f in sorted(glob.glob(os.path.join(DS, "bg_real", "*")))
           if imread_u(f) is not None]
    rng = random.Random(3)

    for w in weights:
        print("\n==== %s" % os.path.basename(w))
        # 1) 真实桌面（留出帧）
        img = imread_u(DESK_VAL)
        dets = detect_yolo(img, weights=w, conf=0.30, imgsz=640)
        hit, fp = match_count(dets, DESK_BOXES)
        print("真实桌面留出帧: 命中 %d/2, 误检 %d 个" % (hit, fp))
        for d in dets:
            print("   bbox=%s 检测%.2f" % (str(d.bbox), d.score))

        # 2) 真实特写照
        real = sorted(glob.glob(os.path.join(DS, "yolo_v2", "images", "real_val", "*.jpg")))
        ok = 0
        for f in real:
            im = imread_u(f)
            h0, w0 = im.shape[:2]
            s = min(1.0, 1280.0 / max(h0, w0))
            im = cv2.resize(im, (int(w0 * s), int(h0 * s))) if s < 1 else im
            lab = os.path.join(DS, "yolo_v2", "labels", "real_val", os.path.basename(f)[:-4] + ".txt")
            gts = []
            if os.path.exists(lab):
                for line in open(lab):
                    p = line.split()
                    if len(p) == 5:
                        cx, cy, bw, bh = [float(v) for v in p[1:]]
                        gts.append(((cx - bw / 2) * im.shape[1], (cy - bh / 2) * im.shape[0],
                                    (cx + bw / 2) * im.shape[1], (cy + bh / 2) * im.shape[0]))
            d = detect_yolo(im, weights=w, conf=0.30, imgsz=640)
            h1, _ = match_count(d, gts)
            ok += 1 if h1 else 0
        print("真实特写 %d 张: 检出 %d" % (len(real), ok))

        # 3) 合成实时帧（商品占 10%~60% 高、JPEG72）
        for ratio in (0.15, 0.35, 0.60):
            hit = tot = 0
            for k in range(10):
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
                scene = jpeg_roundtrip(bg, 72)
                d = detect_yolo(scene, weights=w, conf=0.30, imgsz=640)
                tot += 1
                if max((iou(x.bbox, box) for x in d), default=0) >= 0.5:
                    hit += 1
            print("合成实时帧 商品高 %2d%%: 命中 %d/%d" % (int(ratio * 100), hit, tot))

        # 4) 空白场景误检（真实超市照片，无目标商品）
        fp = 0
        files = sorted(glob.glob(os.path.join(DS, "bg_real", "*")))
        for f in files:
            im = imread_u(f)
            if im is None:
                continue
            h0, w0 = im.shape[:2]
            s = min(1.0, 1280.0 / max(h0, w0))
            im = cv2.resize(im, (int(w0 * s), int(h0 * s))) if s < 1 else im
            fp += len(detect_yolo(im, weights=w, conf=0.30, imgsz=640))
        print("空白场景 %d 张: 误检合计 %d 个" % (len(files), fp))


if __name__ == "__main__":
    main()
