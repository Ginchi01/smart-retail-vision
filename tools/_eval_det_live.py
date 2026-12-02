# -*- coding: utf-8 -*-
"""造一批“实时摄像头”形态的测试帧（1280x720、商品占画面 8%~60% 高、桌面实景背景、
运动模糊、JPEG72），量检测器召回率与框贴合度；同时量 8 张真实留出照片。

用法：python tools\\_eval_det_live.py [权重路径]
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

W, H = 1280, 720
WEIGHTS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "app", "models", "yolo_product.pt")


def load_products():
    cat = json.load(open(os.path.join(DS, "catalog.json"), encoding="utf-8"))
    out = []
    for c in cat:
        d = os.path.join(DS, c["dir"])
        ip, mp = os.path.join(d, c["sku_id"] + ".png"), os.path.join(d, c["sku_id"] + "_mask.png")
        if not (os.path.exists(ip) and os.path.exists(mp)):
            continue
        img, msk = imread_u(ip), imread_u(mp, cv2.IMREAD_GRAYSCALE)
        if img is None or msk is None or msk.max() == 0:
            continue
        out.append((c["sku_id"], img, msk))
    return out


def load_bgs():
    bgs = []
    for fn in sorted(glob.glob(os.path.join(DS, "bg_real", "*"))):
        im = imread_u(fn)
        if im is not None and im.shape[0] > 300:
            bgs.append(im)
    return bgs


def iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1e-6, ua)


def make_scene(prods, bgs, rng, h_ratio, blur=False):
    bg = rng.choice(bgs).copy()
    sh, sw = bg.shape[:2]
    sc = max(W / sw, H / sh) * rng.uniform(1.0, 1.35)
    bg = cv2.resize(bg, (int(sw * sc), int(sh * sc)))
    x0 = rng.randint(0, bg.shape[1] - W)
    y0 = rng.randint(0, bg.shape[0] - H)
    scene = bg[y0:y0 + H, x0:x0 + W]
    p = rng.choice(prods)
    th = int(h_ratio * H)
    box = None
    for _ in range(20):
        cx, cy = rng.randint(int(W * 0.25), int(W * 0.75)), rng.randint(int(H * 0.35), int(H * 0.75))
        ang = rng.uniform(-15, 15)
        box = paste(scene, p[1], p[2], (cx, cy), ang, th, shadow=True)
        if box:
            break
    if blur:
        scene = cv2.GaussianBlur(scene, (0, 0), rng.uniform(0.8, 1.6))
    scene = jpeg_roundtrip(scene, 72)
    return scene, box


def main():
    print("权重:", WEIGHTS)
    prods, bgs = load_products(), load_bgs()
    print("商品 %d 个 / 背景 %d 张" % (len(prods), len(bgs)))
    rng = random.Random(7)

    for name, imgsz in (("640", 640), ("960", 960)):
        for ratio in (0.10, 0.20, 0.35, 0.60):
            hit = tot = 0
            ious = []
            for k in range(10):
                scene, gt = make_scene(prods, bgs, rng, ratio, blur=(k % 3 == 0))
                if not gt:
                    continue
                dets = detect_yolo(scene, weights=WEIGHTS, conf=0.30, imgsz=imgsz)
                tot += 1
                best = max((iou(d.bbox, gt) for d in dets), default=0)
                if best >= 0.5:
                    hit += 1
                    ious.append(best)
            print("合成实时帧 imgsz=%s 商品高占比 %3d%%: 命中 %d/%d  平均IoU %.2f" % (
                name, int(ratio * 100), hit, tot, np.mean(ious) if ious else 0))

    # 真实留出照片
    real = sorted(glob.glob(os.path.join(DS, "yolo_v2", "images", "real_val", "*.jpg")))
    hit = 0
    for f in real:
        img = imread_u(f)
        h, w = img.shape[:2]
        s = min(1.0, 1280.0 / max(h, w))
        img = cv2.resize(img, (int(w * s), int(h * s))) if s < 1 else img
        dets = detect_yolo(img, weights=WEIGHTS, conf=0.30, imgsz=640)
        lab = os.path.join(DS, "yolo_v2", "labels", "real_val",
                           os.path.basename(f)[:-4] + ".txt")
        gts = []
        if os.path.exists(lab):
            for line in open(lab):
                p = line.split()
                if len(p) == 5:
                    cx, cy, bw, bh = [float(v) for v in p[1:]]
                    gts.append(((cx - bw / 2) * img.shape[1], (cy - bh / 2) * img.shape[0],
                                (cx + bw / 2) * img.shape[1], (cy + bh / 2) * img.shape[0]))
        best = max((iou(d.bbox, g) for d in dets for g in gts), default=0)
        hit += 1 if best >= 0.5 else 0
    print("真实留出照片(8张, 单商品特写): 命中 %d/%d" % (hit, len(real)))


if __name__ == "__main__":
    main()
