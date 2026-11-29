# -*- coding: utf-8 -*-
"""训练集 v2：真实背景（货架/桌面）+ 商品合成，含“贴脸特写”样本。

相比 v1 的三点改动：
1. 背景换成实拍照片（12 张货架/桌面），并做随机裁切、色偏、暗角、模糊；
2. 增加 25% 的“单商品特写”场景（商品占画面 55%~85% 高），对应手机贴近扫描的用法；
3. 保留部分纯色背景样本，避免过拟合到某几张背景。

产出 dataset/yolo_v2/{images,labels}/{train,val} 与 data_v2.yaml。
"""
import argparse
import json
import os
import random
import sys

import cv2
import numpy as np

ROOT = r"C:\Users\芦靖琪\Desktop\智慧商超"
DS = os.path.join(ROOT, "dataset")
OUT = os.path.join(DS, "yolo_v2")
BG_DIR = os.path.join(DS, "bg_real")
sys.path.insert(0, os.path.join(ROOT, "tools"))
from prepare_demo_dataset import add_noise, imread_u, imwrite_u, jpeg_roundtrip, paste  # noqa: E402

W, H = 1024, 768


def load_products():
    cat = json.load(open(os.path.join(DS, "catalog.json"), encoding="utf-8"))
    prods = []
    for c in cat:
        d = os.path.join(DS, c["dir"])
        ip, mp = os.path.join(d, c["sku_id"] + ".png"), os.path.join(d, c["sku_id"] + "_mask.png")
        if not (os.path.exists(ip) and os.path.exists(mp)):
            continue                                  # 实拍 SKU 没有白底素材图，走 real 图集
        img = imread_u(ip)
        msk = imread_u(mp, cv2.IMREAD_GRAYSCALE)
        if img is None or msk is None or msk.max() == 0 or min(img.shape[:2]) < 120:
            continue
        prods.append({"sku_id": c["sku_id"], "img": img, "mask": msk})
    print("[products] %d" % len(prods))
    return prods


def load_backgrounds():
    bgs = []
    for fn in sorted(os.listdir(BG_DIR)):
        if not fn.lower().endswith((".jpg", ".png", ".jpeg")):
            continue
        im = imread_u(os.path.join(BG_DIR, fn))
        if im is None:
            continue
        bgs.append(cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA))
    print("[backgrounds] %d" % len(bgs))
    return bgs


def pick_bg(bgs, rng):
    """随机裁切 + 色偏 + 明暗 + 轻微模糊。返回 (图, 是否货架背景)。"""
    half = len(bgs) // 2
    if rng.random() < 0.28:
        idx, shelf = rng.randrange(half), True          # 前三成用货架，做背景干扰
    else:
        idx, shelf = rng.randrange(half, len(bgs)), False
    src = bgs[idx]
    sh, sw = src.shape[:2]
    scale = rng.uniform(0.9, 1.35)                   # 先缩放，制造不同“距离感”
    nw, nh = max(W, int(sw * scale)), max(H, int(sh * scale))
    big = cv2.resize(src, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x0 = rng.randint(0, max(0, nw - W))
    y0 = rng.randint(0, max(0, nh - H))
    bg = big[y0:y0 + H, x0:x0 + W].copy().astype(np.float32)

    if rng.random() < 0.7:                           # 色温/色偏
        cast = np.array([rng.uniform(0.92, 1.08) for _ in range(3)], np.float32)
        bg = bg.astype(np.float32) * cast
    if rng.random() < 0.6:                           # 整体明暗
        bg *= rng.uniform(0.72, 1.18)
    if rng.random() < 0.35:                          # 虚焦
        bg = cv2.GaussianBlur(bg, (0, 0), rng.uniform(0.6, 2.2))
    if rng.random() < 0.3:                           # 暗角
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
        bg *= (1.0 - 0.22 * np.clip(r - 0.45, 0, 1))[..., None]
    return np.clip(bg, 0, 255).astype(np.uint8), shelf


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1e-6, ua)


def gen_scene(prods, bgs, rng, closeup):
    bg, shelf = pick_bg(bgs, rng)
    if closeup and shelf:                            # 特写只贴在桌面背景上
        bg, shelf = pick_bg(bgs[len(bgs) // 2:], rng)
        shelf = False
    scene = bg.copy()
    boxes = []
    if closeup:
        p = rng.choice(prods)
        th = int(rng.uniform(0.55, 0.86) * H)
        for _ in range(30):
            cx = int(rng.uniform(W * 0.18, W * 0.82))
            cy = int(rng.uniform(H * 0.30, H * 0.72))
            ang = rng.uniform(-12, 12)
            box = paste(scene, p["img"], p["mask"], (cx, cy), ang, th, shadow=True)
            if box:
                boxes.append(box)
                break
    else:
        n = rng.choices([0, 1, 2, 3, 4, 5, 6], weights=[2, 8, 16, 22, 22, 18, 12])[0]
        y_lo, y_hi = (0.50, 0.95) if shelf else (0.10, 0.95)   # 货架背景只往前景/台面放
        for _ in range(n):
            p = rng.choice(prods)
            th = int(rng.uniform(0.13, 0.30) * H)
            max_iou = 0.35 if rng.random() < 0.3 else 0.08
            for _try in range(40):
                cx = int(rng.uniform(th * 0.3, W - th * 0.3))
                cy = int(rng.uniform(max(th * 0.3, y_lo * H), min(H - th * 0.3, y_hi * H)))
                ang = rng.uniform(-25, 25)
                probe = paste(scene.copy(), p["img"], p["mask"], (cx, cy), ang, th, shadow=False)
                if probe is None:
                    continue
                if all(iou(probe, b) <= max_iou for b in boxes):
                    box = paste(scene, p["img"], p["mask"], (cx, cy), ang, th, shadow=True)
                    if box:
                        boxes.append(box)
                    break
    return scene, boxes


def write_pair(split, idx, scene, boxes):
    idir = os.path.join(OUT, "images", split)
    ldir = os.path.join(OUT, "labels", split)
    os.makedirs(idir, exist_ok=True)
    os.makedirs(ldir, exist_ok=True)
    name = "%s_%05d.jpg" % (split, idx)
    buf = cv2.imencode(".jpg", scene, [cv2.IMWRITE_JPEG_QUALITY, 92])[1]
    buf.tofile(os.path.join(idir, name))
    with open(os.path.join(ldir, name[:-4] + ".txt"), "w") as f:
        for x0, y0, x1, y1 in boxes:
            f.write("0 %.6f %.6f %.6f %.6f\n" % (
                (x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=1500)
    ap.add_argument("--val", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261127)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    prods = load_products()
    bgs = load_backgrounds()

    total = args.train + args.val
    for i in range(total):
        split = "train" if i < args.train else "val"
        idx = i if split == "train" else i - args.train
        closeup = rng.random() < 0.28
        scene, boxes = gen_scene(prods, bgs, rng, closeup)
        if not boxes and rng.random() < 0.6:
            scene, boxes = gen_scene(prods, bgs, rng, False)
        scene = add_noise(scene, rng.uniform(1.2, 3.2))
        if rng.random() < 0.25:                      # 手抖/对焦不准
            scene = cv2.GaussianBlur(scene, (0, 0), rng.uniform(0.8, 1.8))
        scene = jpeg_roundtrip(scene, rng.randint(82, 94))
        write_pair(split, idx, scene, boxes)
        if (i + 1) % 200 == 0:
            print("  生成 %d/%d" % (i + 1, total))

    yaml = os.path.join(OUT, "data_v2.yaml")
    with open(yaml, "w", encoding="utf-8") as f:
        f.write("path: %s\ntrain: images/train\nval: images/val\nnames:\n  0: product\n"
                % OUT.replace("\\", "/"))
    print("done ->", OUT)


if __name__ == "__main__":
    main()
