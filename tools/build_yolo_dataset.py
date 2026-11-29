"""合成多商品场景 + 自动标注，产出 YOLO 检测训练集。

思路：把抠好的商品按随机角度/尺度贴到程序生成的台面背景上，粘贴位置和剪影是已知的，
因此检测框是像素级精确标注，不需要人工标框。刻意生成一部分「紧贴/轻微遮挡」的样本，
让模型学会把挨在一起的商品拆成多个框——这正是经典分割做不到的地方。

用法：python tools/build_yolo_dataset.py [--train 1100] [--val 150] [--test 120]
"""
import argparse
import json
import os
import random

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS = os.path.join(ROOT, "dataset")
OUT = os.path.join(DS, "yolo")
import sys
sys.path.insert(0, os.path.join(ROOT, "tools"))
from prepare_demo_dataset import add_noise, imread_u, imwrite_u, jpeg_roundtrip, paste  # noqa: E402

W, H = 1024, 768


def load_products():
    with open(os.path.join(DS, "catalog.json"), encoding="utf-8") as f:
        cat = json.load(f)
    prods = []
    for c in cat:
        d = os.path.join(DS, c["dir"])
        img = imread_u(os.path.join(d, c["sku_id"] + ".png"))
        msk = imread_u(os.path.join(d, c["sku_id"] + "_mask.png"), cv2.IMREAD_GRAYSCALE)
        if img is None or msk is None or msk.max() == 0:
            continue
        if min(img.shape[:2]) < 120:            # 太小的素材放大后会糊
            continue
        prods.append({"sku_id": c["sku_id"], "name": c["name"],
                      "price": c["price"], "pack": c["pack"], "img": img, "mask": msk})
    print("[catalog] %d 个可用商品" % len(prods))
    return prods


def rand_background(h, w, rng):
    tone = rng.choice(["white", "gray", "beige", "blue", "warm"])
    base = {"white": (249, 249, 251), "gray": (226, 227, 229), "beige": (233, 227, 214),
            "blue": (223, 229, 237), "warm": (239, 231, 223)}[tone]
    gy = np.linspace(-1, 1, h)[:, None] * rng.uniform(3, 9)
    gx = np.linspace(-1, 1, w)[None, :] * rng.uniform(3, 11)
    img = np.zeros((h, w, 3), np.float32)
    for c in range(3):
        img[:, :, c] = base[c] + gy + gx
    small = np.random.normal(0, rng.uniform(1.5, 3.5), (max(4, h // 20), max(4, w // 20))).astype(np.float32)
    up = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    for c in range(3):
        img[:, :, c] += up * rng.uniform(0.85, 1.1)
    if rng.random() < 0.35:                     # 轻微暗角，模拟台面打光不均
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
        v = 1.0 - 0.10 * np.clip(r - 0.6, 0, 1)[..., None]
        img *= v
    return np.clip(img, 0, 255).astype(np.uint8)


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1e-6, ua)


def gen_scene(prods, rng, max_iou):
    scene = rand_background(H, W, rng)
    n = rng.choices([0, 1, 2, 3, 4, 5, 6, 7], weights=[3, 6, 14, 20, 22, 18, 12, 5])[0]
    items, boxes = [], []
    for _ in range(n):
        p = rng.choice(prods)
        th = int(rng.uniform(0.10, 0.30) * H)
        for _try in range(45):
            cx = int(rng.uniform(th * 0.35, W - th * 0.35))
            cy = int(rng.uniform(th * 0.35, H - th * 0.30))
            ang = rng.uniform(-28, 28)
            probe = paste(scene.copy(), p["img"], p["mask"], (cx, cy), ang, th, shadow=False)
            if probe is None:
                continue
            if all(iou(probe, b) <= max_iou for b in boxes):
                box = paste(scene, p["img"], p["mask"], (cx, cy), ang, th, shadow=True)
                if box:
                    boxes.append(box)
                    items.append({"sku_id": p["sku_id"], "bbox": box})
                break
    return scene, items


def write_yolo(split, idx, scene, items):
    root = os.path.join(OUT)
    name = "%s_%05d.jpg" % (split, idx)
    img_dir = os.path.join(root, "images", split)
    lb_dir = os.path.join(root, "labels", split)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lb_dir, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", scene, [cv2.IMWRITE_JPEG_QUALITY, 92])
    buf.tofile(os.path.join(img_dir, name))
    with open(os.path.join(lb_dir, name.replace(".jpg", ".txt")), "w") as f:
        for it in items:
            x0, y0, x1, y1 = it["bbox"]
            cx, cy = (x0 + x1) / 2 / W, (y0 + y1) / 2 / H
            bw, bh = (x1 - x0) / W, (y1 - y0) / H
            f.write("0 %.6f %.6f %.6f %.6f\n" % (cx, cy, bw, bh))
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=1100)
    ap.add_argument("--val", type=int, default=150)
    ap.add_argument("--test", type=int, default=120)
    ap.add_argument("--seed", type=int, default=20261126)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    prods = load_products()
    if not prods:
        raise SystemExit("商品库为空，先跑 tools/build_catalog.py")

    meta = {}
    total = args.train + args.val + args.test
    for i in range(total):
        split = "train" if i < args.train else ("val" if i < args.train + args.val else "test")
        idx = i if split == "train" else (i - args.train if split == "val" else i - args.train - args.val)
        max_iou = 0.30 if rng.random() < 0.3 else 0.10    # 30% 的样本故意让商品挨得很近
        scene, items = gen_scene(prods, rng, max_iou)
        if len(items) == 0 and rng.random() < 0.85:      # 空场景只留少量做背景负样本
            scene, items = gen_scene(prods, rng, max_iou)
        scene = jpeg_roundtrip(add_noise(scene, rng.uniform(1.0, 3.0)), rng.randint(80, 92))
        name = write_yolo(split, idx, scene, items)
        meta[name] = items
        if (i + 1) % 100 == 0:
            print("  生成 %d/%d" % (i + 1, total))

    with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)

    yaml = os.path.join(OUT, "data.yaml")
    with open(yaml, "w", encoding="utf-8") as f:
        f.write("path: %s\ntrain: images/train\nval: images/val\n"
                "names:\n  0: product\n" % OUT.replace("\\", "/"))
    print("数据集 -> %s（train=%d val=%d test=%d）" % (OUT, args.train, args.val, args.test))


if __name__ == "__main__":
    main()
