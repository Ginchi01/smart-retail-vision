# -*- coding: utf-8 -*-
"""用白底泛洪法重算商品蒙版：从图像四边出发，把连通的近白区域判为背景，其余为商品。

原 products2/*_mask.png 是早期阈值法产物，常把整块白底或包装白色部分算进商品，
合成后会在商品周围留下白色方块。这里重算并保留旧的 _mask_old.png。
"""
import os
import sys

import cv2
import numpy as np

ROOT = r"C:\Users\芦靖琪\Desktop\智慧商超"
PDIR = os.path.join(ROOT, "dataset", "products2")
sys.path.insert(0, os.path.join(ROOT, "tools"))
from prepare_demo_dataset import imread_u, imwrite_u  # noqa: E402


def build_mask(img):
    h, w = img.shape[:2]
    mn = img.min(axis=2)
    near_white = (mn >= 228).astype(np.uint8)          # 三通道都很亮
    # 从四边泛洪，只有与边界连通的近白区域才算背景
    ff = near_white.copy()
    mask = np.zeros((h + 2, w + 2), np.uint8)
    seeds = [(x, 0) for x in range(0, w, 4)] + [(x, h - 1) for x in range(0, w, 4)]
    seeds += [(0, y) for y in range(0, h, 4)] + [(w - 1, y) for y in range(0, h, 4)]
    tmp = np.zeros((h, w), np.uint8)
    for x, y in seeds:
        if ff[y, x] == 0 or tmp[y, x]:
            continue
        cv2.floodFill(ff, mask, (x, y), 2, loDiff=(0,), upDiff=(0,))
        tmp[y, x] = 1
    bg = (ff == 2).astype(np.uint8)
    obj = (1 - bg).astype(np.uint8) * 255
    obj = cv2.morphologyEx(obj, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    # 去掉零碎小块，只留主体
    n, lab, stats, _ = cv2.connectedComponentsWithStats(obj, 8)
    if n > 1:
        keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        obj = ((lab == keep) * 255).astype(np.uint8)
    # 填洞：从边界泛洪非主体区域
    holes = obj.copy()
    m2 = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(holes, m2, (0, 0), 255)
    obj = obj | cv2.bitwise_not(holes)
    obj = cv2.erode(obj, np.ones((3, 3), np.uint8))    # 收 1px，去白边
    obj = cv2.GaussianBlur(obj, (3, 3), 0)
    return obj


def main():
    PDIR = os.path.join(ROOT, "dataset", sys.argv[1] if len(sys.argv) > 1 else "products2")
    names = [f[:-4] for f in sorted(os.listdir(PDIR))
             if f.endswith(".png") and not f.endswith("_mask.png") and not f.endswith("_mask_old.png")]
    for s in names:
        ip = os.path.join(PDIR, s + ".png")
        mp = os.path.join(PDIR, s + "_mask.png")
        op = os.path.join(PDIR, s + "_mask_old.png")
        img = imread_u(ip)
        if img is None:
            continue
        if os.path.exists(mp) and not os.path.exists(op):
            os.rename(mp, op)
        imwrite_u(mp, build_mask(img))
        print(s, "ok")


if __name__ == "__main__":
    main()
