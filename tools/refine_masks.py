"""重算商品剪影：去掉白底光晕/多主体残留，并填实白瓶身内部。

比 Otsu 更稳的做法：以四周边框估计背景色，用「与背景色的最大通道差」做固定阈值分割，
再只保留主连通域（+ 面积接近主域且不贴边的同批次主体），最后从边界泛洪找内部空洞并填实
——白色瓶身被轮廓圈住时会被一起填上，不再出现"只剩标签"或"整块白框"。

用法：python tools/refine_masks.py
"""
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from prepare_demo_dataset import imread_u, imwrite_u  # noqa: E402


def clean_mask(bgr):
    h, w = bgr.shape[:2]
    b8 = np.concatenate([bgr[:8].reshape(-1, 3), bgr[-8:].reshape(-1, 3),
                         bgr[:, :8].reshape(-1, 3), bgr[:, -8:].reshape(-1, 3)])
    bg = np.median(b8, axis=0)
    noise = float(np.std(b8 - bg)) + 1.0

    diff = np.abs(bgr.astype(np.int16) - bg[None, None, :]).max(axis=2).astype(np.float32)
    thr = max(14.0, 3.2 * noise)
    m = (diff > thr).astype(np.uint8) * 255

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = (hsv[:, :, 1] > 50).astype(np.uint8) * 255          # 彩色印刷区（浅色背景上的品牌色）
    edges = cv2.dilate(cv2.Canny(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 40, 120),
                       np.ones((3, 3), np.uint8), iterations=1)
    m = cv2.bitwise_or(cv2.bitwise_or(m, sat), edges)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    # 只保留主连通域（贴边的、面积远小于主域的一律丢掉：广告字/价签/对照图残留）
    num, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if num <= 1:
        return np.zeros((h, w), np.uint8)
    areas = [(stats[i, cv2.CC_STAT_AREA], i) for i in range(1, num)]
    big_area, big = max(areas)
    keep = np.zeros_like(m)
    for a, i in areas:
        x, y, bw, bh = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], \
            stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        touches = x <= 0 or y <= 0 or x + bw >= w or y + bh >= h
        if i == big or (a > 0.35 * big_area and not touches):
            keep[lab == i] = 255

    if big_area < 0.02 * h * w:                     # 目标太小，视为失败
        return np.zeros((h, w), np.uint8)

    # 填内部空洞（白色瓶身/浅色盒体）
    inv = (keep == 0).astype(np.uint8)
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(inv, 8)
    obj_area = float((keep > 0).sum())
    for i in range(1, n2):
        x, y, bw, bh = st2[i, cv2.CC_STAT_LEFT], st2[i, cv2.CC_STAT_TOP], \
            st2[i, cv2.CC_STAT_WIDTH], st2[i, cv2.CC_STAT_HEIGHT]
        if x == 0 or y == 0 or x + bw >= w or y + bh >= h:
            continue                                 # 与外界连通 -> 是背景，不填
        if st2[i, cv2.CC_STAT_AREA] < 0.6 * obj_area:
            keep[lab2 == i] = 255

    # 去掉薄薄的轮廓外扩（1px 收缩），避免白边
    keep = cv2.erode(keep, np.ones((3, 3), np.uint8), iterations=1)
    return keep


def main():
    cat = json.load(open(os.path.join(ROOT, "dataset", "catalog.json"), encoding="utf-8"))
    ok, bad = 0, []
    for c in cat:
        d = os.path.join(ROOT, "dataset", c["dir"])
        ip = os.path.join(d, c["sku_id"] + ".png")
        bgr = imread_u(ip)
        if bgr is None:
            bad.append(c["sku_id"])
            continue
        mask = clean_mask(bgr)
        if (mask > 0).sum() < 0.03 * mask.size:
            bad.append(c["sku_id"])
            continue
        ys, xs = np.where(mask > 0)
        pad = 3
        y0, x0 = max(0, ys.min() - pad), max(0, xs.min() - pad)
        y1, x1 = min(bgr.shape[0], ys.max() + 1 + pad), min(bgr.shape[1], xs.max() + 1 + pad)
        imwrite_u(ip, bgr[y0:y1, x0:x1])
        imwrite_u(os.path.join(d, c["sku_id"] + "_mask.png"), mask[y0:y1, x0:x1])
        print("%s 剪影 %.2f%% 尺寸 %dx%d" % (c["sku_id"], 100 * (mask > 0).mean(),
              x1 - x0, y1 - y0))
        ok += 1
    print("成功 %d / %d，失败 %s" % (ok, len(cat), bad))


if __name__ == "__main__":
    main()
