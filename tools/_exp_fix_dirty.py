# -*- coding: utf-8 -*-
"""修复脏样本实验：注册图检测失败时，pipeline 会退回整图提特征。改为用
「白底非白区域」自动抠框再提，比较闭集/目录外/真实照片三组指标。
用法：python tools\\_exp_fix_dirty.py
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from core.align import upright_crop  # noqa: E402
from core.imgio import imread_u  # noqa: E402
from core.segment import detect_yolo  # noqa: E402
import _exp_accuracy as X  # noqa: E402
from _exp_accuracy2 import load_extra, skumax  # noqa: E402

SIZE, PW, CW = 384, 0.5, 0.45
REG = os.path.join(ROOT, "dataset", "registration2")
CAT = json.load(open(os.path.join(ROOT, "dataset", "catalog.json"), encoding="utf-8"))


def whitebox_crop(bgr, pad=0.04):
    """白底图：把明显不是白/灰的像素圈出来当商品，再外扩一点。"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s, v = hsv[:, :, 1], hsv[:, :, 2]
    mask = ((s > 40) | (v < 200)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    ys, xs = np.where(mask > 0)
    if len(xs) < 50:
        return bgr
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    w, h = x1 - x0, y1 - y0
    x0, x1 = int(max(0, x0 - w * pad)), int(min(bgr.shape[1], x1 + w * pad))
    y0, y1 = int(max(0, y0 - h * pad)), int(min(bgr.shape[0], y1 + h * pad))
    return np.ascontiguousarray(bgr[y0:y1, x0:x1])


def build(mode):
    """mode='whole' 复刻现状（检测失败用整图）；mode='whitebox' 用白底抠框。"""
    patches, skus = [], []
    for c in CAT:
        d = os.path.join(REG, c["sku_id"])
        for f in sorted(glob.glob(os.path.join(d, "*.jpg")) + glob.glob(os.path.join(d, "*.png"))):
            im = imread_u(f)
            if im is None:
                continue
            dets = detect_yolo(im, weights=X.YOLO, conf=0.30, imgsz=640)
            if dets:
                p = upright_crop(im, dets[0].box)
                if p is None:
                    p = im
            else:
                p = im if mode == "whole" else whitebox_crop(im)
            patches.append(p)
            skus.append(c["sku_id"])
    return patches, skus


def main():
    out = []
    for mode in ("whole", "whitebox"):
        cache = os.path.join(X.CACHE, "libfix_%s_%d.npz" % (mode, SIZE))
        if os.path.exists(cache):
            d = np.load(cache, allow_pickle=True)
            g, st, c = d["g"], d["st"], d["c"]
            skus = list(d["sku"])
        else:
            patches, skus = build(mode)
            g, st, c = X.segs_of(patches, SIZE)
            np.savez(cache, g=g, st=st, c=c, sku=np.array(skus))
        out.append((mode, g, st, c, skus))

    qg, qsm, qc, qgt, _ = X.load_queries(SIZE)
    e = load_extra(SIZE)
    Q = X.combine(qg, qsm, qc, PW, CW)
    U = X.combine(e["ug"], e["ust"], e["uc"], PW, CW)
    R = X.combine(e["rg"], e["rst"], e["rc"], PW, CW)
    H = X.combine(e["hg"], e["hst"], e["hc"], PW, CW)

    for mode, g, st, c, skus in out:
        L = X.combine(g, st, c, PW, CW)
        p, s1, mg, acc = skumax(L, skus, Q)
        ok = sum(1 for pp, gg, a in zip(p, qgt, acc) if a and pp == gg)
        wrong = sum(1 for pp, gg, a in zip(p, qgt, acc) if a and pp != gg)
        _, _, _, uacc = skumax(L, skus, U)
        fp = sum(1 for a in uacc if a)
        rp, _, _, racc = skumax(L, skus, R)
        rok = sum(1 for a, x, gg in zip(racc, rp, e["rsku"]) if a and x == gg)
        rbad = sum(1 for a, x, gg in zip(racc, rp, e["rsku"]) if a and x != gg)
        hp, hs, hm, ha = skumax(L, skus, H)
        print("%-9s 库 %d 条 | 闭集 %3d/%d (%4.1f%%) 串%d | 目录外误放行 %d/%d | 真实 %d/%d 串%d | 华西 %s %.3f/%.3f %s"
              % (mode, len(skus), ok, len(qgt), 100.0 * ok / len(qgt), wrong, fp, len(uacc),
                 rok, len(e["rsku"]), rbad, hp[0], hs[0], hm[0], "放行" if ha[0] else "拒识"))


if __name__ == "__main__":
    main()
