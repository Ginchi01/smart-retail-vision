# -*- coding: utf-8 -*-
"""域适应实验：把真实场景裁图补进特征库，看闭集/目录外/真实照片三组指标怎么变。

只在实验缓存上做，不碰生产库。
用法：python tools\\_exp_realsamples.py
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
from _exp_accuracy2 import load_extra, skumax, REAL_PREFIX, HUAXI  # noqa: E402

DESK = os.path.join(ROOT, "dataset", "desk_real")
DESK_GT = [(392, 300, 494, 560, "SKU028"), (505, 425, 668, 568, "SKU002")]
SIZE, PW, CW = 384, 0.5, 0.45


def desk_patches():
    out = []
    for f in sorted(glob.glob(os.path.join(DESK, "desk_*.jpg"))):
        im = imread_u(f)
        if im is None:
            continue
        for x0, y0, x1, y1, sku in DESK_GT:
            p = upright_crop(im, np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32))
            if p is not None:
                out.append((p, sku, os.path.basename(f)))
    return out


def real_patches():
    out = []
    for p in sorted(glob.glob(os.path.join(ROOT, "dataset", "yolo_v2", "images", "real_*", "*.jpg"))):
        base = os.path.basename(p)
        key = base.split("_")[2]
        if key not in REAL_PREFIX:
            continue
        im = imread_u(p)
        if im is None:
            continue
        h, w = im.shape[:2]
        s = min(1.0, 1280.0 / max(h, w))
        if s < 1:
            im = np.ascontiguousarray(cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA))
        dets = detect_yolo(im, weights=X.YOLO, conf=0.30, imgsz=640)
        if not dets:
            continue
        c = upright_crop(im, dets[0].box)
        if c is not None:
            out.append((c, REAL_PREFIX[key], base))
    return out


def segs3(patches):
    return X.segs_of(patches, SIZE)


def main():
    lg, lsm, lc, lsku = X.load_library(SIZE)
    qg, qsm, qc, qgt, _ = X.load_queries(SIZE)
    e = load_extra(SIZE)

    L0 = X.combine(lg, lsm, lc, PW, CW)
    Q = X.combine(qg, qsm, qc, PW, CW)

    desk = desk_patches()
    real = real_patches()
    print("桌面裁图 %d 张（华西/泡面），真实特写 %d 张" % (len(desk), len(real)))

    def report(tag, L, lsku2, extra_sets):
        p, s1, mg, acc = skumax(L, lsku2, Q)
        ok = sum(1 for pp, g, a in zip(p, qgt, acc) if a and pp == g)
        wrong = sum(1 for pp, g, a in zip(p, qgt, acc) if a and pp != g)
        U = X.combine(e["ug"], e["ust"], e["uc"], PW, CW)
        _, _, _, uacc = skumax(L, lsku2, U)
        fp = sum(1 for a in uacc if a)
        line = "%-28s 闭集 %3d/%d (%4.1f%%) 串%d  目录外误放行 %d/%d" % (
            tag, ok, len(qgt), 100.0 * ok / len(qgt), wrong, fp, len(uacc))
        for name, seg, gt_list in extra_sets:
            SS = X.combine(*seg, PW, CW)
            pp, ss, mm, aa = skumax(L, lsku2, SS)
            good = sum(1 for a, x, g in zip(aa, pp, gt_list) if a and x == g)
            bad = sum(1 for a, x, g in zip(aa, pp, gt_list) if a and x != g)
            line += "  | %s %d/%d 串%d" % (name, good, len(gt_list), bad)
        print(line)

    # 对照组
    report("现状（无真实样本）", L0, lsku, [])

    # 只加桌面两件（每件 3 张）
    for n in (2, 3, 5):
        add = [d for d in desk]
        sel = []
        for sku in ("SKU028", "SKU002"):
            sel += [d for d in add if d[1] == sku][:n]
        g, st, c = segs3([d[0] for d in sel])
        L = np.concatenate([L0, X.combine(g, st, c, PW, CW)])
        sk = lsku + [d[1] for d in sel]
        report("+桌面各 %d 张" % n, L, sk, [])

    # 桌面 + 真实特写（按 SKU 补 4 张）
    sel = []
    for sku in ("SKU027", "SKU028", "SKU029", "SKU030"):
        sel += [d for d in real if d[1] == sku][:4]
    dsel = [d for d in desk if d[1] == "SKU002"][:3] + [d for d in desk if d[1] == "SKU028"][:3]
    g, st, c = segs3([d[0] for d in sel + dsel])
    L = np.concatenate([L0, X.combine(g, st, c, PW, CW)])
    sk = lsku + [d[1] for d in sel + dsel]
    # 真实照片留一：只评没进库的那些
    used = set(d[2] for d in sel)
    rest = [(d[0], d[1], d[2]) for d in real if d[2] not in used]
    rg, rst, rc = segs3([d[0] for d in rest])
    report("+桌面6+特写16", L, sk, [("留出特写", (rg, rst, rc), [d[1] for d in rest])])

    # 华西实拍
    for tag, L, sk in (("现状", L0, lsku),):
        H = X.combine(e["hg"], e["hst"], e["hc"], PW, CW)
        p, s1, mg, acc = skumax(L, sk, H)
        print("华西实拍 %s: %s 分%.3f 差%.3f %s" % (tag, p[0], s1[0], mg[0], "放行" if acc[0] else "拒识"))


if __name__ == "__main__":
    main()
