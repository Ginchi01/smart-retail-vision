# -*- coding: utf-8 -*-
"""精度实验（第二段）：把「闭集准确率 / 目录外误放行 / 真实照片」放在一起看。

复用 _exp_accuracy.py 的分段缓存，比较不同 (输入边长, 网格权重, 颜色权重) 组合。
用法：python tools\\_exp_accuracy2.py
"""
import glob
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

REAL_PREFIX = {"143146": "SKU027", "143149": "SKU028", "143152": "SKU029", "143156": "SKU030"}
UNK = os.path.join(ROOT, "dataset", "_unknown")
HUAXI = os.path.join(UNK, "real_huaxi.png")


def patches_of(paths):
    out, used = [], []
    for f in paths:
        im = imread_u(f)
        if im is None:
            continue
        h, w = im.shape[:2]
        s = min(1.0, 1280.0 / max(h, w))
        if s < 1:
            im = np.ascontiguousarray(cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA))
        dets = detect_yolo(im, weights=X.YOLO, conf=0.30, imgsz=640)
        if not dets:
            continue
        p = upright_crop(im, dets[0].box)
        if p is not None:
            out.append(p)
            used.append(f)
    return out, used


def load_extra(size):
    f = os.path.join(X.CACHE, "extra_%d.npz" % size)
    if os.path.exists(f):
        d = np.load(f, allow_pickle=True)
        r = {k: d[k] for k in ("ug", "ust", "uc", "rg", "rst", "rc", "hg", "hst", "hc")}
        r["rsku"] = list(d["rsku"])
        return r
    unk_files = sorted(glob.glob(os.path.join(UNK, "u*.jpg")))
    real_files = []
    for p in sorted(glob.glob(os.path.join(ROOT, "dataset", "yolo_v2", "images", "real_*", "*.jpg"))):
        if os.path.basename(p).split("_")[2] in REAL_PREFIX:
            real_files.append(p)
    up, _ = patches_of(unk_files)
    rp, used = patches_of(real_files)
    hp, _ = patches_of([HUAXI])
    ug, ust, uc = X.segs_of(up, size)
    rg, rst, rc = X.segs_of(rp, size)
    hg, hst, hc = X.segs_of(hp, size)
    rsku = [REAL_PREFIX[os.path.basename(f).split("_")[2]] for f in used]
    np.savez(f, ug=ug, ust=ust, uc=uc, rg=rg, rst=rst, rc=rc, rsku=np.array(rsku),
             hg=hg, hst=hst, hc=hc)
    return {"ug": ug, "ust": ust, "uc": uc, "rg": rg, "rst": rst, "rc": rc,
            "hg": hg, "hst": hst, "hc": hc, "rsku": rsku}


def skumax(L, lsku, Q, thr=0.62, margin=0.03):
    sim = Q @ L.T
    skus = np.array(lsku)
    names = sorted(set(lsku))
    M = np.stack([sim[:, skus == s].max(axis=1) for s in names], axis=1)
    order = np.argsort(-M, axis=1)
    s1 = M[np.arange(len(M)), order[:, 0]]
    s2 = M[np.arange(len(M)), order[:, 1]]
    pred = [names[i] for i in order[:, 0]]
    acc = [(s1[i] >= thr and (s1[i] - s2[i]) >= margin) for i in range(len(s1))]
    return pred, s1, s1 - s2, acc


def main():
    for size in (384, 448, 512):
        if not os.path.exists(os.path.join(X.CACHE, "lib_%d.npz" % size)):
            print("跳过 %d（还没算特征）" % size)
            continue
        lg, lsm, lc, lsku = X.load_library(size)
        qg, qsm, qc, qgt, _ = X.load_queries(size)
        e = load_extra(size)
        print("\n==== 输入边长 %d（库 %d 条 / 闭集 %d 件 / 目录外 %d 张 / 真实照片 %d 张）"
              % (size, len(lsku), len(qgt), len(e["ug"]), len(e["rg"])))
        print("  %-18s %-18s %-14s %s" % ("patch/color", "闭集准确率", "目录外误放行", "真实照片"))
        for pw, cw in ((0.5, 0.45), (0.3, 0.20), (0.3, 0.35), (0.2, 0.20), (0.5, 0.20)):
            L = X.combine(lg, lsm, lc, pw, cw)
            Q = X.combine(qg, qsm, qc, pw, cw)
            pred, s1, mg, acc = skumax(L, lsku, Q)
            ok = sum(1 for p, g, a in zip(pred, qgt, acc) if a and p == g)
            wrong = sum(1 for p, g, a in zip(pred, qgt, acc) if a and p != g)
            U = X.combine(e["ug"], e["ust"], e["uc"], pw, cw)
            _, us1, umg, uacc = skumax(L, lsku, U)
            fp = sum(1 for a in uacc if a)
            R = X.combine(e["rg"], e["rst"], e["rc"], pw, cw)
            rp, rs1, rmg, racc = skumax(L, lsku, R)
            rok = sum(1 for p, g, a in zip(rp, e["rsku"], racc) if a and p == g)
            rwrong = sum(1 for p, g, a in zip(rp, e["rsku"], racc) if a and p != g)
            print("  patch %.1f color %.2f  %3d/%-3d (%4.1f%%) 串%2d   %d/%-2d           %2d/%-2d 串%2d"
                  % (pw, cw, ok, len(qgt), 100.0 * ok / len(qgt), wrong, fp, len(uacc),
                     rok, len(e["rsku"]), rwrong))
        for pw, cw in ((0.5, 0.45), (0.3, 0.20)):
            L = X.combine(lg, lsm, lc, pw, cw)
            Q = X.combine(e["hg"], e["hst"], e["hc"], pw, cw)
            p, s1, mg, acc = skumax(L, lsku, Q)
            print("  华西实拍 patch %.1f color %.2f : %s 分%.3f 差%.3f %s"
                  % (pw, cw, p[0], s1[0], mg[0], "放行" if acc[0] else "拒识"))


if __name__ == "__main__":
    main()

