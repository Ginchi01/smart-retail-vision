# -*- coding: utf-8 -*-
"""预处理实验：光照/白点归一化能不能把「现场暗黄照片」拉到「棚拍白底」的同一域。

变体：
  base        原样
  white       白点归一：把亮度 95 分位映射到 235（棚拍图几乎不变，暗图被提亮）
  grayworld   灰度世界白平衡：按通道均值归一到同一均值（消 LED 偏黄）
  wg          两者串起来
评价：闭集 462 / 目录外 11 / 真实照片 32
用法：python tools\\_exp_preproc.py [base,white,grayworld,wg]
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

import _exp_accuracy as X  # noqa: E402
from _exp_accuracy2 import load_extra, skumax, patches_of, REAL_PREFIX  # noqa: E402

SIZE, PW, CW = 384, 0.5, 0.45


def white(p):
    v = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)[:, :, 2]
    hi = float(np.percentile(v, 95))
    if hi < 10:
        return p
    k = 235.0 / hi
    out = np.clip(p.astype(np.float32) * k, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(out)


def grayworld(p):
    b, g, r = [p[:, :, i].astype(np.float32) for i in range(3)]
    m = (b.mean() + g.mean() + r.mean()) / 3.0
    if min(b.mean(), g.mean(), r.mean()) < 5:
        return p
    out = np.stack([np.clip(c * (m / max(1.0, c.mean())), 0, 255) for c in (b, g, r)], axis=2)
    return np.ascontiguousarray(out.astype(np.uint8))


def apply(p, mode):
    if mode == "base":
        return p
    if mode == "white":
        return white(p)
    if mode == "grayworld":
        return grayworld(p)
    if mode == "wg":
        return white(grayworld(p))
    raise ValueError(mode)


def load_lib_patches():
    cat = json.load(open(os.path.join(ROOT, "dataset", "catalog.json"), encoding="utf-8"))
    from core.align import upright_crop
    from core.imgio import imread_u
    from core.segment import detect_yolo
    out, sku = [], []
    for c in cat:
        d = os.path.join(ROOT, "dataset", "registration2", c["sku_id"])
        for f in sorted(glob.glob(os.path.join(d, "*.jpg")) + glob.glob(os.path.join(d, "*.png"))):
            im = imread_u(f)
            if im is None:
                continue
            dets = detect_yolo(im, weights=X.YOLO, conf=0.30, imgsz=640)
            p = upright_crop(im, dets[0].box) if dets else None
            out.append(p if p is not None else im)
            sku.append(c["sku_id"])
    return out, sku


def query_patches():
    from core.align import upright_crop
    from core.imgio import imread_u
    from core.segment import _iou
    meta = json.load(open(os.path.join(ROOT, "dataset", "yolo", "meta.json"), encoding="utf-8"))
    boxes = np.load(os.path.join(X.CACHE, "boxes.npz"), allow_pickle=True)["d"].item()
    out = []
    for name, items in meta.items():
        path = os.path.join(ROOT, "dataset", "yolo", "images", "test", name)
        if not os.path.exists(path):
            continue
        img = imread_u(path)
        for it in items:
            best, bi = None, 0.0
            for b in boxes.get(name, []):
                v = _iou(it["bbox"], b)
                if v > bi:
                    best, bi = b, v
            if best is None or bi < 0.35:
                continue
            p = upright_crop(img, np.array([[best[0], best[1]], [best[2], best[1]],
                                            [best[2], best[3]], [best[0], best[3]]], np.float32))
            if p is not None:
                out.append(p)
    return out


def main():
    modes = sys.argv[1:] or ["base", "white", "grayworld", "wg"]
    qgt = np.load(os.path.join(X.CACHE, "q_%d.npz" % SIZE), allow_pickle=True)["gt"]
    lp, lsku = load_lib_patches()
    qp = query_patches()
    unk_files = sorted(glob.glob(os.path.join(ROOT, "dataset", "_unknown", "u*.jpg")))
    real_files = [p for p in sorted(glob.glob(os.path.join(ROOT, "dataset", "yolo_v2", "images", "real_*", "*.jpg")))
                  if os.path.basename(p).split("_")[2] in REAL_PREFIX]
    up, _ = patches_of(unk_files)
    rp, rused = patches_of(real_files)
    rsku = [REAL_PREFIX[os.path.basename(f).split("_")[2]] for f in rused]
    hp, _ = patches_of([os.path.join(ROOT, "dataset", "_unknown", "real_huaxi.png")])

    for mode in modes:
        cache = os.path.join(X.CACHE, "pp_%s_%d.npz" % (mode, SIZE))
        if os.path.exists(cache):
            d = np.load(cache, allow_pickle=True)
            seg = {k: d[k] for k in d.files}
        else:
            lg, lst, lc = X.segs_of([apply(p, mode) for p in lp], SIZE)
            qg, qst, qc = X.segs_of([apply(p, mode) for p in qp], SIZE)
            ug, ust, uc = X.segs_of([apply(p, mode) for p in up], SIZE)
            rg, rst, rc = X.segs_of([apply(p, mode) for p in rp], SIZE)
            hg, hst, hc = X.segs_of([apply(p, mode) for p in hp], SIZE)
            seg = dict(lg=lg, lst=lst, lc=lc, qg=qg, qst=qst, qc=qc,
                       ug=ug, ust=ust, uc=uc, rg=rg, rst=rst, rc=rc, hg=hg, hst=hst, hc=hc)
            np.savez(cache, **seg)
        L = X.combine(seg["lg"], seg["lst"], seg["lc"], PW, CW)
        Q = X.combine(seg["qg"], seg["qst"], seg["qc"], PW, CW)
        p, s1, mg, acc = skumax(L, lsku, Q)
        ok = sum(1 for pp, g, a in zip(p, qgt, acc) if a and pp == g)
        wrong = sum(1 for pp, g, a in zip(p, qgt, acc) if a and pp != g)
        U = X.combine(seg["ug"], seg["ust"], seg["uc"], PW, CW)
        _, _, _, uacc = skumax(L, lsku, U)
        R = X.combine(seg["rg"], seg["rst"], seg["rc"], PW, CW)
        rp2, _, _, racc = skumax(L, lsku, R)
        rok = sum(1 for a, x, g in zip(racc, rp2, rsku) if a and x == g)
        rbad = sum(1 for a, x, g in zip(racc, rp2, rsku) if a and x != g)
        H = X.combine(seg["hg"], seg["hst"], seg["hc"], PW, CW)
        hp2, hs, hm, ha = skumax(L, lsku, H)
        print("%-10s 闭集 %3d/%d (%4.1f%%) 串%d | 目录外误放行 %d/%d | 真实 %2d/%d 串%d | 华西 %s %.3f/%.3f %s"
              % (mode, ok, len(qgt), 100.0 * ok / len(qgt), wrong, uacc.sum(), len(uacc),
                 rok, len(rsku), rbad, hp2[0], hs[0], hm[0], "放行" if ha[0] else "拒识"))


if __name__ == "__main__":
    main()
