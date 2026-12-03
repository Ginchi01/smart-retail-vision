# -*- coding: utf-8 -*-
"""分类端多视图（中心裁 88% + 原图）对比单视图；对称地用在库和查询上。

用法：python tools\\_exp_tta.py
"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import _exp_accuracy as X  # noqa: E402
from _exp_accuracy2 import load_extra, skumax  # noqa: E402

SIZE, PW, CW = 384, 0.5, 0.45


def center_crop(p, ratio=0.88):
    h, w = p.shape[:2]
    ch, cw = int(h * ratio), int(w * ratio)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return np.ascontiguousarray(p[y0:y0 + ch, x0:x0 + cw])


def patches_variants(patches):
    """对每个裁图返回 (原视图, 中心裁视图)。"""
    return patches, [center_crop(p) for p in patches]


def lib_patches():
    """重建库裁图列表（与 _exp_accuracy.load_library 同源）。"""
    import glob
    import json
    from core.align import upright_crop
    from core.imgio import imread_u
    from core.segment import detect_yolo
    cat = json.load(open(os.path.join(ROOT, "dataset", "catalog.json"), encoding="utf-8"))
    out, sku = [], []
    for c in cat:
        d = os.path.join(ROOT, "dataset", "registration2", c["sku_id"])
        for img in sorted(glob.glob(os.path.join(d, "*.jpg")) + glob.glob(os.path.join(d, "*.png"))):
            im = imread_u(img)
            if im is None:
                continue
            dets = detect_yolo(im, weights=X.YOLO, conf=0.30, imgsz=640)
            p = upright_crop(im, dets[0].box) if dets else None
            out.append(p if p is not None else im)
            sku.append(c["sku_id"])
    return out, sku


def main():
    cache = os.path.join(X.CACHE, "tta_%d.npz" % SIZE)
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        lg1, lsm1, lc1 = d["lg1"], d["lst1"], d["lc1"]
        lg2, lsm2, lc2 = d["lg2"], d["lst2"], d["lc2"]
        lsku = list(d["lsku"])
        qg1, qsm1, qc1 = d["qg1"], d["qst1"], d["qc1"]
        qg2, qsm2, qc2 = d["qg2"], d["qst2"], d["qc2"]
        e = load_extra(SIZE)
    else:
        lp, lsku = lib_patches()
        X.segs_of(lp, SIZE)                       # 预热，顺便把检测跑掉
        qg, qsm, qc, qgt, _ = X.load_queries(SIZE)
        # 查询裁图无法从缓存还原像素，这里直接重算（检测框已在 boxes.npz 缓存）
        import json
        from core.align import upright_crop
        from core.imgio import imread_u
        from core.segment import detect_yolo, _iou
        meta = json.load(open(os.path.join(ROOT, "dataset", "yolo", "meta.json"), encoding="utf-8"))
        boxes = np.load(os.path.join(X.CACHE, "boxes.npz"), allow_pickle=True)["d"].item()
        qp = []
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
                    qp.append(p)
        l1, l2 = patches_variants(lp)
        q1, q2 = patches_variants(qp)
        lg1, lsm1, lc1 = X.segs_of(l1, SIZE)
        lg2, lsm2, lc2 = X.segs_of(l2, SIZE)
        qg1, qsm1, qc1 = X.segs_of(q1, SIZE)
        qg2, qsm2, qc2 = X.segs_of(q2, SIZE)
        e = load_extra(SIZE)
        np.savez(cache, lg1=lg1, lst1=lsm1, lc1=lc1, lg2=lg2, lst2=lsm2, lc2=lc2,
                 qg1=qg1, qst1=qsm1, qc1=qc1, qg2=qg2, qst2=qsm2, qc2=qc2,
                 lsku=np.array(lsku))

    qgt = np.load(os.path.join(X.CACHE, "q_%d.npz" % SIZE), allow_pickle=True)["gt"]

    def eval_on(L, Q, tag):
        p, s1, mg, acc = skumax(L, lsku, Q)
        ok = sum(1 for pp, g, a in zip(p, qgt, acc) if a and pp == g)
        wrong = sum(1 for pp, g, a in zip(p, qgt, acc) if a and pp != g)
        U = X.combine(e["ug"], e["ust"], e["uc"], PW, CW)
        _, _, _, uacc = skumax(L, lsku, U)
        fp = sum(1 for a in uacc if a)
        R = X.combine(e["rg"], e["rst"], e["rc"], PW, CW)
        rp, _, _, racc = skumax(L, lsku, R)
        rok = sum(1 for a, x, g in zip(racc, rp, e["rsku"]) if a and x == g)
        rbad = sum(1 for a, x, g in zip(racc, rp, e["rsku"]) if a and x != g)
        print("%-22s 闭集 %3d/%d (%4.1f%%) 串%d | 目录外误放行 %d/%d | 真实照片 %d/%d 串%d"
              % (tag, ok, len(qgt), 100.0 * ok / len(qgt), wrong, fp, len(uacc), rok, len(e["rsku"]), rbad))

    L1 = X.combine(lg1, lsm1, lc1, PW, CW)
    Q1 = X.combine(qg1, qsm1, qc1, PW, CW)
    L2 = X.combine(lg2, lsm2, lc2, PW, CW)
    Q2 = X.combine(qg2, qsm2, qc2, PW, CW)
    eval_on(L1, Q1, "单视图（现状）")
    eval_on(L2, Q2, "中心裁 88%")
    eval_on((L1 + L2) / np.linalg.norm(L1 + L2, axis=1, keepdims=True),
            (Q1 + Q2) / np.linalg.norm(Q1 + Q2, axis=1, keepdims=True), "两视图平均")


if __name__ == "__main__":
    main()
