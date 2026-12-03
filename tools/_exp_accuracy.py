# -*- coding: utf-8 -*-
"""精度实验：在同一批测试集上扫「输入分辨率 / 网格局部权重 / 颜色权重」。

做法：一次前向把特征拆成三段缓存（全局 g、2×3 网格 st、HSV 颜色 col），
之后任意权重组合都能瞬间重算，不用反复跑网络。

用法：python tools\\_exp_accuracy.py [--grid]
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
from core.align import upright_crop  # noqa: E402
from core.feature import FeatureExtractor, _MEAN, _STD  # noqa: E402
from core.imgio import imread_u  # noqa: E402
from core.segment import detect_yolo, _iou  # noqa: E402

DS = os.path.join(ROOT, "dataset")
TEST_DIR = os.path.join(DS, "yolo", "images", "test")
META = os.path.join(DS, "yolo", "meta.json")
REG = os.path.join(DS, "registration2")
CATALOG = os.path.join(DS, "catalog.json")
YOLO = os.path.join(ROOT, "app", "models", "yolo_product.pt")
CACHE = os.path.join(DS, "_exp_acc")

ext = FeatureExtractor("densenet121")
os.makedirs(CACHE, exist_ok=True)


def segs_of(patches, size):
    """返回 g(N,1024) / st(N,6144) / col(N,384)，都是 L2 归一化后的分段。"""
    if not patches:
        return None, None, None
    ext.input_size = size
    n = len(patches)
    out_g, out_st = [], []
    for i in range(0, n, 16):
        chunk = patches[i:i + 16]
        x = ext._to_tensor(list(chunk) + [cv2.flip(p, 1) for p in chunk])
        with torch.no_grad():
            fm = ext.net(x)
            k = len(chunk)
            # 翻转那一路的特征图水平翻回来，空间布局才对得上
            fm = torch.cat([fm[:k], torch.flip(fm[k:], dims=[3])], dim=0)
            fm = fm.view(2, k, *fm.shape[1:]).mean(0)
            c = fm.shape[1]
            g = torch.nn.functional.normalize(torch.nn.functional.adaptive_avg_pool2d(fm, 1).flatten(1), dim=1)
            st = torch.nn.functional.adaptive_avg_pool2d(fm, (2, 3)).flatten(2)
            st = torch.nn.functional.normalize(st, dim=1).reshape(k, -1)
        out_g.append(g.cpu().numpy())
        out_st.append(st.cpu().numpy())
    g_all = np.concatenate(out_g).astype(np.float32)
    st_all = np.concatenate(out_st).astype(np.float32)
    col = np.stack([ext._color_hist(p) for p in patches])
    col = col / (np.linalg.norm(col, axis=1, keepdims=True) + 1e-8)
    return g_all, st_all, col.astype(np.float32)


def combine(g, st, col, pw, cw):
    sem = np.concatenate([g, pw * st], axis=1)
    sem = sem / (np.linalg.norm(sem, axis=1, keepdims=True) + 1e-8)
    out = np.concatenate([sem, cw * col], axis=1)
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-8)


def load_library(size):
    """按 catalog/registration2 取每个 SKU 的注册图，返回 (segs, sku_ids)。"""
    f = os.path.join(CACHE, "lib_%d.npz" % size)
    if os.path.exists(f):
        d = np.load(f, allow_pickle=True)
        return d["g"], d["st"], d["col"], list(d["sku"])
    cat = json.load(open(CATALOG, encoding="utf-8"))
    patches, skus = [], []
    for c in cat:
        d = os.path.join(REG, c["sku_id"])
        for img in sorted(glob.glob(os.path.join(d, "*.jpg")) + glob.glob(os.path.join(d, "*.png"))):
            im = imread_u(img)
            if im is None:
                continue
            dets = detect_yolo(im, weights=YOLO, conf=0.30, imgsz=640)
            box = dets[0].box if dets else None
            p = upright_crop(im, box) if box is not None else None
            if p is None:
                p = im
            patches.append(p)
            skus.append(c["sku_id"])
    g, st, col = segs_of(patches, size)
    np.savez(f, g=g, st=st, col=col, sku=np.array(skus))
    return g, st, col, skus


def load_queries(size):
    """测试集：检测 → 与 GT 匹配（IoU≥0.35）→ 裁切，返回 segs + gt sku + 命中标记。"""
    f = os.path.join(CACHE, "q_%d.npz" % size)
    if os.path.exists(f):
        d = np.load(f, allow_pickle=True)
        return d["g"], d["st"], d["col"], list(d["gt"]), list(d["hit"])
    meta = json.load(open(META, encoding="utf-8"))
    boxes_cache = os.path.join(CACHE, "boxes.npz")
    if os.path.exists(boxes_cache):
        det_boxes = np.load(boxes_cache, allow_pickle=True)["d"].item()
    else:
        det_boxes = {}
    patches, gt, hit = [], [], []
    total_gt = 0
    for name, items in meta.items():
        path = os.path.join(TEST_DIR, name)
        if not os.path.exists(path):
            continue
        img = imread_u(path)
        if name not in det_boxes:
            det_boxes[name] = [list(d.bbox) for d in detect_yolo(img, weights=YOLO, conf=0.30, imgsz=640)]
        dboxes = det_boxes[name]
        total_gt += len(items)
        for it in items:
            best, bi = None, 0.0
            for b in dboxes:
                v = _iou(it["bbox"], b)
                if v > bi:
                    best, bi = b, v
            if best is None or bi < 0.35:
                continue                      # 漏检：不进分类统计
            p = upright_crop(img, np.array([[best[0], best[1]], [best[2], best[1]],
                                            [best[2], best[3]], [best[0], best[3]]], np.float32))
            if p is None:
                continue
            patches.append(p)
            gt.append(it["sku_id"])
            hit.append(name)
    np.savez(boxes_cache, d=np.array(det_boxes, dtype=object))
    g, st, col = segs_of(patches, size)
    np.savez(f, g=g, st=st, col=col, gt=np.array(gt), hit=np.array(hit))
    print("[query] %d 件（GT 共 %d，漏检 %d）" % (len(patches), total_gt, total_gt - len(patches)))
    return g, st, col, gt, hit


def evaluate(lib, L_sku, q, q_gt, thr=0.62, margin=0.03):
    sim = q @ lib.T
    skus = np.array(L_sku)
    best = {}
    for s in np.unique(skus):
        best[s] = sim[:, skus == s].max(axis=1)
    names = list(best)
    M = np.stack([best[s] for s in names], axis=1)
    order = np.argsort(-M, axis=1)
    top1 = order[:, 0]
    s1 = M[np.arange(len(M)), top1]
    s2 = M[np.arange(len(M)), order[:, 1]]
    mg = s1 - s2
    pred = [names[i] for i in top1]
    ok = wrong = unk = 0
    for p, gt, sc, m in zip(pred, q_gt, s1, mg):
        if sc < thr or m < margin:
            unk += 1
        elif p == gt:
            ok += 1
        else:
            wrong += 1
    return ok, wrong, unk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="384,448")
    args = ap.parse_args()
    sizes = [int(s) for s in args.sizes.split(",")]
    for size in sizes:
        lg, lsm, lc, lsku = load_library(size)
        qg, qsm, qc, qgt, qhit = load_queries(size)
        print("\n==== 输入 %d（库 %d 条 / 查询 %d 件）" % (size, len(lsku), len(qgt)))
        best_row = None
        for pw in (0.3, 0.5, 0.7, 0.9):
            for cw in (0.2, 0.35, 0.45, 0.6):
                L = combine(lg, lsm, lc, pw, cw)
                Q = combine(qg, qsm, qc, pw, cw)
                ok, wrong, unk = evaluate(L, lsku, Q, qgt)
                acc = 100.0 * ok / len(qgt)
                tag = "  <-- 当前口径" if (abs(pw - 0.5) < 1e-6 and abs(cw - 0.45) < 1e-6) else ""
                print("  patch %.1f  color %.2f : 正确 %3d  串货 %d  拒识 %2d  准确率 %.1f%%%s"
                      % (pw, cw, ok, wrong, unk, acc, tag))
                if best_row is None or (wrong == 0 and ok > best_row[0]):
                    best_row = (ok, wrong, unk, pw, cw, acc)
        print("  → 最好：patch %.1f color %.2f  准确率 %.1f%%（串货 %d、拒识 %d）"
              % (best_row[3], best_row[4], best_row[5], best_row[1], best_row[2]))


if __name__ == "__main__":
    main()
