# -*- coding: utf-8 -*-
"""移动端近似管线评测：ONNX YOLO + 仅 bbox 裁切 + ONNX DenseNet + 颜色直方图。

目的：在没有 minAreaRect 旋正的情况下，量化 Android 端识别精度损失。
"""
import json
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "android_assets")
TEST_DIR = os.path.join(ROOT, "dataset", "yolo", "images", "test")
META = os.path.join(ROOT, "dataset", "yolo", "meta.json")
sys.path.insert(0, os.path.join(ROOT, "app"))

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


def letterbox640(img, size=640, color=114):
    h, w = img.shape[:2]
    s = min(size / w, size / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    rs = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), color, np.uint8)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = rs
    return canvas, s, ox, oy


def yolo(sess, img, conf=0.30):
    lb, s, ox, oy = letterbox640(img)
    x = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = x.transpose(2, 0, 1)[None]
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]  # (300,6)
    h, w = img.shape[:2]
    boxes = []
    for x1, y1, x2, y2, sc, _cls in out:
        if sc < conf:
            continue
        boxes.append([(x1 - ox) / s, (y1 - oy) / s, (x2 - ox) / s, (y2 - oy) / s])
    return np.array(boxes, np.float32).reshape(-1, 4)


def mobile_crop(img, box, margin=0.08, out=224, pad_ratio=0.04):
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    px, py = (x1 - x0) * margin, (y1 - y0) * margin
    x0, y0 = int(max(0, x0 - px)), int(max(0, y0 - py))
    x1, y1 = int(min(w, x1 + px)), int(min(h, y1 + py))
    patch = img[y0:y1, x0:x1]
    if patch.size == 0:
        return None
    ph, pw = patch.shape[:2]
    target = int(out * (1 - 2 * pad_ratio))
    s = min(target / pw, target / ph)
    nw, nh = max(1, int(round(pw * s))), max(1, int(round(ph * s)))
    rs = cv2.resize(patch, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    canvas = np.full((out, out, 3), 255, np.uint8)
    ox, oy = (out - nw) // 2, (out - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = rs
    return canvas


def color_hist(bgr, bins=(6, 8, 8)):
    h, w = bgr.shape[:2]
    roi = bgr[int(h * 0.15):int(h * 0.85), int(w * 0.15):int(w * 0.85)]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, bins, [0, 180, 0, 256, 0, 256]).flatten()
    return hist


def dense_one(sess, bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = rgb.transpose(2, 0, 1)[None]
    x = (x - _MEAN[:, None, None]) / _STD[:, None, None]
    return sess.run(None, {sess.get_inputs()[0].name: x.astype(np.float32)})[0][0]


def main():
    dsess = ort.InferenceSession(os.path.join(ASSETS, "densenet121_feat_full.onnx"), providers=["CPUExecutionProvider"])
    ysess = ort.InferenceSession(os.path.join(ASSETS, "yolo_product_nms.onnx"), providers=["CPUExecutionProvider"])
    feat = np.fromfile(os.path.join(ASSETS, "features.f32"), np.float32).reshape(-1, 1408)
    feat = feat / (np.linalg.norm(feat, axis=1, keepdims=True) + 1e-8)
    skus = json.load(open(os.path.join(ASSETS, "skus.json"), encoding="utf-8"))
    meta_rows = feat.shape[0]
    # 行 -> sku 顺序与导出脚本一致：按 id 顺序
    import sqlite3
    conn = sqlite3.connect(os.path.join(ROOT, "app", "data", "smartmarket.db"))
    row_sku = [r[0] for r in conn.execute("SELECT sku_id FROM feature ORDER BY id")]
    assert len(row_sku) == meta_rows

    meta = json.load(open(META, encoding="utf-8"))
    names = sorted(os.listdir(TEST_DIR))
    ok = wrong = unknown = miss = 0
    files = 0
    for fn in names:
        gt = meta[fn]
        img = cv2.imdecode(np.fromfile(os.path.join(TEST_DIR, fn), np.uint8), cv2.IMREAD_COLOR)
        boxes = yolo(ysess, img)
        crops, keep = [], []
        for b in boxes:
            c = mobile_crop(img, b)
            if c is None:
                continue
            crops.append(c)
            keep.append(b)
        if not crops:
            miss += len(gt)
            continue
        sem = np.stack([dense_one(dsess, c) for c in crops])
        col = np.stack([color_hist(c) for c in crops]).astype(np.float32)
        sem = sem / (np.linalg.norm(sem, axis=1, keepdims=True) + 1e-8)
        col = col / (np.linalg.norm(col, axis=1, keepdims=True) + 1e-8)
        v = np.concatenate([sem, 0.75 * col], axis=1)
        v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)
        for i, b in enumerate(keep):
            sims = feat @ v[i]
            order = np.argsort(-sims)[:5]
            agg = {}
            for j in order:
                a = agg.setdefault(row_sku[j], [0, 0.0])
                a[0] += 1
                a[1] = max(a[1], sims[j])
            cands = sorted(agg.items(), key=lambda kv: (-kv[1][1], -kv[1][0]))
            sid, (votes, sc) = cands[0]
            passed = sc >= 0.55
            if votes < 2:
                passed = sc >= max(0.55, 0.8)
            best = None
            best_iou = 0.35
            for g in gt:
                gb = g["bbox"]
                ix0, iy0 = max(b[0], gb[0]), max(b[1], gb[1])
                ix1, iy1 = min(b[2], gb[2]), min(b[3], gb[3])
                inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
                ua = (b[2] - b[0]) * (b[3] - b[1]) + (gb[2] - gb[0]) * (gb[3] - gb[1]) - inter
                iou = inter / max(ua, 1)
                if iou > best_iou:
                    best_iou, best = iou, g
            if best is None:
                miss += 1
                continue
            if not passed:
                unknown += 1
            elif sid == best["sku_id"]:
                ok += 1
            else:
                wrong += 1
        files += 1
    tot = ok + wrong + unknown + miss
    print(f"移动端近似管线：{files} 图 / {tot} 件  正确 {ok} / 串货 {wrong} / 拒识 {unknown} / 漏检 {miss}")
    print(f"准确率 {ok / max(tot,1) * 100:.1f}%")


if __name__ == "__main__":
    main()
