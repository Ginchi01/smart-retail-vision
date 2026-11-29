# -*- coding: utf-8 -*-
"""对比新旧检测器在真实照片上的表现。

指标：
- real_val 8 张（有标注）：按 conf=0.30 出框，与 GT 求 IoU>0.5 匹配，算召回与精确率；
- 4 张手机实拍原图（每张恰好 1 件商品）：看框数（是否碎成多框）与最高分；
- 汇总平均耗时。
"""
import argparse
import os
import time

import cv2
import numpy as np


ROOT = r"C:\Users\芦靖琪\Desktop\智慧商超"


def load_img(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def yolo_boxes(model, img, conf=0.30, iou=0.55, imgsz=640):
    r = model.predict(img, conf=conf, iou=iou, imgsz=imgsz, verbose=False)[0]
    out = []
    if r.boxes is None:
        return out
    for i in range(len(r.boxes)):
        x0, y0, x1, y1 = [float(v) for v in r.boxes.xyxy[i].tolist()]
        out.append((x0, y0, x1, y1, float(r.boxes.conf[i])))
    return out


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua


def read_gt(path, w, h):
    out = []
    if not os.path.exists(path):
        return out
    for line in open(path):
        p = line.split()
        if len(p) < 5:
            continue
        cx, cy, bw, bh = [float(v) for v in p[1:5]]
        out.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h, 3.0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    from ultralytics import YOLO

    rv_dir = os.path.join(ROOT, "dataset", "yolo_v2", "images", "real_val")
    rv_lab = os.path.join(ROOT, "dataset", "yolo_v2", "labels", "real_val")
    photos = [os.path.join(ROOT, "docs", "real_products", f) for f in
              ("光明鲜牛奶.jpg", "新希望牛奶.jpg", "相印手帕纸.jpg", "维达抽纸.jpg")]

    for wt in args.weights:
        model = YOLO(wt)
        model.to(args.device)
        print("\n=== %s ===" % os.path.basename(wt))

        tp = fp = fn = 0
        times = []
        for f in sorted(os.listdir(rv_dir)):
            if not f.lower().endswith(".jpg"):
                continue
            img = load_img(os.path.join(rv_dir, f))
            t0 = time.time()
            dets = yolo_boxes(model, img, imgsz=args.imgsz)
            times.append(time.time() - t0)
            gts = read_gt(os.path.join(rv_lab, f[:-4] + ".txt"), img.shape[1], img.shape[0])
            used = set()
            for d in dets:
                best, bi = 0.0, -1
                for i, g in enumerate(gts):
                    if i in used:
                        continue
                    v = iou(d, g)
                    if v > best:
                        best, bi = v, i
                if best >= 0.5:
                    used.add(bi)
                    tp += 1
                else:
                    fp += 1
            fn += len(gts) - len(used)
        rec = tp / max(1, tp + fn)
        pre = tp / max(1, tp + fp)
        print("real_val: TP=%d FP=%d FN=%d  recall=%.3f precision=%.3f  %.0fms/张"
              % (tp, fp, fn, rec, pre, 1000 * np.mean(times)))

        print("手机实拍（每张应只有 1 框）:")
        for p in photos:
            img = load_img(p)
            dets = yolo_boxes(model, img, imgsz=args.imgsz)
            top = max([d[4] for d in dets], default=0.0)
            print("  %-16s %d 框  最高分 %.3f  尺寸 %dx%d" % (
                os.path.basename(p), len(dets), top, img.shape[1], img.shape[0]))


if __name__ == "__main__":
    main()
