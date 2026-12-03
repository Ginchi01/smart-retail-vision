# -*- coding: utf-8 -*-
"""检测召回实验：conf 0.30 → 0.25 / 0.20，以及「空帧才降阈值重试」，统计
GT 多框到几件、多出几个无 GT 对应的假框。
用法：python tools\\_exp_det_recall.py
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
from core.imgio import imread_u  # noqa: E402
from core.segment import detect_yolo, _iou  # noqa: E402

W = os.path.join(ROOT, "app", "models", "yolo_product.pt")
TEST = os.path.join(ROOT, "dataset", "yolo", "images", "test")
META = json.load(open(os.path.join(ROOT, "dataset", "yolo", "meta.json"), encoding="utf-8"))


def run(conf):
    hit = miss = fp = 0
    for name, items in META.items():
        p = os.path.join(TEST, name)
        if not os.path.exists(p):
            continue
        img = imread_u(p)
        dets = detect_yolo(img, weights=W, conf=conf, imgsz=640)
        used = set()
        for it in items:
            best, bi = -1, 0.0
            for i, d in enumerate(dets):
                v = _iou(it["bbox"], list(d.bbox))
                if v > bi:
                    best, bi = i, v
            if best >= 0 and bi >= 0.35:
                hit += 1
                used.add(best)
            else:
                miss += 1
        fp += len(dets) - len(used)
    return hit, miss, fp


def run_retry(conf_hi=0.30, conf_lo=0.20):
    hit = miss = fp = 0
    for name, items in META.items():
        p = os.path.join(TEST, name)
        if not os.path.exists(p):
            continue
        img = imread_u(p)
        dets = detect_yolo(img, weights=W, conf=conf_hi, imgsz=640)
        if not dets:
            dets = detect_yolo(img, weights=W, conf=conf_lo, imgsz=640)
        used = set()
        for it in items:
            best, bi = -1, 0.0
            for i, d in enumerate(dets):
                v = _iou(it["bbox"], list(d.bbox))
                if v > bi:
                    best, bi = i, v
            if best >= 0 and bi >= 0.35:
                hit += 1
                used.add(best)
            else:
                miss += 1
        fp += len(dets) - len(used)
    return hit, miss, fp


print("%-26s %s" % ("策略", "框到 / 漏检 / 假框"))
for tag, r in (("conf 0.30（现状）", run(0.30)), ("conf 0.25", run(0.25)),
               ("conf 0.20", run(0.20)), ("conf 0.15", run(0.15)),
               ("空帧才降到 0.20", run_retry(0.30, 0.20)),
               ("空帧才降到 0.15", run_retry(0.30, 0.15))):
    print("%-26s %3d / %2d / %d" % (tag, r[0], r[1], r[2]))
