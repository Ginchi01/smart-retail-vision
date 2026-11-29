# -*- coding: utf-8 -*-
"""诊断拒识原因：逐件打印 score / margin / top2，区分“分数不够”与“领先幅度不够”。"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))

from core.align import upright_crop
from core.db import FeatureDB
from core.imgio import imread_u
from core.pipeline import CheckoutPipeline
from core.segment import detect_yolo, _iou

TARGET = sys.argv[1:] or ["SKU004", "SKU011", "SKU017"]
TEST = os.path.join(ROOT, "dataset", "yolo", "images", "test")
META = os.path.join(ROOT, "dataset", "yolo", "meta.json")

p = CheckoutPipeline(os.path.join(ROOT, "app", "data"), models_dir=os.path.join(ROOT, "app", "models"),
                     detector="yolo", yolo_weights=os.path.join(ROOT, "app", "models", "yolo_product.pt"),
                     threshold=0.65, margin_min=0.07)
meta = json.load(open(META, encoding="utf-8"))
in_dir = set(os.listdir(TEST))

for sku in TARGET:
    rows = []
    for fname, gts in meta.items():
        if fname not in in_dir:
            continue
        want = [g for g in gts if g["sku_id"] == sku]
        if not want:
            continue
        img = imread_u(os.path.join(TEST, fname))
        for d in detect_yolo(img):
            best = max(((_iou(g["bbox"], list(d.bbox)), g) for g in want), key=lambda t: t[0])
            if best[0] < 0.35:
                continue
            patch = upright_crop(img, d.box)
            if patch is None:
                continue
            f = p.ext.extract([patch])
            m = p.db.match(f[0], threshold=0.65, margin_min=0.07)
            c = m.get("candidates", [])
            top2 = c[1]["sku_id"] if len(c) > 1 else "-"
            rows.append((fname, m["status"], m["sku_id"], round(m["score"], 3), round(m["margin"], 3),
                         top2, round(c[1]["score"], 3) if len(c) > 1 else 0.0))
    ok = sum(1 for r in rows if r[1] == "matched" and r[2] == sku)
    print("\n== %s：%d 件，命中 %d ==" % (sku, len(rows), ok))
    for r in rows:
        print("  %-22s %-8s %-7s score %.3f margin %.3f  次优 %s %.3f" % r)
