# -*- coding: utf-8 -*-
"""打印测试集里每一处错判/漏检的明细，便于定位问题"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))

from core.align import upright_crop
from core.pipeline import CheckoutPipeline
from core.segment import detect, _iou
from core.imgio import imread_u

p = CheckoutPipeline(os.path.join(ROOT, "dataset", "eval_db"),
                     models_dir=os.path.join(ROOT, "app", "models"))
labels = json.load(open(os.path.join(ROOT, "dataset", "test", "labels.json"), encoding="utf-8"))
for lf in labels:
    img = imread_u(os.path.join(ROOT, "dataset", "test", lf["file"]))
    dets = detect(img)
    patches = [(d, upright_crop(img, d.box)) for d in dets]
    keep = [(d, pt) for d, pt in patches if pt is not None]
    feats = p.ext.extract([pt for _, pt in keep])
    preds = [(d.bbox, p.db.match(f, threshold=0.6)) for (d, _), f in zip(keep, feats)]
    gt = lf["items"]
    bad = []
    for g in gt:
        best, bi = None, 0.0
        for bbox, m in preds:
            v = _iou(g["box"], list(bbox))
            if v > bi:
                best, bi = m, v
        if best is None or bi < 0.35:
            bad.append("MISS %s (iou=%.2f)" % (g["name"], bi))
        elif best["sku_id"] != g["sku"]:
            bad.append("WRONG GT=%s PRED=%s(%.2f) iou=%.2f cand=%s" %
                       (g["name"], best["name"], best["score"], bi,
                        [(c["name"], c["score"]) for c in best["candidates"]]))
    if len(preds) != len(gt):
        bad.append("COUNT gt=%d pred=%d" % (len(gt), len(preds)))
    if bad:
        print("\n[%s]" % lf["file"])
        for b in bad:
            print("   ", b)
