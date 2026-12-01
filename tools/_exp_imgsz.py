"""低分硬样本是不是"框太糙"？同一张图用 640 / 960 两种检测尺度裁，再算特征分。"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + r"\app")
sys.path.insert(0, ROOT + r"\tools")

from _exp_scoring import TEST_DIR, META, load_db, read_img, _iou  # noqa: E402
from core.segment import detect_yolo  # noqa: E402
from core.align import upright_crop  # noqa: E402
from core.feature import FeatureExtractor  # noqa: E402

MAT, IDS = load_db()
CLASSES = sorted(set(IDS))
ext = FeatureExtractor(device="cuda")
meta = json.load(open(META, encoding="utf-8"))
if isinstance(meta, dict) and "test" in meta:
    meta = meta["test"]

CASES = ["test_00033.jpg", "test_00035.jpg", "test_00039.jpg", "test_00040.jpg",
         "test_00044.jpg", "test_00063.jpg", "test_00026.jpg", "test_00058.jpg"]
imgs = {fn: read_img(os.path.join(TEST_DIR, fn)) for fn in CASES}


def score(x):
    S = MAT @ x
    sk = np.full(len(CLASSES), -9.0)
    for j, c in enumerate(CLASSES):
        sel = [k for k, s in enumerate(IDS) if s == c]
        sk[j] = S[sel].max()
    o = np.argsort(-sk)
    return CLASSES[o[0]], float(sk[o[0]]), float(sk[o[0]] - sk[o[1]])


for fn in CASES:
    img = imgs[fn]
    gts = meta[fn]
    for imgsz in (640, 960):
        dets = detect_yolo(img, conf=0.30, imgsz=imgsz)
        for gi, g in enumerate(gts):
            bi, best = 0.0, None
            for d in dets:
                v = _iou(d.bbox, g["bbox"])
                if v > bi:
                    bi, best = v, d
            if best is None or bi < 0.35:
                print("%s gt%d %s imgsz=%d 未检出" % (fn, gi, g["sku_id"], imgsz))
                continue
            f = ext.extract([upright_crop(img, best.box)], tta=True)[0]
            top, v1, mar = score(f)
            print("%s gt%d %s imgsz=%d -> %s %.4f margin %.4f (IoU %.2f)" % (fn, gi, g["sku_id"], imgsz, top, v1, mar, bi))
