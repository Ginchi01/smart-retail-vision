"""目录外商品在三视角融合下会不会被放进来。"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))

from _exp_scoring import load_db  # noqa: E402
from _exp_upload import UNKS, score_map  # noqa: E402
from core.align import upright_crop  # noqa: E402
from core.feature import FeatureExtractor  # noqa: E402
from core.segment import detect_yolo  # noqa: E402

UNK_DIR = os.path.join(ROOT, "dataset", "_unknown")
MAT, IDS = load_db()
ext = FeatureExtractor()


def fuse(img, box):
    feats = []
    for p in (1.0, 0.90, 1.10):
        x1, y1, x2, y2 = box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w, h = (x2 - x1) * p, (y2 - y1) * p
        pts = np.array([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2],
                        [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]], np.float32)
        patch = upright_crop(img, pts)
        if patch is not None:
            feats.append(ext.extract_one(patch))
    f = np.mean(feats, axis=0)
    return f / (np.linalg.norm(f) + 1e-8)


def gate(q):
    sc = sorted(score_map(q, MAT, IDS, "max").items(), key=lambda kv: -kv[1])
    s1, v1 = sc[0]
    v2 = sc[1][1]
    return s1, v1, v2, (v1 >= 0.62 and v1 - v2 >= 0.03)


print("%-24s %-6s  单视角           三视角融合" % ("文件", "top1"))
for fn, u in UNKS:
    path = os.path.join(UNK_DIR, fn)
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        print(fn, "读不到图")
        continue
    dets = detect_yolo(img, conf=0.30)
    s0, v0, _, ok0 = gate(u)
    if not dets:
        print("%-24s 无框" % fn[:22])
        continue
    d = max(dets, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    s1, v1, v2, ok = gate(fuse(img, d.bbox))
    print("%-24s %-6s  %.3f %-6s      %.3f/%.3f %s" % (
        fn[:22], s0, v0, "PASS" if ok0 else "reject", v1, v2, "PASS" if ok else "reject"))
