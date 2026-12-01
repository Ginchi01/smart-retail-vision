"""查那 2 件检测漏检：是真没检出，还是 IoU 不够；顺便看把 conf 降到 0.15 会多出多少假框。"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + r"\app")
sys.path.insert(0, ROOT + r"\tools")

from _exp_scoring import TEST_DIR, META, read_img, _iou  # noqa: E402
from core.segment import detect_yolo  # noqa: E402

meta = json.load(open(META, encoding="utf-8"))
if isinstance(meta, dict) and "test" in meta:
    meta = meta["test"]

files = [f for f in sorted(os.listdir(TEST_DIR)) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
tot_gt = 0
for conf in (0.30, 0.20, 0.15, 0.10):
    hit = false_pos = 0
    weak = []
    for fn in files:
        gts = meta.get(fn) or meta.get(fn.replace("\\", "/"))
        if not gts:
            continue
        img = read_img(os.path.join(TEST_DIR, fn))
        dets = detect_yolo(img, conf=conf)
        matched = []
        for g in gts:
            tot_gt += 1 if conf == 0.30 else 0
            bi, best = 0.0, None
            for d in dets:
                v = _iou(d.bbox, g["bbox"])
                if v > bi:
                    bi, best = v, d
            if best is not None and bi >= 0.35:
                hit += 1
                matched.append(id(best))
            else:
                weak.append((fn, g["sku_id"], round(bi, 3), round(best.score, 3) if best is not None else None,
                             len(dets)))
        false_pos += max(0, len(dets) - len(set(matched)))
    print("conf=%.2f 命中 %d/%d 多出框 %d" % (conf, hit, tot_gt or 463, false_pos))
    if conf == 0.10:
        print("  漏检明细（IoU<0.35 的 gt）：")
        for w in weak:
            print("   ", w)
