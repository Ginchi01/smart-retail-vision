"""SKU-max margin：每个 SKU 取全库最高分再比前二，避免 top5 被同一 SKU 占满时 margin 虚高。"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))

from core.align import upright_crop  # noqa: E402
from core.feature import FeatureExtractor  # noqa: E402
from core.segment import detect_yolo  # noqa: E402
from _exp_scoring import CACHE, load_db  # noqa: E402

UNK = os.path.join(ROOT, "dataset", "_unknown")
mat, ids = load_db()
sku_ids = sorted(set(ids))
idx_by_sku = {s: [i for i, v in enumerate(ids) if v == s] for s in sku_ids}

z = np.load(CACHE)
q, y, miss = z["q"], list(z["y"]), int(z["miss"])
total = len(y) + miss


def top2_sku(qi):
    sims = mat @ qi
    best = {s: float(sims[idx_by_sku[s]].max()) for s in sku_ids}
    order = sorted(best.items(), key=lambda kv: -kv[1])
    return order[0], order[1]


skumax = [top2_sku(x) for x in q]


def eval_test(thr, margin):
    c = w = r = 0
    for i, ((s1, v1), (s2, v2)) in enumerate(skumax):
        ok = v1 >= thr and (v1 - v2) >= margin
        if not ok:
            r += 1
        elif s1 == y[i]:
            c += 1
        else:
            w += 1
    return c, w, r


print("==== SKU-max margin 扫描（test 463 件）====")
print("%6s %6s %6s %6s %6s %8s" % ("thr", "margin", "正确", "串货", "拒识", "准确率"))
best = []
for thr in (0.55, 0.58, 0.60, 0.62, 0.65, 0.68):
    for m in (0.00, 0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10):
        c, w, r = eval_test(thr, m)
        print("%6.2f %6.2f %6d %6d %6d %7.1f%%" % (thr, m, c, w, r, 100.0 * c / total))
        best.append((c, -w, -r, thr, m))

print("\n==== 目录外商品在该口径下的通过情况 ====")
ext = FeatureExtractor()
unks = []
for fn in sorted(os.listdir(UNK)):
    if not fn.lower().endswith((".jpg", ".png")):
        continue
    img = cv2.imdecode(np.fromfile(os.path.join(UNK, fn), np.uint8), cv2.IMREAD_COLOR)
    dets = detect_yolo(img, conf=0.30)
    if not dets:
        print("%-26s 检测不到（不会入单）" % fn)
        continue
    d = max(dets, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    qi = ext.extract_one(upright_crop(img, d.box))
    unks.append((fn, ) + top2_sku(qi))

for thr, m in ((0.60, 0.03), (0.62, 0.05), (0.65, 0.07), (0.60, 0.05), (0.62, 0.08)):
    passed = [u for u in unks if u[1][1] >= thr and (u[1][1] - u[2][1]) >= m]
    print("\nthr=%.2f margin=%.2f -> 误放行 %d/%d %s" % (
        thr, m, len(passed), len(unks),
        ", ".join("%s(%s %.3f vs %.3f)" % (p[0], p[1][0], p[1][1], p[2][1]) for p in passed)))
