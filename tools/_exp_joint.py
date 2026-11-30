"""联合网格：SKU-max margin + 现有的 votes 门槛，找出「测试集零串货且目录外商品零误放行」的最优点。"""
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


def analyse(qi, topk=5):
    sims = mat @ qi
    order = np.argsort(-sims)[:topk]
    votes = {}
    for r in order:
        votes[ids[r]] = votes.get(ids[r], 0) + 1
    best = {s: float(sims[idx_by_sku[s]].max()) for s in sku_ids}
    o = sorted(best.items(), key=lambda kv: -kv[1])
    return o[0], o[1], max(votes.get(o[0][0], 0), 0)


T = [analyse(x) for x in q]
unks = []
ext = FeatureExtractor()
for fn in sorted(os.listdir(UNK)):
    if not fn.lower().endswith((".jpg", ".png")):
        continue
    img = cv2.imdecode(np.fromfile(os.path.join(UNK, fn), np.uint8), cv2.IMREAD_COLOR)
    dets = detect_yolo(img, conf=0.30)
    if not dets:
        continue
    d = max(dets, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    unks.append((fn, ) + analyse(ext.extract_one(upright_crop(img, d.box))))

print("%6s %6s %6s %6s %6s %6s %8s %8s" % ("thr", "margin", "正确", "串货", "拒识", "voterq", "准确率", "未知放行"))
rows = []
for thr in (0.56, 0.58, 0.60, 0.62, 0.65):
    for m in (0.03, 0.04, 0.05, 0.06, 0.07):
        for voterq in (0, 2):
            c = w = r = 0
            for i, ((s1, v1), (s2, v2), vt) in enumerate(T):
                ok = v1 >= thr and (v1 - v2) >= m
                if voterq > 1 and vt < voterq:
                    ok = ok and v1 >= max(thr, 0.80)
                if not ok:
                    r += 1
                elif s1 == y[i]:
                    c += 1
                else:
                    w += 1
            up = sum(1 for u in unks if u[1][1] >= thr and (u[1][1] - u[2][1]) >= m
                     and (voterq == 0 or (u[3] >= voterq) or u[1][1] >= max(thr, 0.80)))
            print("%6.2f %6.2f %6d %6d %6d %6d %7.1f%% %8d" % (thr, m, c, w, r, voterq, 100.0 * c / total, up))
            rows.append((up, c, -w, -r, thr, m, voterq))

best = [r for r in rows if r[0] == 0]
best.sort(reverse=True)
print("\n零未知放行里最优：")
for b in best[:5]:
    print("  未知放行0 正确%d 串货%d 拒识%d -> thr=%.2f margin=%.2f voterq=%d 准确率%.1f%%" % (
        b[1], -b[2], -b[3], b[4], b[5], b[6], 100.0 * b[1] / total))
