"""在缓存的 test query 特征上细扫 threshold / margin / topk，找零串货下的最优点。"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))

from _exp_scoring import CACHE, load_db, evaluate  # noqa: E402

z = np.load(CACHE)
q0, y, miss = z["q"], list(z["y"]), int(z["miss"])
mat0, ids = load_db()
total = len(y) + miss


def run(thr, margin, topk=5, min_votes=2):
    return evaluate(q0, y, miss, mat0, ids, "", thr=thr, margin=margin, topk=topk)


print("==== margin 细扫（thr=0.65, topk=5）====")
print("%6s %8s %6s %6s %6s" % ("margin", "正确", "串货", "拒识", "准确率"))
for m in (0.00, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07):
    r = run(0.65, m)
    print("%6.2f %8d %6d %6d %6.1f%%" % (m, r[0], r[1], r[2], 100.0 * r[0] / total))

print("\n==== threshold 细扫（margin=0.03, topk=5）====")
print("%6s %8s %6s %6s %6s" % ("thr", "正确", "串货", "拒识", "准确率"))
for t in (0.50, 0.52, 0.55, 0.58, 0.60, 0.62, 0.65, 0.68, 0.70):
    r = run(t, 0.03)
    print("%6.2f %8d %6d %6d %6.1f%%" % (t, r[0], r[1], r[2], 100.0 * r[0] / total))

print("\n==== topk 对比（thr=0.62, margin=0.03）====")
for k in (3, 5, 8, 12):
    r = run(0.62, 0.03, topk=k)
    print("topk=%-3d 正确=%-4d 串货=%-3d 拒识=%-3d 准确率=%.1f%%" % (k, r[0], r[1], r[2], 100.0 * r[0] / total))

print("\n==== 双阈值：score>=hi 时放宽 margin（thr=0.65 margin=0.07 为主）====")
print("%6s %6s %8s %6s %6s %6s" % ("hi", "hi_mg", "正确", "串货", "拒识", "准确率"))
for hi in (0.85, 0.90, 0.93):
    for hm in (0.01, 0.03, 0.05):
        r = evaluate(q0, y, miss, mat0, ids, "", thr=0.65, margin=0.07,
                     margin_high_score=hi, margin_high=hm)
        print("%6.2f %6.2f %8d %6d %6d %6.1f%%" % (hi, hm, r[0], r[1], r[2], 100.0 * r[0] / total))
