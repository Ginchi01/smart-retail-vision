"""把基线拒识逐条统计：卡在哪个 SKU 对、分数多少、margin 多少。"""
import os
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))

from _exp_scoring import CACHE, load_db  # noqa: E402
from _exp_upload import score_map  # noqa: E402

MAT, IDS = load_db()
z = np.load(CACHE)
Q, Y = z["q"], list(z["y"])

pairs = Counter()
rows = []
for i, (q, y) in enumerate(zip(Q, Y)):
    sc = sorted(score_map(q, MAT, IDS, "max").items(), key=lambda kv: -kv[1])
    s1, v1 = sc[0]
    v2 = sc[1][1] if len(sc) > 1 else 0.0
    ok = v1 >= 0.62 and v1 - v2 >= 0.03
    if not ok:
        pairs[(y, s1)] += 1
        rows.append((i, y, s1, round(v1, 3), sc[1][0], round(v2, 3), round(v1 - v2, 3)))

print("拒识总数", len(rows))
print("按（真值, top1）分组：")
for k, v in pairs.most_common():
    print("  ", k, v)
print("\n明细 idx 真值 top1 s1 top2 s2 margin")
for r in rows:
    print("  ", r)
