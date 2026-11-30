"""冷启动实验：每个 SKU 只放 N 张“你拍的”样本，用其余实拍件测准确率。
回答“回家每个商品要拍几张才够用”。
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))

from _exp_scoring import CACHE, load_db  # noqa: E402
from _exp_upload import UNKS, evaluate, top2  # noqa: E402

MAT, IDS = load_db()
z = np.load(CACHE)
Q, Y, MISS = z["q"], list(z["y"]), int(z["miss"])

rng = np.random.default_rng(7)
by_sku = {}
for i, y in enumerate(Y):
    by_sku.setdefault(y, []).append(i)

print("每个 SKU 只放 N 张实拍样本，其余件用作测试（含 2 件漏检）")
print("%3s %6s %6s %6s %6s %8s %8s" % ("N", "库条数", "正确", "串货", "拒识", "准确率", "未知放行"))
for n in (1, 2, 3, 4, 5, 6, 8, 10, 12):
    db_rows, db_ids, test_rows, test_ids = [], [], [], []
    for s, pos in by_sku.items():
        pos = list(pos)
        rng.shuffle(pos)
        take = pos[:n]
        rest = pos[n:]
        db_rows.extend(take)
        db_ids.extend([s] * len(take))
        test_rows.extend(rest)
        test_ids.extend([s] * len(rest))
    if len(db_rows) == 0 or len(test_rows) == 0:
        continue
    mat = Q[db_rows]
    ids = db_ids
    qs = Q[test_rows]
    ys = test_ids
    c, w, r = evaluate(qs, ys, mat, ids, "max")
    up = 0
    for _, u in UNKS:
        _, v1, v2 = top2(u, mat, ids, "max")
        if v1 >= 0.62 and v1 - v2 >= 0.03:
            up += 1
    print("%3d %6d %6d %6d %6d %7.1f%% %8d" % (
        n, len(ids), c, w, r, 100.0 * c / (len(ys) + MISS), up))
