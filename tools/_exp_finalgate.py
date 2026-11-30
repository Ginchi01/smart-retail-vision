"""剔除真实商品（华西）后的真实未知放行统计；对比绝对间距与相对间距。"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))

from _exp_scoring import CACHE, load_db  # noqa: E402
from _exp_upload import UNKS, score_map  # noqa: E402

MAT, IDS = load_db()
z = np.load(CACHE)
Q, Y, MISS = z["q"], list(z["y"]), int(z["miss"])

# 华西是库里的 SKU028，属于真商品，不能算“未知”
UNK_REAL = [(fn, u) for fn, u in UNKS if "huaxi" not in fn]
print("真实目录外样本：%d 张（已剔除华西）" % len(UNK_REAL))

rng = np.random.default_rng(7)
by_sku = {}
for i, y in enumerate(Y):
    by_sku.setdefault(y, []).append(i)


def build(n):
    db, ids, te, ty = [], [], [], []
    for s, pos in by_sku.items():
        pos = list(pos)
        rng.shuffle(pos)
        db.extend(pos[:n]); ids.extend([s] * len(pos[:n]))
        te.extend(pos[n:]); ty.extend([s] * len(pos[n:]))
    return Q[db], ids, Q[te], ty


def pred(q, mat, ids):
    sc = sorted(score_map(q, mat, ids, "max").items(), key=lambda kv: -kv[1])
    s1, v1 = sc[0]
    v2 = sc[1][1] if len(sc) > 1 else 0.0
    return s1, v1, v2, (v1 - v2) / max(1e-6, 1.0 - v2)


print("\n绝对间距 0.03（现行）")
print("%6s %6s %6s %6s %8s" % ("库N", "正确", "串货", "拒识", "真实未知放行"))
for tag, mat, ids, qs, ys in [("224", MAT, IDS, Q, Y)] + [("N=%d" % n, ) + build(n) for n in (2, 3, 4, 6, 8, 12)]:
    T = [pred(q, mat, ids) for q in qs]
    c = w = r = 0
    for (s1, v1, v2, rel), yy in zip(T, ys):
        ok = v1 >= 0.62 and (v1 - v2) >= 0.03
        if not ok:
            r += 1
        elif s1 == yy:
            c += 1
        else:
            w += 1
    u = sum(1 for _, q in UNK_REAL if (lambda p: p[1] >= 0.62 and p[1] - p[2] >= 0.03)(pred(q, mat, ids)))
    print("%6s %6d %6d %6d %8d" % (tag, c, w, r, u))

for R in (0.12, 0.14):
    print("\n相对间距 rel=%.2f + 绝对 0.03" % R)
    print("%6s %6s %6s %6s %8s" % ("库N", "正确", "串货", "拒识", "真实未知放行"))
    for tag, mat, ids, qs, ys in [("224", MAT, IDS, Q, Y)] + [("N=%d" % n, ) + build(n) for n in (2, 3, 4, 6, 8, 12)]:
        T = [pred(q, mat, ids) for q in qs]
        c = w = r = 0
        for (s1, v1, v2, rel), yy in zip(T, ys):
            ok = v1 >= 0.62 and (v1 - v2) >= 0.03 and rel >= R
            if not ok:
                r += 1
            elif s1 == yy:
                c += 1
            else:
                w += 1
        u = sum(1 for _, q in UNK_REAL
                if (lambda p: p[1] >= 0.62 and p[1] - p[2] >= 0.03 and p[3] >= R)(pred(q, mat, ids)))
        print("%6s %6d %6d %6d %8d" % (tag, c, w, r, u))
