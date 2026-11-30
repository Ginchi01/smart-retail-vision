"""相对间距判据：gap = (s1 - s2) / (1 - s2)，不受“样本变多、分数整体上浮”影响。
对比绝对间距 0.03 与相对间距，在各种库规模下看准确率 / 未知误放行。
"""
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
    rel = (v1 - v2) / max(1e-6, 1.0 - v2)
    ratio = v1 / max(1e-6, v2)
    return s1, v1, v2, rel, ratio


print("库规模 | 绝对间距 0.03        | 相对间距 r=0.10       | 相对间距 r=0.15")
print("%6s %6s %6s %6s %6s %6s %6s %6s %6s %6s" % (
    "N", "正确", "串货", "拒识", "未知", "正确", "串货", "拒识", "未知", "正确/拒识/未知"))
for n in (2, 3, 4, 6, 8, 12):
    mat, ids, qs, ys = build(n)
    base = [pred(q, mat, ids) for q in qs]
    up = [pred(u, mat, ids) for _, u in UNKS]

    def run(r, thr=0.62):
        c = w = rj = 0
        for (s1, v1, v2, rel, ratio), y in zip(base, ys):
            ok = v1 >= thr and rel >= r
            if not ok:
                rj += 1
            elif s1 == y:
                c += 1
            else:
                w += 1
        u = sum(1 for p in up if p[1] >= thr and p[3] >= r)
        return c, w, rj, u

    a = run(0.0)  # 占位，下面重算绝对
    # 绝对间距版本
    c = w = rj = 0
    for (s1, v1, v2, rel, ratio), y in zip(base, ys):
        ok = v1 >= 0.62 and (v1 - v2) >= 0.03
        if not ok:
            rj += 1
        elif s1 == y:
            c += 1
        else:
            w += 1
    ua = sum(1 for p in up if p[1] >= 0.62 and (p[1] - p[2]) >= 0.03)
    r10 = run(0.10)
    r15 = run(0.15)
    total = len(ys) + MISS
    print("%6d %6d %6d %6d %6d %6d %6d %6d %6d %d/%d/%d" % (
        n, c, w, rj, ua, r10[0], r10[1], r10[2], r10[3], r15[0], r15[2], r15[3]))
