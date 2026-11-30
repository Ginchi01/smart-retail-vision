"""联合判据：绝对间距 + 相对间距同时满足，找在多大规模下都稳的组合。"""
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
    return s1, v1, v2, (v1 - v2) / max(1e-6, 1.0 - v2)


CONFIGS = [
    ("abs0.03", 0.03, 0.0),
    ("abs0.03+rel0.10", 0.03, 0.10),
    ("abs0.02+rel0.10", 0.02, 0.10),
    ("abs0.02+rel0.12", 0.02, 0.12),
    ("abs0.03+rel0.08", 0.03, 0.08),
    ("rel0.14", 0.0, 0.14),
]

for name, am, rm in CONFIGS:
    print("\n" + name)
    print("%4s %6s %6s %6s %6s" % ("N", "正确", "串货", "拒识", "未知"))
    for n in (2, 3, 4, 6, 8, 12):
        mat, ids, qs, ys = build(n)
        T = [pred(q, mat, ids) for q in qs]
        U = [pred(u, mat, ids) for _, u in UNKS]
        c = w = r = 0
        for (s1, v1, v2, rel), yy in zip(T, ys):
            ok = v1 >= 0.62 and (v1 - v2) >= am and rel >= rm
            if not ok:
                r += 1
            elif s1 == yy:
                c += 1
            else:
                w += 1
        u = sum(1 for p in U if p[1] >= 0.62 and (p[1] - p[2]) >= am and p[3] >= rm)
        print("%4d %6d %6d %6d %6d" % (n, c, w, r, u))
