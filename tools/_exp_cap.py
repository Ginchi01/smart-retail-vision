"""每个 SKU 最多保留 C 张、且用“最远点”挑多样性：模拟你上传很多张之后，库会不会失稳。"""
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
UNK_REAL = [(fn, u) for fn, u in UNKS if "huaxi" not in fn]

rng = np.random.default_rng(11)
by_sku = {}
for i, y in enumerate(Y):
    by_sku.setdefault(y, []).append(i)

UP, TE, TEY = [], [], []
for s, pos in by_sku.items():
    pos = list(pos); rng.shuffle(pos)
    half = len(pos) // 2
    UP.extend(pos[:half]); TE.extend(pos[half:]); TEY.extend([s] * len(pos[half:]))


def select_diverse(base_vecs, cand_vecs, cap):
    keep = [v for v in base_vecs]
    pool = [v for v in cand_vecs]
    while pool and len(keep) < cap:
        M = np.stack(keep) if keep else None
        best, bi = None, -1.0
        for j, v in enumerate(pool):
            d = 1.0 if M is None else 1.0 - float((M @ v).max())
            if d > bi:
                bi, best = d, j
        keep.append(pool[best]); pool.pop(best)
    return keep


def pred(q, mat, ids):
    sc = sorted(score_map(q, mat, ids, "max").items(), key=lambda kv: -kv[1])
    s1, v1 = sc[0]
    v2 = sc[1][1] if len(sc) > 1 else 0.0
    return s1, v1, v2


print("上传一半实拍件，每 SKU 上限 C（最远点挑），测另一半 + 真实目录外商品")
print("%5s %7s %6s %6s %6s %8s %8s" % ("C", "库条数", "正确", "串货", "拒识", "准确率", "未知放行"))
for cap in (8, 12, 16, 24, 999):
    vecs, ids = [MAT[i] for i in range(len(IDS))], list(IDS)
    for s in sorted(set(IDS)):
        base = [MAT[i] for i, v in enumerate(IDS) if v == s]
        cand = [Q[i] for i in UP if Y[i] == s]
        need = cap - len(base)
        if need <= 0:
            continue
        picked = select_diverse(base, cand, cap)[len(base):]
        for v in picked:
            vecs.append(v); ids.append(s)
    mat = np.stack(vecs)
    c = w = rj = 0
    for i, yy in zip(TE, TEY):
        s1, v1, v2 = pred(Q[i], mat, ids)
        if v1 >= 0.62 and v1 - v2 >= 0.03:
            if s1 == yy:
                c += 1
            else:
                w += 1
        else:
            rj += 1
    u = sum(1 for _, q in UNK_REAL if (lambda p: p[1] >= 0.62 and p[1] - p[2] >= 0.03)(pred(q, mat, ids)))
    print("%5d %7d %6d %6d %6d %7.1f%% %8d" % (
        cap, len(ids), c, w, rj, 100.0 * c / (len(TEY) + MISS), u))
