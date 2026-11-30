"""按“线上入库策略”（去重 0.96 + 每 SKU 上限 12 + 换掉最冗余）模拟上传一半实拍件。"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))

from _exp_scoring import CACHE, load_db  # noqa: E402
from _exp_upload import UNKS, score_map  # noqa: E402

CAP, DUP, CONFLICT = 12, 0.96, 0.96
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


def run(dup_cos, cap, verbose=False):
    vecs = [MAT[i] for i in range(len(IDS))]
    ids = list(IDS)
    st = {"added": 0, "duplicate": 0, "replaced": 0, "conflict": 0}
    for i in UP:
        s, v = Y[i], Q[i]
        same = [j for j in range(len(ids)) if ids[j] == s]
        best_same = max((float(vecs[j] @ v) for j in same), default=-1)
        if best_same >= dup_cos:
            st["duplicate"] += 1
            continue
        other = [j for j in range(len(ids)) if ids[j] != s]
        if other:
            sims = np.stack([vecs[j] for j in other]) @ v
            if float(sims.max()) >= CONFLICT:
                st["conflict"] += 1
                continue
        if len(same) >= cap:
            sub = np.stack([vecs[j] for j in same])
            sim = sub @ sub.T
            np.fill_diagonal(sim, -1)
            k = same[int(np.argmax(sim.max(axis=1)))]
            vecs[k] = v
            st["replaced"] += 1
        else:
            vecs.append(v); ids.append(s)
            st["added"] += 1
    mat = np.stack(vecs)
    c = w = rj = 0
    for i, yy in zip(TE, TEY):
        sc = sorted(score_map(Q[i], mat, ids, "max").items(), key=lambda kv: -kv[1])
        s1, v1 = sc[0]; v2 = sc[1][1] if len(sc) > 1 else 0.0
        if v1 >= 0.62 and v1 - v2 >= 0.03:
            c += 1 if s1 == yy else 0
            w += 0 if s1 == yy else 1
        else:
            rj += 1
    unk_pass = 0
    for fn, q in UNK_REAL:
        sc = sorted(score_map(q, mat, ids, "max").items(), key=lambda kv: -kv[1])
        s1, v1 = sc[0]; v2 = sc[1][1] if len(sc) > 1 else 0.0
        unk_pass += 1 if (v1 >= 0.62 and v1 - v2 >= 0.03) else 0
    return dict(n=len(ids), c=c, w=w, rj=rj, acc=100.0 * c / (len(TEY) + MISS),
                unk=unk_pass, stat=st)


print("入库策略：去重 0.96 / 上限 12 / 换最冗余；上传一半实拍件后测另一半")
for cap in (8, 12, 16, 999):
    for dup in (0.96, 0.985, 2.0):
        r = run(dup, cap)
        print("cap=%-4d dup=%-5s 库=%3d 正确=%3d 串货=%d 拒识=%2d 准确率=%.1f%% 未知放行=%d  %s"
              % (cap, dup, r["n"], r["c"], r["w"], r["rj"], r["acc"], r["unk"], r["stat"]))
    print()
