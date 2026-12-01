"""强化实验：查询扩展(QE)、库内离群样本剔除、同 SKU 一致性校验，对准确率与未知放行的影响。"""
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

THR, MARGIN = 0.62, 0.03


def decide(sc):
    o = sorted(sc.items(), key=lambda kv: -kv[1])
    s1, v1 = o[0]
    v2 = o[1][1] if len(o) > 1 else 0.0
    return (v1 >= THR and v1 - v2 >= MARGIN), s1, v1, v2


def run(mat, ids, qe_alpha=0.0, top1row=None, consistency=0.0, tag=""):
    c = w = r = 0
    for q, y in zip(Q, Y):
        qq = q
        if qe_alpha > 0:
            sims = mat @ q
            j = int(np.argmax(sims))
            qq = q + qe_alpha * mat[j]
            qq = qq / (np.linalg.norm(qq) + 1e-8)
        sc = score_map(qq, mat, ids, "max")
        ok, s1, v1, v2 = decide(sc)
        if consistency > 0 and ok:
            # 同一 SKU 第二高的样本也要跟第一名接近，否则说明只是“碰巧有一张很像”
            same = np.sort(mat[[i for i, s in enumerate(ids) if s == s1]] @ qq)[::-1]
            if len(same) < 2 or same[1] < v1 - consistency:
                ok = False
        if ok:
            c += 1 if s1 == y else 0
            w += 0 if s1 == y else 1
        else:
            r += 1
    up = 0
    for _, u in UNK_REAL:
        qq = u
        if qe_alpha > 0:
            sims = mat @ u
            j = int(np.argmax(sims))
            qq = u + qe_alpha * mat[j]
            qq = qq / (np.linalg.norm(qq) + 1e-8)
        sc = score_map(qq, mat, ids, "max")
        ok, s1, v1, v2 = decide(sc)
        if consistency > 0 and ok:
            same = np.sort(mat[[i for i, s in enumerate(ids) if s == s1]] @ qq)[::-1]
            if len(same) < 2 or same[1] < v1 - consistency:
                ok = False
        up += 1 if ok else 0
    print("%-34s 正确=%3d 串货=%d 拒识=%2d 准确率=%5.1f%% 未知放行=%d" % (
        tag, c, w, r, 100.0 * c / (len(Y) + MISS), up))
    return c, w, r, up


print("基线（0.62 / 0.03）")
run(MAT, IDS, tag="baseline")

print("\n查询扩展 QE：q' = q + a * 最近邻样本（再做一次检索）")
for a in (0.15, 0.3, 0.45, 0.6):
    run(MAT, IDS, qe_alpha=a, tag="QE a=%.2f" % a)

print("\n库内离群剔除：丢掉与本 SKU 质心相似度 < t 的样本")
for t in (0.50, 0.58, 0.66):
    keep = []
    for s in sorted(set(IDS)):
        idx = [i for i, v in enumerate(IDS) if v == s]
        sub = MAT[idx]
        cent = sub.mean(axis=0)
        cent /= np.linalg.norm(cent) + 1e-8
        cos = sub @ cent
        sel = [idx[k] for k in range(len(idx)) if cos[k] >= t]
        if len(sel) < 3:
            sel = [idx[k] for k in range(len(idx)) if cos[k] >= t] or idx[:3]
            if len(sel) < 3:
                sel = idx[:3]
        keep.extend(sel)
    mat2, ids2 = MAT[keep], [IDS[i] for i in keep]
    run(mat2, ids2, tag="prune t=%.2f (库%d条)" % (t, len(keep)))

print("\n同 SKU 一致性校验：第二名样本需不低于第一名 delta")
for d in (0.05, 0.10, 0.15):
    run(MAT, IDS, consistency=d, tag="consistency delta=%.2f" % d)
