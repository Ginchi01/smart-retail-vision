"""稳健性检查：只用每 SKU 的一半样本训头，看准确率掉多少（避免“刚好拟合 224 条”的假象）。"""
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
Q, Y = z["q"], list(z["y"])
UNK_REAL = [(fn, u) for fn, u in UNKS if "huaxi" not in fn]

rng = np.random.default_rng(7)
keep = []
for s in sorted(set(IDS)):
    idx = [i for i, v in enumerate(IDS) if v == s]
    rng.shuffle(idx)
    keep.extend(idx[: max(3, len(idx) // 2)])
sub = MAT[keep]
sub_ids = [IDS[i] for i in keep]


def train(mat, ids, lam=1.0):
    classes = sorted(set(ids))
    Y = np.zeros((len(ids), len(classes)))
    for i, s in enumerate(ids):
        Y[i, classes.index(s)] = 1.0
    A = np.linalg.solve(mat @ mat.T + lam * np.eye(len(ids)), Y)
    return A, classes


def head(x, A, classes):
    hs = (sub @ x) @ A if False else None
    hs = (mat_use @ x) @ A
    o = np.argsort(-hs)
    return classes[o[0]], float(hs[o[0]]), float(hs[o[0]] - hs[o[1]])


def knn(x, mat, ids):
    sc = sorted(score_map(x, mat, ids, "max").items(), key=lambda kv: -kv[1])
    s1, v1 = sc[0]
    v2 = sc[1][1]
    return s1, v1, v2, (v1 >= 0.62 and v1 - v2 >= 0.03)


mat_use = sub
A, classes = train(sub, sub_ids)
acc_head = np.mean([head(q, A, classes)[0] == y for q, y in zip(Q, Y)])
print("只用一半样本训头：闭集准确率 %.1f%%（对比全量 99.8%%）" % (100 * acc_head))

c = w = r = rescued = 0
for q, y in zip(Q, Y):
    s1, v1, v2, ok = knn(q, sub, sub_ids)
    if not ok:
        hl, hc, hm = head(q, A, classes)
        if hl == s1 and hc >= 0.20 and hm >= 0.08:
            ok = True
            rescued += 1
    if ok:
        c += 1 if s1 == y else 0
        w += 0 if s1 == y else 1
    else:
        r += 1
print("半量头 + 半量 kNN：正确=%d 串货=%d 拒识=%d 准确率=%.1f%%（头救回 %d）"
      % (c, w, r, 100 * c / len(Y), rescued))

up = 0
for _, u in UNK_REAL:
    s1, v1, v2, ok = knn(u, sub, sub_ids)
    if not ok:
        hl, hc, hm = head(u, A, classes)
        if hl == s1 and hc >= 0.20 and hm >= 0.08:
            ok = True
    up += 1 if ok else 0
print("半量库下目录外误放行 =", up)
