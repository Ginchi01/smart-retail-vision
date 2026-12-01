"""轻量分类头（岭回归 one-hot，对偶形式，224 样本可闭式求解）：只在 top1/top2 分不开时做决胜。"""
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

classes = sorted(set(IDS))
idx_cls = {c: i for i, c in enumerate(classes)}
Ytr = np.zeros((len(IDS), len(classes)), np.float32)
for i, s in enumerate(IDS):
    Ytr[i, idx_cls[s]] = 1.0


def fit_ridge(lam):
    K = MAT @ MAT.T
    A = np.linalg.solve(K + lam * np.eye(len(IDS)), Ytr)
    return MAT.T @ A          # (7552, 28)


def knn_gate(q):
    sc = sorted(score_map(q, MAT, IDS, "max").items(), key=lambda kv: -kv[1])
    s1, v1 = sc[0]
    v2 = sc[1][1]
    return s1, v1, v2, (v1 >= 0.62 and v1 - v2 >= 0.03)


for lam in (0.5, 2.0, 8.0):
    W = fit_ridge(lam)
    pred = np.array(classes)[np.argmax(Q @ W, axis=1)]
    acc = (pred == np.array(Y)).mean()
    rej = [i for i, q in enumerate(Q) if not knn_gate(q)[3]]
    right = sum(1 for i in rej if pred[i] == Y[i])
    print("lam=%.1f 分类头闭集准确率 %.1f%%；拒识 %d 条中分类头选对 %d 条" % (lam, 100 * acc, len(rej), right))
    if lam != 2.0:
        continue
    print("  明细（只列 kNN 判不出的）：")
    for i in rej:
        s1, v1, v2, ok = knn_gate(Q[i])
        print("    idx=%3d 真值=%-7s kNN=%-7s 分类头=%-7s %s" % (
            i, Y[i], s1, pred[i], "OK" if pred[i] == Y[i] else "WRONG"))
    print("  目录外：")
    for fn, u in UNK_REAL:
        s1, v1, v2, ok = knn_gate(u)
        p = classes[int(np.argmax(u @ W))]
        m = float(np.max(u @ W))
        print("    %-22s kNN=%s/%.3f  分类头=%s score=%.3f" % (fn[:20], s1, v1, p, m))
