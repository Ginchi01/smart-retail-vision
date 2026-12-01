"""PCA 降维/白化后的余弦检索：看能不能把噪声维压掉、又不把未知放进来。"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from _exp_scoring import CACHE, load_db  # noqa: E402
from _exp_upload import UNKS  # noqa: E402

MAT, IDS = load_db()
z = np.load(CACHE)
Q, Y = z["q"], list(z["y"])
UNK = np.stack([u for fn, u in UNKS if "huaxi" not in fn])
CLASSES = sorted(set(IDS))
Yoh = np.zeros((len(IDS), len(CLASSES)), np.float32)
for i, s in enumerate(IDS):
    Yoh[i, CLASSES.index(s)] = 1


def norm(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


mu = MAT.mean(0)
U, s, Vt = np.linalg.svd(MAT - mu, full_matrices=False)
A = np.linalg.solve(MAT @ MAT.T + np.eye(len(IDS)), Yoh)


def project(X, k, white):
    P = Vt[:k].T
    Z = (X - mu) @ P
    if white:
        Z = Z / (s[:k] / np.sqrt(len(IDS)) + 1e-6)
    return norm(Z)


def sku_scores(X, M, ids):
    S = norm(X) @ norm(M).T
    out = np.full((X.shape[0], len(CLASSES)), -1.0)
    for j, c in enumerate(CLASSES):
        sel = np.array([i for i, s in enumerate(ids) if s == c])
        out[:, j] = S[:, sel].max(1)
    return out


def run(k, white, thr, m=0.03, head=True):
    Qp, Mp, Up = project(Q, k, white), project(MAT, k, white), project(UNK, k, white)
    Sq, Su = sku_scores(Qp, Mp, IDS), sku_scores(Up, Mp, IDS)
    top, v1 = Sq.argmax(1), Sq.max(1)
    v2 = np.sort(Sq, 1)[:, -2]
    ok = (v1 >= thr) & (v1 - v2 >= m)
    resc = 0
    if head:
        A2 = np.linalg.solve(Mp @ Mp.T + np.eye(len(IDS)), Yoh)
        Hq = (Qp @ Mp.T) @ A2
        ht, h1 = Hq.argmax(1), Hq.max(1)
        hm = h1 - np.sort(Hq, 1)[:, -2]
        r = (~ok) & (v1 >= 0.45) & (ht == top) & (h1 >= 0.20) & (hm >= 0.08)
        ok |= r
        resc = int(r.sum())
    good = sum(1 for a, t, y in zip(ok, top, Y) if a and CLASSES[t] == y)
    bad = sum(1 for a, t, y in zip(ok, top, Y) if a and CLASSES[t] != y)
    oku = ((Su.max(1) >= thr) & (Su.max(1) - np.sort(Su, 1)[:, -2] >= m)).sum()
    print("pca k=%-4d white=%-5s thr=%.2f 正确=%d 串货=%d 拒识=%d 准确率=%.1f%% 未知=%d 头救回=%d"
          % (k, white, thr, good, bad, int((~ok).sum()), 100 * good / len(Y), int(oku), resc))
    return good


for k in (32, 64, 128, 256):
    for white in (False, True):
        for thr in (0.55, 0.60, 0.62):
            run(k, white, thr)
