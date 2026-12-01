"""按特征段重新融合：前 7168 维语义（含 6 个网格块），后 384 维颜色。
现库是 [sem, 0.45*col] 整体 L2；拆开后可按段加权再算相似度，扫 (w_sem, w_col)。
"""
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
D = 7168


def norm(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


sem_db, col_db = norm(MAT[:, :D]), norm(MAT[:, D:] * (1 / 0.45))
sem_q, col_q = norm(Q[:, :D]), norm(Q[:, D:] * (1 / 0.45))
sem_u, col_u = norm(UNK[:, :D]), norm(UNK[:, D:] * (1 / 0.45))


def sku_scores(Xs, Xc, wc):
    S = (1 - wc) * (Xs @ sem_db.T) + wc * (Xc @ col_db.T)
    out = np.full((len(Xs), len(CLASSES)), -1.0)
    for j, c in enumerate(CLASSES):
        sel = np.array([i for i, s in enumerate(IDS) if s == c])
        out[:, j] = S[:, sel].max(1)
    return out


Yoh = np.zeros((len(IDS), len(CLASSES)), np.float32)
for i, s in enumerate(IDS):
    Yoh[i, CLASSES.index(s)] = 1


def head(mat, ids, lam=1.0):
    return np.linalg.solve(mat @ mat.T + lam * np.eye(len(ids)), Yoh)


def run(wc, thr, use_head=True, hm=0.08):
    Sq = sku_scores(sem_q, col_q, wc)
    Su = sku_scores(sem_u, col_u, wc)
    top, v1 = Sq.argmax(1), Sq.max(1)
    v2 = np.sort(Sq, 1)[:, -2]
    ok = (v1 >= thr) & (v1 - v2 >= 0.03)
    # 头用同权重拼出的特征：直接在融合分空间做线性头（用库内融合相似矩阵）
    if use_head:
        Sdb = sku_scores(sem_db, col_db, wc)  # 不是库内相似矩阵，跳过
        okh = ok
    good = sum(1 for a, t, y in zip(ok, top, Y) if a and CLASSES[t] == y)
    bad = sum(1 for a, t, y in zip(ok, top, Y) if a and CLASSES[t] != y)
    u1, u2 = Su.max(1), np.sort(Su, 1)[:, -2]
    unk = int(((u1 >= thr) & (u1 - u2 >= 0.03)).sum())
    print("w_col=%.2f thr=%.2f 正确=%d 串货=%d 拒识=%d 准确率=%.1f%% 未知=%d"
          % (wc, thr, good, bad, int((~ok).sum()), 100 * good / len(Y), unk))


print("baseline col 权重 0.45 已被库内 L2 吃掉，这里重扫：")
for wc in (0.25, 0.35, 0.45, 0.55, 0.65, 0.75):
    for thr in (0.60, 0.62, 0.64):
        run(wc, thr)
