"""近邻并列仲裁：头与 kNN 不一致时，若头的选择是 kNN 的第 2 名且分差很小（同一件被两个近重复 SKU 拉扯），
允许头改判——但要求头非常确定（margin ≥0.10，目录外最高只有 0.057）。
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
Yoh = np.zeros((len(IDS), len(CLASSES)), np.float32)
for i, s in enumerate(IDS):
    Yoh[i, CLASSES.index(s)] = 1
A = np.linalg.solve(MAT @ MAT.T + np.eye(len(IDS)), Yoh)


def both(X):
    S = X @ MAT.T
    sk = np.full((len(X), len(CLASSES)), -1.0)
    for j, c in enumerate(CLASSES):
        sel = np.array([i for i, s in enumerate(IDS) if s == c])
        sk[:, j] = S[:, sel].max(1)
    return sk, S @ A


def decide(S, H, K=0.45, C=0.20, M=0.08, near=0.05, M2=0.10):
    """返回 (通过, 最终 top 下标, 是否由头改判)"""
    v1, v2 = S.max(1), np.sort(S, 1)[:, -2]
    knn_top = S.argmax(1)
    ok = (v1 >= 0.62) & (v1 - v2 >= 0.03)
    ht, h1 = H.argmax(1), H.max(1)
    hm = h1 - np.sort(H, 1)[:, -2]
    final = knn_top.copy()
    # (a) 头与 kNN 一致 → 原规则
    r1 = (~ok) & (v1 >= K) & (ht == knn_top) & (h1 >= C) & (hm >= M)
    ok |= r1
    # (b) 头改判：头的选择是 kNN 前二且差距极小，且头非常确定
    order = np.argsort(-S, 1)
    in_top2 = (ht == order[:, 0]) | (ht == order[:, 1])
    gap = np.take_along_axis(S, ht[:, None], 1)[:, 0]
    r2 = (~ok) & (v1 >= K) & in_top2 & (v1 - gap <= near) & (h1 >= 0.22) & (hm >= M2)
    ok |= r2
    final = np.where(r2, ht, final)
    return ok, final, r1, r2


for M2 in (0.10, 0.12, 0.15):
    for near in (0.02, 0.05, 0.10):
        okq, topq, r1, r2 = decide(*both(Q)[:2], M2=M2, near=near)
        oku, topu, _, _ = decide(*both(UNK)[:2], M2=M2, near=near)
        good = sum(1 for a, t, y in zip(okq, topq, Y) if a and CLASSES[t] == y)
        bad = sum(1 for a, t, y in zip(okq, topq, Y) if a and CLASSES[t] != y)
        print("M2=%.2f near=%.2f 正确=%d 串货=%d 拒识=%d 准确率=%.1f%% 头一致救=%d 头改判救=%d 未知放行=%d"
              % (M2, near, good, bad, int((~okq).sum()), 100 * good / len(Y),
                 int(r1.sum()), int(r2.sum()), int(oku.sum())))
