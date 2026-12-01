"""混合判据：kNN 照旧；kNN 判不出时才让线性头“决胜”（要求 top1 一致 + 头 margin 够大）。"""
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
classes = sorted(set(IDS))
idx_cls = {c: i for i, c in enumerate(classes)}
Ytr = np.zeros((len(IDS), len(classes)), np.float32)
for i, s in enumerate(IDS):
    Ytr[i, idx_cls[s]] = 1.0


def train(lam):
    A = np.linalg.solve(MAT @ MAT.T + lam * np.eye(len(IDS)), Ytr)
    return MAT.T @ A


def head_scores(x, W):
    s = x @ W
    o = np.argsort(-s)
    return classes[o[0]], float(s[o[0]]), float(s[o[0]] - s[o[1]])


def knn(x, thr=0.62, mg=0.03):
    sc = sorted(score_map(x, MAT, IDS, "max").items(), key=lambda kv: -kv[1])
    s1, v1 = sc[0]
    v2 = sc[1][1]
    return s1, v1, v2, (v1 >= thr and v1 - v2 >= mg)


def evaluate(lam, hconf, hmargin, tag):
    W = train(lam)
    c = w = r = 0
    rescued = 0
    for q, y in zip(Q, Y):
        s1, v1, v2, ok = knn(q)
        if not ok:
            hl, hc, hm = head_scores(q, W)
            if hl == s1 and hc >= hconf and hm >= hmargin:
                ok = True
                rescued += 1
        if ok:
            c += 1 if s1 == y else 0
            w += 0 if s1 == y else 1
        else:
            r += 1
    up = 0
    for _, u in UNK_REAL:
        s1, v1, v2, ok = knn(u)
        if not ok:
            hl, hc, hm = head_scores(u, W)
            if hl == s1 and hc >= hconf and hm >= hmargin:
                ok = True
        up += 1 if ok else 0
    print("%-38s 正确=%3d 串货=%d 拒识=%2d 准确率=%5.1f%% 未知放行=%d 头救回=%d"
          % (tag, c, w, r, 100.0 * c / (len(Y) + MISS), up, rescued))


print("基线 445 正确 / 0 串货 / 16 拒识 / 0 未知放行 = 96.1%\n")
for lam in (1.0, 2.0, 4.0):
    for hc, hm in ((0.20, 0.06), (0.20, 0.08), (0.20, 0.10), (0.25, 0.08), (0.30, 0.08)):
        evaluate(lam, hc, hm, "lam=%.1f head_conf>=%.2f margin>=%.2f" % (lam, hc, hm))
