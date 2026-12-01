"""再试几种便宜的"精细化"打分：
1) 类内相对相似度 (cos-μ_s)/(1-μ_s)；2) z-score (cos-μ_s)/σ_s；
3) WCCN 只做"救回"，要求白化 margin 很大（未知 margin 都 ≤0.022，留足安全垫）。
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


def norm(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def sku_mat(M, ids):
    S = norm(M) @ norm(M).T
    out = np.full((len(CLASSES), len(CLASSES)), np.nan)
    for a, ca in enumerate(CLASSES):
        for b, cb in enumerate(CLASSES):
            ia = [i for i, s in enumerate(ids) if s == ca]
            ib = [i for i, s in enumerate(ids) if s == cb]
            if a == b and len(ia) > 1:
                sub = S[np.ix_(ia, ia)]
                out[a, a] = (sub.sum() - len(ia)) / (len(ia) * (len(ia) - 1))
    return out


def scores(X, mode):
    S = norm(X) @ norm(MAT).T
    out = np.full((X.shape[0], len(CLASSES)), -1.0)
    for j, c in enumerate(CLASSES):
        sel = np.array([i for i, s in enumerate(IDS) if s == c])
        raw = S[:, sel]
        mx = raw.max(1)
        if mode == "raw":
            out[:, j] = mx
        else:
            mu = MU[j]
            sd = SD[j]
            out[:, j] = (mx - mu) / (1 - mu) if mode == "rel" else (mx - mu) / sd
    return out


# 类内统计
Sdb = norm(MAT) @ norm(MAT).T
MU = np.zeros(len(CLASSES))
SD = np.zeros(len(CLASSES))
for j, c in enumerate(CLASSES):
    sel = np.array([i for i, s in enumerate(IDS) if s == c])
    sub = Sdb[np.ix_(sel, sel)]
    off = sub[~np.eye(len(sel), dtype=bool)]
    MU[j] = off.mean()
    SD[j] = off.std() + 1e-6


def run(mode, thr, margin=0.03):
    Sq = scores(Q, mode)
    Su = scores(UNK, mode)
    top = Sq.argmax(1)
    v1 = Sq.max(1)
    v2 = np.sort(Sq, 1)[:, -2]
    ok = (v1 >= thr) & (v1 - v2 >= margin)
    good = sum(1 for a, t, y in zip(ok, top, Y) if a and CLASSES[t] == y)
    bad = sum(1 for a, t, y in zip(ok, top, Y) if a and CLASSES[t] != y)
    u1 = Su.max(1)
    u2 = np.sort(Su, 1)[:, -2]
    unk = int(((u1 >= thr) & (u1 - u2 >= margin)).sum())
    print("%-10s thr=%.2f 正确=%d 串货=%d 拒识=%d 准确率=%.1f%% 未知=%d (未知最大分%.3f margin%.3f)"
          % (mode, thr, good, bad, int((~ok).sum()), 100 * good / len(Y), unk, u1.max(), (u1 - u2).max()))


for mode in ("raw", "rel", "z"):
    for thr in (0.55, 0.60, 0.65, 0.70, 0.75):
        run(mode, thr)

# WCCN 救回：白化 margin 要求 ≥0.10
def wccn_fit(M, ids, lam):
    Yoh = np.zeros((len(ids), len(CLASSES)), np.float32)
    for i, s in enumerate(ids):
        Yoh[i, CLASSES.index(s)] = 1
    D = norm(M) - Yoh @ ((Yoh.T @ norm(M)) / Yoh.sum(0, keepdims=True).T)
    U, s, _ = np.linalg.svd(D @ D.T)
    s = np.maximum(s, 1e-9)
    A = U @ np.diag(1.0 / np.sqrt(s * s + lam)) @ U.T
    return lambda X: norm(X / np.sqrt(lam) + (1 - 1 / np.sqrt(lam)) * ((X @ D.T @ A.T) @ D))


f = wccn_fit(MAT, IDS, 0.1)
Qw, Mw, Uw = f(Q), f(MAT), f(UNK)
Swq = np.full((len(Q), len(CLASSES)), -1.0)
S = norm(Qw) @ norm(Mw).T
for j, c in enumerate(CLASSES):
    sel = np.array([i for i, s in enumerate(IDS) if s == c])
    Swq[:, j] = S[:, sel].max(1)
Swu = np.full((len(UNK), len(CLASSES)), -1.0)
S2 = norm(Uw) @ norm(Mw).T
for j, c in enumerate(CLASSES):
    sel = np.array([i for i, s in enumerate(IDS) if s == c])
    Swu[:, j] = S2[:, sel].max(1)

Sraw = scores(Q, "raw")
Sunk = scores(UNK, "raw")
raw_ok = (Sraw.max(1) >= 0.62) & (Sraw.max(1) - np.sort(Sraw, 1)[:, -2] >= 0.03)
white_ok = (Swq.max(1) >= 0.60) & (Swq.max(1) - np.sort(Swq, 1)[:, -2] >= 0.10)
u_raw = (Sunk.max(1) >= 0.62) & (Sunk.max(1) - np.sort(Sunk, 1)[:, -2] >= 0.03)
u_white = (Swu.max(1) >= 0.60) & (Swu.max(1) - np.sort(Swu, 1)[:, -2] >= 0.10)
comb = raw_ok | white_ok
topc = np.where(white_ok, Swq.argmax(1), Sraw.argmax(1))
good = sum(1 for a, t, y in zip(comb, topc, Y) if a and CLASSES[t] == y)
bad = sum(1 for a, t, y in zip(comb, topc, Y) if a and CLASSES[t] != y)
print("comb raw∪white(0.60,m0.10) 正确=%d 串货=%d 拒识=%d 准确率=%.1f%% 未知放行=%d"
      % (good, bad, int((~comb).sum()), 100 * good / len(Y), int((u_raw | u_white).sum())))
