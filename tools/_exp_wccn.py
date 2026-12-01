"""精细化实验：类内白化(WCCN) / 类心融合 / 阈值扫，看能否把剩下 3 条拒识救回且未知不放行。

只读缓存 dataset\_exp_q.npz，秒级出结果。
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from _exp_scoring import CACHE, load_db  # noqa: E402
from _exp_upload import UNKS, score_map  # noqa: E402

MAT, IDS = load_db()
z = np.load(CACHE)
Q, Y = z["q"], list(z["y"])
UNK_REAL = [u for fn, u in UNKS if "huaxi" not in fn]
CLASSES = sorted(set(IDS))

# 类内散布（中心化后）
N = len(IDS)
Yoh = np.zeros((N, len(CLASSES)), np.float32)
for i, s in enumerate(IDS):
    Yoh[i, CLASSES.index(s)] = 1
cnt = Yoh.sum(0, keepdims=True)
cent = (Yoh.T @ MAT) / cnt.T
resid = MAT - (Yoh @ cent)
D = resid


def build_whiten(lam):
    K = D @ D.T                      # n*n
    U, s, _ = np.linalg.svd(K)
    s = np.maximum(s, 1e-9)
    A = U @ np.diag(1.0 / (s * s + lam)) @ U.T
    EDT = D.T @ A                    # d*n
    def f(X):
        Z = X @ D.T                  # m*n
        Y2 = Z @ A.T                 # m*n
        Xw = X / np.sqrt(lam) + (1.0 - 1.0 / np.sqrt(lam)) * (Y2 @ D)
        n = np.linalg.norm(Xw, axis=1, keepdims=True)
        return Xw / (n + 1e-9)
    return f


def norm(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def sku_scores(X, M, ids):
    """每个 SKU 的全库最高分"""
    S = norm(X) @ norm(M).T
    out = np.full((X.shape[0], len(CLASSES)), -1.0)
    for j, c in enumerate(CLASSES):
        sel = np.array([i for i, s in enumerate(ids) if s == c])
        out[:, j] = S[:, sel].max(1)
    return out


def evaluate(S, thr, margin, label=""):
    """S: (m, C) 每 SKU 全库最高分；返回 正确/拒识/错误"""
    top = S.argmax(1)
    v1 = S.max(1)
    order = np.argsort(-S, 1)
    v2 = S[np.arange(len(S)), order[:, 1]]
    ok = (v1 >= thr) & (v1 - v2 >= margin)
    pred = [CLASSES[t] for t in top]
    res = {"ok": ok, "pred": pred, "v1": v1, "v2": v2}
    return res


def report(name, Sq, Su, thr, margin):
    rq = evaluate(Sq, thr, margin)
    ru = evaluate(Su, thr, margin)
    good = sum(1 for o, p, y in zip(rq["ok"], rq["pred"], Y) if o and p == y)
    wrong = sum(1 for o, p, y in zip(rq["ok"], rq["pred"], Y) if o and p != y)
    rej = sum(1 for o in rq["ok"] if not o)
    unk = int(ru["ok"].sum())
    print("%-26s thr=%.2f 正确=%d 错误=%d 拒识=%d 准确率=%.1f%% 未知放行=%d/%d"
          % (name, thr, good, wrong, rej, 100 * good / len(Y), unk, len(UNK_REAL)))


print("baseline pure kNN")
Sq = sku_scores(Q, MAT, IDS)
Su = sku_scores(np.stack(UNK_REAL), MAT, IDS)
report("raw 0.62/0.03", Sq, Su, 0.62, 0.03)

# 1) 类心融合分：best = max(sample, centroid) 或加权
Cen = np.zeros((len(CLASSES), MAT.shape[1]), np.float32)
for j, c in enumerate(CLASSES):
    sel = np.array([i for i, s in enumerate(IDS) if s == c])
    Cen[j] = norm(MAT[sel]).mean(0)
Cen = norm(Cen)
Sc_q = norm(Q) @ Cen.T
Sc_u = norm(np.stack(UNK_REAL)) @ Cen.T
for w in (0.2, 0.35, 0.5):
    Fq = (1 - w) * Sq + w * Sc_q
    Fu = (1 - w) * Su + w * Sc_u
    for thr in (0.60, 0.62, 0.64):
        report("centroid w=%.2f" % w, Fq, Fu, thr, 0.03)

# 2) WCCN 白化
for lam in (0.05, 0.2, 1.0, 4.0):
    wf = build_whiten(lam)
    Qw, Mw, Uw = wf(Q), wf(MAT), wf(np.stack(UNK_REAL))
    Sq2 = sku_scores(Qw, Mw, IDS)
    Su2 = sku_scores(Uw, Mw, IDS)
    for thr in (0.60, 0.65, 0.70, 0.75):
        report("wccn lam=%.2f" % lam, Sq2, Su2, thr, 0.03)
