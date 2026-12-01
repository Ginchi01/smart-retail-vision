"""真实场景仿真：一半实拍样本按线上门控入库（同角 0.96 拒、跨 SKU 0.96 拒、每 SKU 12 条），
另一半当测试集，对比「原始余弦 kNN」与「类内白化(WCCN) kNN」，并盯目录外 10 张是否误放行。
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


def build_db(seed=3, dup=0.96, cap=12):
    rng = np.random.default_rng(seed)
    up_idx, te_idx = [], []
    for c in CLASSES:
        idx = [i for i, s in enumerate(IDS) if s == c]
        idx = list(rng.permutation(idx))
        half = len(idx) // 2
        up_idx += idx[:half]
        te_idx += idx[half:]
    mat = norm(MAT.copy())
    ids = list(IDS)
    for i in up_idx:
        x, c = mat[i], IDS[i]
        same = [j for j, s in enumerate(ids) if s == c]
        other = [j for j, s in enumerate(ids) if s != c]
        if same and float((mat[same] @ x).max()) >= dup:
            continue
        if other and float((mat[other] @ x).max()) >= dup:
            continue
        if len(same) >= cap:
            continue
        mat = np.vstack([mat, x[None, :]])
        ids.append(c)
    return mat, ids, te_idx


def sku_scores(X, M, ids):
    S = norm(X) @ norm(M).T
    out = np.full((X.shape[0], len(CLASSES)), -1.0)
    for j, c in enumerate(CLASSES):
        sel = np.array([i for i, s in enumerate(ids) if s == c])
        out[:, j] = S[:, sel].max(1)
    return out


def rep(name, S, Ytrue, thr=0.62, margin=0.03):
    top = S.argmax(1)
    v1 = S.max(1)
    o = np.argsort(-S, 1)
    v2 = S[np.arange(len(S)), o[:, 1]]
    ok = (v1 >= thr) & (v1 - v2 >= margin)
    p = [CLASSES[t] for t in top]
    good = sum(1 for a, b, c in zip(ok, p, Ytrue) if a and b == c)
    bad = sum(1 for a, b, c in zip(ok, p, Ytrue) if a and b != c)
    unk = int(((S.max(1) >= thr) & (S.max(1) - np.sort(S, 1)[:, -2] >= margin)).sum())
    print("%-30s 正确=%d 串货=%d 拒识=%d 准确率=%.2f%% 未知放行=%d/%d"
          % (name, good, bad, int((~ok).sum()), 100.0 * good / len(Ytrue), unk, len(UNK)))
    return good, bad


def whiten_fn(M, ids, lam):
    Yoh = np.zeros((len(ids), len(CLASSES)), np.float32)
    for i, s in enumerate(ids):
        Yoh[i, CLASSES.index(s)] = 1
    cen = (Yoh.T @ M) / Yoh.sum(0, keepdims=True).T
    D = M - Yoh @ cen
    U, s, _ = np.linalg.svd(D @ D.T)
    s = np.maximum(s, 1e-9)
    A = U @ np.diag(1.0 / (s * s + lam)) @ U.T
    def f(X):
        Z = X @ D.T
        Y2 = Z @ A.T
        Xw = X / np.sqrt(lam) + (1.0 - 1.0 / np.sqrt(lam)) * (Y2 @ D)
        return norm(Xw)
    return f


mat, ids, te = build_db()
print("仿真库：%d 条 / %d SKU（资产 %d + 上传 %d）" % (len(ids), len(set(ids)), len(IDS), len(ids) - len(IDS)))
Qte, Yte = Q[te], [Y[i] for i in te]

rep("raw 0.62/0.03", sku_scores(Qte, mat, ids), Yte)
rep("raw 0.62 unknown", sku_scores(UNK, mat, ids), ["?"] * len(UNK))
for lam in (0.1, 0.2, 0.4):
    wf = whiten_fn(norm(mat.copy()), ids, lam)
    Mw, Qw, Uw = wf(norm(mat.copy())), wf(Qte), wf(UNK)
    for thr in (0.58, 0.60, 0.62, 0.65):
        rep("wccn lam=%.2f" % lam, sku_scores(Qw, Mw, ids), Yte, thr)
        rep("      └ unknown", sku_scores(Uw, Mw, ids), ["?"] * len(UNK), thr)
