"""Maha/白化细化实验：
1) 全库：raw vs WCCN(Sw^-1/2) vs Mahalanobis(Sw^-1)，阈值扫，看未知放行与 margin；
2) 加样本仿真：一半实拍强行入库（最坏情况）/ 按 0.985 门控入库，剩下一半当测试。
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


def class_resid(M, ids):
    Yoh = np.zeros((len(ids), len(CLASSES)), np.float32)
    for i, s in enumerate(ids):
        Yoh[i, CLASSES.index(s)] = 1
    cen = (Yoh.T @ M) / Yoh.sum(0, keepdims=True).T
    return M - Yoh @ cen


def make_transform(M, ids, lam, power):
    D = class_resid(norm(M.copy()), ids)
    U, s, _ = np.linalg.svd(D @ D.T)
    s = np.maximum(s, 1e-9)
    coef = 1.0 / (s * s + lam)
    if power == 0.5:
        coef = np.sqrt(coef)
    A = U @ np.diag(coef) @ U.T
    def f(X):
        Z = X @ D.T
        return norm(X / np.sqrt(lam) + (1.0 - 1.0 / np.sqrt(lam)) * ((Z @ A.T) @ D)) if power == 0.5 \
            else norm(X / np.sqrt(lam) + ((Z @ A.T) @ D))
    return f


def sku_scores(X, M, ids):
    S = norm(X) @ norm(M).T
    out = np.full((X.shape[0], len(CLASSES)), -1.0)
    for j, c in enumerate(CLASSES):
        sel = np.array([i for i, s in enumerate(ids) if s == c])
        out[:, j] = S[:, sel].max(1)
    return out


def stats(S, thr, margin):
    top = S.argmax(1)
    v1 = S.max(1)
    o = np.argsort(-S, 1)
    v2 = S[np.arange(len(S)), o[:, 1]]
    return top, v1, v2, (v1 >= thr) & (v1 - v2 >= margin)


def eval_q(S, thr=0.62, margin=0.03):
    top, v1, v2, ok = stats(S, thr, margin)
    good = sum(1 for a, t, y in zip(ok, top, Y) if a and CLASSES[t] == y)
    bad = sum(1 for a, t, y in zip(ok, top, Y) if a and CLASSES[t] != y)
    return good, bad, int((~ok).sum())


def eval_u(S, thr=0.62, margin=0.03):
    _, v1, _, ok = stats(S, thr, margin)
    return int(ok.sum()), float(v1.max()), float((v1 - np.sort(S, 1)[:, -2]).max())


def split_add(seed=3, gated=True):
    rng = np.random.default_rng(seed)
    up, te = [], []
    for c in CLASSES:
        idx = list(rng.permutation([i for i, s in enumerate(IDS) if s == c]))
        h = len(idx) // 2
        up += idx[:h]
        te += idx[h:]
    mat, ids = norm(MAT.copy()), list(IDS)
    added = 0
    for i in up:
        x, c = mat[i], IDS[i]
        same = [j for j, s in enumerate(ids) if s == c]
        other = [j for j, s in enumerate(ids) if s != c]
        if gated:
            if same and float((mat[same] @ x).max()) >= 0.985:
                continue
            if other and float((mat[other] @ x).max()) >= 0.985:
                continue
        if len(same) >= 12:
            continue
        mat, ids, added = np.vstack([mat, x[None]]), ids + [c], added + 1
    return mat, ids, te, added


print("=== 全库（224 条）===")
for power in (None, 0.5, 1.0):
    for lam in (0.1, 0.2, 0.5):
        if power is None:
            f = norm
            tag = "raw"
            lam_use = 1
        else:
            f = make_transform(MAT, IDS, lam, power)
            tag = "wccn(1/2) " if power == 0.5 else "maha(1)  "
            lam_use = lam
        Mw, Qw, Uw = f(MAT), f(Q), f(UNK)
        Sq, Su = sku_scores(Qw, Mw, IDS), sku_scores(Uw, Mw, IDS)
        for thr in (0.58, 0.60, 0.62, 0.64, 0.66):
            g, b, r = eval_q(Sq, thr)
            u, umax, umar = eval_u(Su, thr)
            print("%s lam=%.1f thr=%.2f 正确=%d 串货=%d 拒识=%d 准确率=%.1f%% 未知=%d(最大分%.3f,最大margin%.3f)"
                  % (tag, lam_use, thr, g, b, r, 100 * g / len(Y), u, umax, umar))

print("=== 加样本仿真 ===")
for gated in (False, True):
    mat, ids, te, added = split_add(gated=gated)
    print("-- gated=%s 入库 +%d 条，总 %d 条 / %d SKU；测试 %d 条" % (gated, added, len(ids), len(set(ids)), len(te)))
    Qte, Yte = Q[te], [Y[i] for i in te]
    for power in (None, 0.5, 1.0):
        for lam in (0.2, 0.5):
            if power is None:
                f, tag = norm, "raw"
            else:
                f = make_transform(mat, ids, lam, power)
                tag = "wccn" if power == 0.5 else "maha"
            Mw, Qw, Uw = f(mat), f(Qte), f(UNK)
            for thr in (0.60, 0.62):
                S = sku_scores(Qw, Mw, ids)
                g = 0
                b = 0
                r = 0
                for row, y in zip(S, Yte):
                    t = CLASSES[int(row.argmax())]
                    v = row.max()
                    v2 = np.sort(row)[-2]
                    if v >= thr and v - v2 >= 0.03:
                        g += 1 if t == y else 0
                        b += 0 if t == y else 1
                    else:
                        r += 1
                Sunk = sku_scores(Uw, Mw, ids)
                u = int(((Sunk.max(1) >= thr) & (Sunk.max(1) - np.sort(Sunk, 1)[:, -2] >= 0.03)).sum())
                print("  %s lam=%.1f thr=%.2f 正确=%d 串货=%d 拒识=%d 准确率=%.1f%% 未知=%d"
                      % (tag, lam, thr, g, b, r, 100 * g / len(Yte), u))
