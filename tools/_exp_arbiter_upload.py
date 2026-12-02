"""仲裁规则在"用户加样本"后的稳定性：每个 SKU 抽一半实拍按线上门控入库，剩余一半当测试，
头用新库重训，跑仲裁规则（含目录外 10 张）。多个随机种子。"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from _exp_scoring import CACHE, load_db  # noqa: E402
from _exp_upload import UNKS  # noqa: E402

MAT0, IDS0 = load_db()
z = np.load(CACHE)
Q, Y = z["q"], list(z["y"])
UNK = np.stack([u for fn, u in UNKS if "huaxi" not in fn])
CLASSES = sorted(set(IDS0))


def norm(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def build(seed, cap=12, dup=0.96):
    rng = np.random.default_rng(seed)
    mat, ids = norm(MAT0.copy()), list(IDS0)
    up, te = [], []
    for c in CLASSES:
        idx = list(rng.permutation([i for i, s in enumerate(IDS0) if s == c]))
        h = len(idx) // 2
        up += idx[:h]
        te += idx[h:]
    for i in up:
        x, c = mat[i], IDS0[i]
        same = [j for j, s in enumerate(ids) if s == c]
        other = [j for j, s in enumerate(ids) if s != c]
        if same and float((mat[same] @ x).max()) >= dup:
            continue
        if other and float((mat[other] @ x).max()) >= dup:
            continue
        if len(same) >= cap:
            # 换掉最冗余的那条：与该 SKU 其他样本平均相似度最高的
            best, bi = None, -2
            for j in same:
                rest = [k for k in same if k != j]
                v = float((mat[rest] @ mat[j]).mean()) if rest else -2
                if v > bi:
                    bi, best = v, j
            if best is not None and bi > float((mat[same] @ x).max()):
                continue
            if best is not None:
                mat = np.delete(mat, best, 0)
                ids.pop(best)
        mat = np.vstack([mat, x[None]])
        ids.append(c)
    return norm(mat), ids, te


def head(mat, ids):
    cls = sorted(set(ids))
    Yoh = np.zeros((len(ids), len(cls)), np.float32)
    for i, s in enumerate(ids):
        Yoh[i, cls.index(s)] = 1
    A = np.linalg.solve(mat @ mat.T + np.eye(len(ids)), Yoh)
    return A, cls


def decide(S, H, cls, K=0.45, C=0.20, M=0.08, M2=0.10, near=0.02):
    v1, v2 = S.max(1), np.sort(S, 1)[:, -2]
    knn_top = S.argmax(1)
    ok = (v1 >= 0.62) & (v1 - v2 >= 0.03)
    ht, h1 = H.argmax(1), H.max(1)
    hm = h1 - np.sort(H, 1)[:, -2]
    r1 = (~ok) & (v1 >= K) & (ht == knn_top) & (h1 >= C) & (hm >= M)
    order = np.argsort(-S, 1)
    in_top2 = (ht == order[:, 0]) | (ht == order[:, 1])
    gap = np.take_along_axis(S, ht[:, None], 1)[:, 0]
    r2 = (~ok) & (~r1) & (v1 >= K) & in_top2 & (v1 - gap <= near) & (h1 >= 0.22) & (hm >= M2)
    ok = ok | r1 | r2
    final = np.where(r2, ht, knn_top)
    return ok, final


for seed in (3, 11, 29, 47):
    mat, ids, te = build(seed, dup=1.01)
    A, cls = head(mat, ids)
    Qte, Yte = Q[te], [Y[i] for i in te]
    S = (Qte @ mat.T)
    sk = np.full((len(Qte), len(cls)), -1.0)
    for j, c in enumerate(cls):
        sel = np.array([i for i, s in enumerate(ids) if s == c])
        sk[:, j] = S[:, sel].max(1)
    H = S @ A
    ok, final = decide(sk, H, cls)
    good = sum(1 for a, t, y in zip(ok, final, Yte) if a and cls[t] == y)
    bad = sum(1 for a, t, y in zip(ok, final, Yte) if a and cls[t] != y)
    # 未知
    Su = UNK @ mat.T
    sku = np.full((len(UNK), len(cls)), -1.0)
    for j, c in enumerate(cls):
        sel = np.array([i for i, s in enumerate(ids) if s == c])
        sku[:, j] = Su[:, sel].max(1)
    Hu = Su @ A
    oku, _ = decide(sku, Hu, cls)
    print("seed=%d 库 %d 条：正确=%d 串货=%d 拒识=%d 准确率=%.1f%% 未知放行=%d/%d"
          % (seed, len(ids), good, bad, int((~ok).sum()), 100 * good / len(Yte),
             int(oku.sum()), len(UNK)))

