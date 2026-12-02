"""二维门限扫描：kNN 的 margin_min 与「头允许介入的最低 kNN 分」随每类样本数自适应。

动机（实测）：
  基库 8 条/SKU：MIN_KNN=0.45 最好（460/461），调到 0.60 掉 5 条 —— 样本少时必须靠头补位；
  加样本 11.3 条/SKU：MIN_KNN 0.55~0.62 对真件零损失，但能挡住 0.5706 的康师傅香辣桶。
所以门槛应该跟着「每类样本数」走，而不是写死。
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))

import sqlite3  # noqa: E402

z = np.load(os.path.join(ROOT, "dataset", "_exp_q.npz"))
Q, Y = z["q"], np.array(list(z["y"]))
zz = np.load(os.path.join(ROOT, "dataset", "_exp_unk.npz"), allow_pickle=True)
UQ, UF_NAMES = zz["q"], list(zz["names"])

conn = sqlite3.connect(os.path.join(ROOT, "app", "data", "smartmarket.db"))
rows = conn.execute("SELECT sku_id, vec FROM feature").fetchall()
conn.close()
MAT = np.stack([np.frombuffer(r[1], np.float32) for r in rows])
IDS = [r[0] for r in rows]
CLASSES = sorted(set(IDS))


def head_of(mat, ids):
    Yoh = np.zeros((len(ids), len(CLASSES)), np.float32)
    for i, s in enumerate(ids):
        Yoh[i, CLASSES.index(s)] = 1
    return np.linalg.solve(mat @ mat.T + np.eye(len(ids)), Yoh)


def sku_max(S, ids):
    out = np.full((len(S), len(CLASSES)), -1.0, np.float32)
    for j, c in enumerate(CLASSES):
        sel = [i for i, s in enumerate(ids) if s == c]
        if sel:
            out[:, j] = S[:, sel].max(1)
    return out


def decide(S, SK, H, cnt_arr, margin_min, min_knn, arb_margin=0.10):
    n = S.shape[0]
    order = np.argsort(-SK, 1)
    top = order[:, 0]
    s1 = SK[np.arange(n), top]
    s2 = SK[np.arange(n), order[:, 1]]
    margin = s1 - s2
    ok = (s1 >= 0.62) & (margin >= margin_min)
    ht, h1 = H.argmax(1), H.max(1)
    hm = h1 - np.sort(H, 1)[:, -2]
    enough = cnt_arr[ht] >= 3
    low = (~ok) & (s1 >= min_knn) & enough
    r1 = low & (ht == top) & (h1 >= 0.20) & (hm >= 0.08)
    ok = ok | r1
    in_top2 = (ht == order[:, 0]) | (ht == order[:, 1])
    r2 = (~ok) & low & in_top2 & ((s1 - SK[np.arange(n), ht]) <= 0.02) & (h1 >= 0.22) & (hm >= arb_margin)
    ok = ok | r2
    final = np.where(r2, ht, top)
    return ok, final


def run(name, mat, ids, qs, ys, margin_min, min_knn):
    S = qs @ mat.T
    SK = sku_max(S, ids)
    A = head_of(mat, ids)
    H = S @ A
    cnt = {}
    for s in ids:
        cnt[s] = cnt.get(s, 0) + 1
    cnt_arr = np.array([cnt[c] for c in CLASSES])
    ok, fin = decide(S, SK, H, cnt_arr, margin_min, min_knn)
    good = int(sum(1 for a, t, y in zip(ok, fin, ys) if a and CLASSES[t] == y))
    bad = int(sum(1 for a, t, y in zip(ok, fin, ys) if a and CLASSES[t] != y))
    SU = UQ @ mat.T
    ok_u, fin_u = decide(SU, sku_max(SU, ids), SU @ A, cnt_arr, margin_min, min_knn)
    leak = [UF_NAMES[i] for i in range(len(UF_NAMES)) if ok_u[i]]
    return good, bad, len(ys) - good - bad, leak


def mk_scen(seed):
    rng = np.random.default_rng(seed)
    up, te = [], []
    for s in CLASSES:
        pos = np.where(Y == s)[0]
        rng.shuffle(pos)
        k = max(2, int(round(len(pos) * 0.30)))
        up.extend(pos[:k])
        te.extend(pos[k:])
    mat = np.vstack([MAT, Q[up]])
    ids = IDS + [Y[i] for i in up]
    keep, cnt = [], {}
    for i, s in enumerate(ids):
        cnt[s] = cnt.get(s, 0) + 1
        if cnt[s] <= 12:
            keep.append(i)
    return mat[keep], [ids[i] for i in keep], Q[te], [Y[i] for i in te]


SCEN = [("基库", MAT, IDS, Q, list(Y))]
for seed in (20261202, 3, 11, 29):
    m, i2, q2, y2 = mk_scen(seed)
    SCEN.append(("add%d" % seed, m, i2, q2, y2))

print("自适应公式：min_knn = 0.45 + 0.15*clip((每类样本数-8)/3.5, 0, 1)\n")
print("%-26s %-22s %s" % ("固定参数", "基库 460/461 目标", "加样本 4 种子（真件/串货/未知放行）"))
for margin_min in (0.03, 0.05, 0.06, 0.08):
    for min_knn in ("0.45", "0.50", "0.55", "自适应"):
        g, b, r, leak = run("base", *SCEN[0][1:], margin_min, 0.45 if min_knn == "自适应" else float(min_knn))
        head = "m%.2f knn%-6s 基库 %3d/461 串货%d 未放%d" % (margin_min, min_knn, g, b, len(leak))
        parts = []
        for name, m, i2, q2, y2 in SCEN[1:]:
            k = 0.45 if min_knn == "自适应" else float(min_knn)
            if min_knn == "自适应":
                per = len(i2) / len(CLASSES)
                k = 0.45 + 0.15 * min(1.0, max(0.0, (per - 8) / 3.5))
            g2, b2, r2, l2 = run(name, m, i2, q2, y2, margin_min, k)
            parts.append("%d/%d/%d" % (g2, len(y2), len(l2)))
        print("%-40s | %s" % (head, " ".join(parts)))
