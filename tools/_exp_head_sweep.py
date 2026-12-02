"""决胜头门限重扫：目录外 10 张的"头 margin"最高只有 0.057，真正卡住未知的是 margin 而不是 conf。
看剩下 3 条到底被哪一条卡住，能不能安全地放宽。"""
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


Sq, Hq = both(Q)
Su, Hu = both(UNK)

for tag, S, H in (("真商品", Sq, Hq), ("目录外", Su, Hu)):
    v1, v2 = S.max(1), np.sort(S, 1)[:, -2]
    ht, h1 = H.argmax(1), H.max(1)
    hm = h1 - np.sort(H, 1)[:, -2]
    st = (v1 >= 0.62) & (v1 - v2 >= 0.03)
    print("%s：kNN 通过 %d/%d，头 conf 中位 %.3f 最大 %.3f，头 margin 最大 %.4f，头一致率 %.2f"
          % (tag, st.sum(), len(S), np.median(h1), h1.max(), hm.max(),
             float(np.mean([CLASSES[ht[i]] == CLASSES[S[i].argmax()] for i in range(len(S))]))))

print("\n剩下被 kNN 拒的样本，看头为什么没救：")
v1, v2 = Sq.max(1), np.sort(Sq, 1)[:, -2]
ht, h1 = Hq.argmax(1), Hq.max(1)
hm = h1 - np.sort(Hq, 1)[:, -2]
for i in range(len(Sq)):
    if (v1[i] >= 0.62) and (v1[i] - v2[i] >= 0.03):
        continue
    top = CLASSES[Sq[i].argmax()]
    print("  idx=%3d 真=%s kNN=%s %.3f(m%.3f) | 头=%s conf=%.3f m=%.3f | 头一致=%s"
          % (i, Y[i], top, v1[i], v1[i] - v2[i], CLASSES[ht[i]], h1[i], hm[i],
             CLASSES[ht[i]] == top))

print("\n门限扫描（kNN 不动 0.62/0.03；救回条件：knn分≥K、头一致、conf≥C、margin≥M）")
best = []
for K in (0.40, 0.45, 0.50):
    for C in (0.10, 0.12, 0.15, 0.20):
        for M in (0.06, 0.07, 0.08, 0.10):
            def run(S, H):
                v1, v2 = S.max(1), np.sort(S, 1)[:, -2]
                ok = (v1 >= 0.62) & (v1 - v2 >= 0.03)
                ht, h1 = H.argmax(1), H.max(1)
                hm = h1 - np.sort(H, 1)[:, -2]
                r = (~ok) & (v1 >= K) & (ht == S.argmax(1)) & (h1 >= C) & (hm >= M)
                return ok | r, r
            okq, rq = run(Sq, Hq)
            oku, ru = run(Su, Hu)
            good = sum(1 for a, f, y in zip(okq, Sq.argmax(1), Y) if a and CLASSES[f] == y)
            bad = sum(1 for a, f, y in zip(okq, Sq.argmax(1), Y) if a and CLASSES[f] != y)
            best.append((good, bad, int(oku.sum()), int(rq.sum()), K, C, M))
best.sort(key=lambda t: (-t[0], t[1], t[2]))
for b in best[:12]:
    print("  正确=%d 串货=%d 未知放行=%d 头救回=%d  (K=%.2f C=%.2f M=%.2f)" % b)
print("\n只看「未知=0 且 串货=0」的最优：")
for b in [x for x in best if x[1] == 0 and x[2] == 0][:6]:
    print("  正确=%d 头救回=%d (K=%.2f C=%.2f M=%.2f)" % (b[0], b[3], b[4], b[5], b[6]))
