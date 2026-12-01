"""分级接受规则：绝对分不够但"一个 SKU 遥遥领先"时也接受。
真商品里那些 0.49~0.69 的硬样本 margin 都在 0.48 以上，而 10 张目录外图 margin 全 ≤0.044，
所以这条规则可能既救回又不放未知。再叠决胜头做双保险。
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
UNK = np.stack([u for fn, u in UNKS if "huaxi" not in fn])
CLASSES = sorted(set(IDS))
Yoh = np.zeros((len(IDS), len(CLASSES)), np.float32)
for i, s in enumerate(IDS):
    Yoh[i, CLASSES.index(s)] = 1


def head_fit(mat, ids, lam=1.0):
    A = np.linalg.solve(mat @ mat.T + lam * np.eye(len(ids)), Yoh)
    return A


A = head_fit(MAT, IDS)


def both(X):
    S = X @ MAT.T
    sk = np.full((len(X), len(CLASSES)), -1.0)
    for j, c in enumerate(CLASSES):
        sel = np.array([i for i, s in enumerate(IDS) if s == c])
        sk[:, j] = S[:, sel].max(1)
    hs = (S) @ A
    return sk, hs


Sq, Hq = both(Q)
Su, Hu = both(UNK)


def decide(sk, hs, rules):
    """rules: list of (thr, margin) 顺序尝试"""
    top = sk.argmax(1)
    v1 = sk.max(1)
    v2 = np.sort(sk, 1)[:, -2]
    ok = np.zeros(len(sk), bool)
    for thr, m in rules:
        ok |= (v1 >= thr) & (v1 - v2 >= m)
    htop = hs.argmax(1)
    h1 = hs.max(1)
    h2 = np.sort(hs, 1)[:, -2]
    return ok, top, v1, v2, htop, h1, h1 - h2


def report(name, rules, need_head=False):
    okq, topq, v1q, v2q, hq, h1q, hmq = decide(Sq, Hq, rules)
    if need_head:
        okq = okq & (hq == topq) & (h1q >= 0.20) & (hmq >= 0.08)
    oku, topu, v1u, v2u, hu, h1u, hmu = decide(Su, Hu, rules)
    if need_head:
        oku = oku & (hu == topu) & (h1u >= 0.20) & (hmu >= 0.08)
    good = sum(1 for a, t, y in zip(okq, topq, Y) if a and CLASSES[t] == y)
    bad = sum(1 for a, t, y in zip(okq, topq, Y) if a and CLASSES[t] != y)
    unk = int(oku.sum())
    print("%-40s 正确=%d 串货=%d 拒识=%d 准确率=%.1f%% 未知放行=%d"
          % (name, good, bad, int((~okq).sum()), 100 * good / len(Y), unk))


for thr2, m2 in ((0.45, 0.30), (0.45, 0.25), (0.50, 0.20), (0.50, 0.15), (0.55, 0.10)):
    report("base(0.62/0.03) ∪ (%.2f/%.2f)" % (thr2, m2), [(0.62, 0.03), (thr2, m2)])
    report("  └ 加头确认", [(0.62, 0.03), (thr2, m2)], need_head=True)

print("\n目录外每张的 margin / 头信息（base 0.45/0.30 规则下）")
ok, top, v1, v2, htop, h1, hm = decide(Su, Hu, [(0.45, 0.30)])
for i, (fn, _) in enumerate([(fn, u) for fn, u in UNKS if "huaxi" not in fn]):
    print("  %-30s score=%.3f margin=%.3f headconf=%.3f headmargin=%.3f 放行=%s"
          % (fn, v1[i], v1[i] - v2[i], h1[i], hm[i], ok[i]))
