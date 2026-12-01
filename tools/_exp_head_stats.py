"""确定决胜头的阈值：真商品与目录外商品在 head 置信度上的分布。"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))

from _exp_scoring import CACHE, load_db  # noqa: E402
from _exp_upload import UNKS  # noqa: E402

MAT, IDS = load_db()
z = np.load(CACHE)
Q, Y = z["q"], list(z["y"])
UNK_REAL = [(fn, u) for fn, u in UNKS if "huaxi" not in fn]
classes = sorted(set(IDS))
idx_cls = {c: i for i, c in enumerate(classes)}
Ytr = np.zeros((len(IDS), len(classes)), np.float32)
for i, s in enumerate(IDS):
    Ytr[i, idx_cls[s]] = 1.0
K = MAT @ MAT.T
lam = 2.0
A = np.linalg.solve(K + lam * np.eye(len(IDS)), Ytr)
W = MAT.T @ A

S = Q @ W               # 461 x 28
top = S.max(axis=1)
order = np.argsort(-S, axis=1)
sec = S[np.arange(len(S)), order[:, 1]]
hm = top - sec
correct = np.array(Y) == np.array(classes)[order[:, 0]]

print("真商品（head top1 正确的 %d 条）：conf 最低 %.3f / 5%% %.3f / 中位 %.3f；margin 最低 %.3f / 5%% %.3f"
      % (correct.sum(), top[correct].min(), np.percentile(top[correct], 5),
         np.median(top[correct]), hm[correct].min(), np.percentile(hm[correct], 5)))

print("\n目录外：conf / margin")
for fn, u in UNK_REAL:
    s = u @ W
    o = np.argsort(-s)
    print("  %-24s conf=%.3f margin=%.3f head=%s" % (
        fn[:22], s[o[0]], s[o[0]] - s[o[1]], classes[o[0]]))
